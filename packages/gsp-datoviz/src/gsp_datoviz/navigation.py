"""Native input translation and retained navigation bindings."""

from __future__ import annotations

import logging
import math
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, cast

from gsp.protocol import (
    LogicalPixelRect,
    NavigationDiagnosticCode,
    NavigationPointerEvent,
    NavigationPointerEventKind,
    NavigationResult,
    OrthographicProjection3D,
    PanByAction,
    PixelOrigin,
    ResetViewAction,
    ResolvedLayoutSnapshot,
    SetViewAction,
    View2D,
    View2DNavigationController,
    View2DNavigationInputAdapter,
    View3D,
    ZoomAboutAction,
    pan_view2d,
    resolve_view3d_projection_snapshot,
    zoom_view2d_about,
)
from gsp.protocol.view3d import (
    Camera3D,
    Orbit3DPayload,
    Pan3DPayload,
    ResetView3DPayload,
    SetCamera3DPayload,
    trackball_camera3d,
    View3DNavigationAction,
    View3DNavigationActionKind,
    Zoom3DPayload,
    zoom_view3d,
)

from .native_api import SceneOnlyFacade
from ._aligned_grid import (
    hold_navigation_reserve,
    restore_navigation_reserve,
    set_navigation_reserve,
)
from ._state import (
    DVZ_INPUT_EVENT_POINTER,
    DVZ_INPUT_EVENT_RESIZE,
    DVZ_INPUT_EVENT_SCALE,
    DVZ_POINTER_BUTTON_LEFT,
    DVZ_POINTER_BUTTON_RIGHT,
    DVZ_POINTER_EVENT_DOUBLE_CLICK,
    DVZ_POINTER_EVENT_DRAG,
    DVZ_POINTER_EVENT_DRAG_START,
    DVZ_POINTER_EVENT_DRAG_STOP,
    DVZ_POINTER_EVENT_MOVE,
    DVZ_POINTER_EVENT_PRESS,
    DVZ_POINTER_EVENT_RELEASE,
    DVZ_POINTER_EVENT_WHEEL,
    NavigationAction,
)
from .native_api import (
    _enum_value,
)

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


_LOG = logging.getLogger(__name__)

_GESTURE_START = (
    NavigationPointerEventKind.BUTTON_PRESS,
    NavigationPointerEventKind.WHEEL,
)

# A resized target may differ from the event's logical size by rounding (for example a
# framebuffer divided by a fractional content scale): compare within one logical pixel.
_RESIZE_TARGET_TOLERANCE_PX = 1.0


def _render_serial(renderer: Any, live_view: Any) -> int | None:
    """Return the native per-view submission serial, or None on an older native library."""
    serial = getattr(renderer.dvz, "dvz_view_render_serial", None)
    if not callable(serial) or live_view is None:
        return None
    return int(serial(live_view))


class _PendingResize:
    """The latest unresolved live resize: native serial at the event and its logical size."""

    __slots__ = ("serial", "size")

    def __init__(self, serial: int | None, size: tuple[float, float]) -> None:
        self.serial = serial
        self.size = size


def _resolve_pending_panel_rect(
    navigation: Any, panel_id: str, pending: _PendingResize
) -> LogicalPixelRect | None:
    """Return the panel rect once a native frame has solved the latest resize, else None.

    Gate on a frame solved after the resize event (render serial), never on size equality, so a
    window manager that refuses the size, rounding, or a lost newer event cannot hold input
    forever. Without the serial (older native), require the target to match the event size.
    """
    renderer = navigation.renderer
    current = _render_serial(renderer, navigation.live_view)
    if pending.serial is not None and current is not None and current <= pending.serial:
        return None  # No frame solved since the latest resize event.
    snapshot = _native_live_snapshot(renderer)
    if snapshot is None:
        if current is not None:
            # A frame ran but its snapshot is not for the resolved size yet: wait for one more.
            pending.serial = current
            _request_native_frame(renderer, navigation.live_view)
        return None
    target = snapshot.render_target
    matches = (
        abs(target.logical_width_px - pending.size[0]) <= _RESIZE_TARGET_TOLERANCE_PX
        and abs(target.logical_height_px - pending.size[1]) <= _RESIZE_TARGET_TOLERANCE_PX
    )
    if not matches:
        if pending.serial is None or current is None:
            return None  # Fallback path: wait for the requested size.
        _LOG.debug(
            "live navigation adopts solved target %sx%s for requested %sx%s",
            target.logical_width_px,
            target.logical_height_px,
            pending.size[0],
            pending.size[1],
        )
    return _snapshot_plot_rect(snapshot, panel_id)


def _request_native_frame(renderer: Any, live_view: Any) -> None:
    request_frame = getattr(renderer.dvz, "dvz_view_request_frame", None)
    if request_frame is not None and live_view is not None:
        request_frame(live_view)


def _native_live_snapshot(renderer: Any) -> ResolvedLayoutSnapshot | None:
    """Return the native partial snapshot when it was solved for the view's resolved size."""
    if not getattr(renderer, "_panel_states", {}) or not callable(
        getattr(renderer.dvz, "dvz_panel_resolve_frame", None)
    ):
        return None
    snapshot = cast(ResolvedLayoutSnapshot, renderer.resolve_partial_layout_snapshot())
    # Resize callbacks precede the native frame's layout solve. Do not publish
    # a cached frame from a different target, including after an export capture.
    size = getattr(renderer.dvz, "dvz_view_resolved_size", None)
    live_view = getattr(renderer, "live_view", None)
    if callable(size) and live_view is not None:
        observed = size(live_view)
        if (snapshot.render_target.logical_width_px, snapshot.render_target.logical_height_px) != (
            observed.host_logical_width,
            observed.host_logical_height,
        ):
            return None
    return snapshot


def _native_live_panel_rect(renderer: Any, panel_id: str) -> LogicalPixelRect | None:
    """Use native panel geometry when no caller-supplied layout is consumed."""
    snapshot = _native_live_snapshot(renderer)
    return None if snapshot is None else _snapshot_plot_rect(snapshot, panel_id)


def _snapshot_plot_rect(snapshot: ResolvedLayoutSnapshot, panel_id: str) -> LogicalPixelRect:
    rect = snapshot.panel(panel_id).plot_rect_px
    # Legacy non-consumed navigation uses bottom-left logical coordinates.
    if snapshot.render_target.pixel_origin is PixelOrigin.TOP_LEFT:
        return LogicalPixelRect(
            x=rect.x,
            y=snapshot.render_target.logical_height_px - rect.y - rect.height,
            width=rect.width,
            height=rect.height,
        )
    return rect


def _invalidate_consumed_layout(navigation: Any, event: Any, *, scale_only: bool = False) -> None:
    snapshot = getattr(navigation.renderer, "_authoritative_scene_layout_snapshot", None)
    if snapshot is None:
        snapshot = getattr(navigation.renderer, "consumed_layout_snapshot", None)
    if snapshot is None:
        return
    target = snapshot.render_target
    scale_x = float(getattr(event, "content_scale_x", target.device_scale))
    scale_y = float(getattr(event, "content_scale_y", target.device_scale))
    changed = scale_x != target.device_scale or scale_y != target.device_scale
    if not scale_only:
        width, height = _datoviz_resize_logical_size(event)
        changed |= (
            width > 0
            and height > 0
            and (width != target.logical_width_px or height != target.logical_height_px)
        )
    if (
        changed
        or navigation.layout_stale
        or getattr(navigation.renderer, "live_layout_stale", False)
    ):
        navigation.layout_stale = True
        refresh = getattr(navigation.renderer, "live_layout_refresh", None)
        if refresh is not None:
            refresh(event)


def _embedded_input(renderer: Any) -> bool:
    return isinstance(getattr(renderer, "dvz", None), SceneOnlyFacade) or bool(
        getattr(renderer, "external_input", False)
    )


def _zoom_bounds(renderer: Any) -> tuple[float | None, float | None]:
    """Keep the same home-relative range when replacing an input adapter."""
    return (0.1, 10.0) if _embedded_input(renderer) else (None, None)


class _DatovizLiveView2DNavigation:
    """Translate Datoviz pointer callbacks into S035 semantic navigation."""

    def __init__(
        self,
        *,
        renderer: DatovizV04ProtocolRenderer,
        router: Any,
        live_view: Any,
        view: View2D,
        controller_id: str,
        layout_snapshot_id: str,
    ) -> None:
        self.renderer = renderer
        self.router = router
        self.live_view = live_view
        self.view = view
        self.revision_index = 1
        self.layout_snapshot_id = layout_snapshot_id
        self.controller = View2DNavigationController(
            id=controller_id,
            panel_id=view.panel_id,
            view_id=view.id,
            current_view2d_revision="view-rev:datoviz-live-1",
            home_view=view,
        )
        consumed_layout = cast(
            ResolvedLayoutSnapshot | None,
            getattr(renderer, "consumed_layout_snapshot", None),
        )
        self._panel_rect = self._initial_panel_rect()
        zoom_min, zoom_max = _zoom_bounds(renderer)
        if consumed_layout is not None:
            self.adapter = View2DNavigationInputAdapter(
                zoom_min=zoom_min,
                zoom_max=zoom_max,
                controller_id=self.controller.id,
                view2d_revision=self.controller.current_view2d_revision,
                layout_snapshot=consumed_layout,
            )
        else:
            self.adapter = View2DNavigationInputAdapter(
                zoom_min=zoom_min,
                zoom_max=zoom_max,
                controller_id=self.controller.id,
                view2d_revision=self.controller.current_view2d_revision,
                panel_rect=self.panel_rect,
                layout_snapshot_id=layout_snapshot_id,
            )
        self.subscription_id: Any = None
        self._closed = False
        self._refresh_panel_rect = False
        self._pending_resize: _PendingResize | None = None
        self._original_reserve: Any = None
        self._navigation_reserve = consumed_layout is None and set_navigation_reserve(
            renderer, view.panel_id, True
        )
        self._rect_serial: int | None = None
        self.layout_stale = False

    @property
    def panel_rect(self) -> LogicalPixelRect:
        """Return the live Datoviz panel rectangle in host logical pixels."""
        if getattr(self, "_refresh_panel_rect", False):
            pending = getattr(self, "_pending_resize", None)
            if pending is not None:
                native = _resolve_pending_panel_rect(self, self.view.panel_id, pending)
            else:
                native = _native_live_panel_rect(self.renderer, self.view.panel_id)
            if native is not None:
                self._panel_rect = native
                self._refresh_panel_rect = False
                self._pending_resize = None
        return self._panel_rect

    def _initial_panel_rect(self) -> LogicalPixelRect:
        """Return the initial live Datoviz panel rectangle in host logical pixels."""
        consumed_layout = cast(
            ResolvedLayoutSnapshot | None,
            getattr(self.renderer, "consumed_layout_snapshot", None),
        )
        if consumed_layout is not None:
            return consumed_layout.only_panel().plot_rect_px
        native_rect = _native_live_panel_rect(self.renderer, self.view.panel_id)
        if native_rect is not None:
            return native_rect
        return LogicalPixelRect(
            x=0.0,
            y=0.0,
            width=float(self.renderer.resolved_canvas.host_logical_width),
            height=float(self.renderer.resolved_canvas.host_logical_height),
        )

    def close(self) -> None:
        """Unsubscribe from Datoviz pointer callbacks."""
        if self._closed:
            return
        unsubscribe = getattr(self.renderer.dvz, "dvz_input_unsubscribe", None)
        if unsubscribe is not None and self.subscription_id is not None:
            unsubscribe(self.router, self.subscription_id)
        else:
            unsubscribe_event = getattr(self.renderer.dvz, "dvz_input_unsubscribe_event", None)
            if unsubscribe_event is not None:
                unsubscribe_event(self.router, self.handle_input_event, None)
        self.restore_reserve()
        if self._navigation_reserve:
            set_navigation_reserve(self.renderer, self.view.panel_id, False)
        self._closed = True

    def handle_input_event(self, _router: Any, event_ptr: Any, _user_data: Any) -> None:
        """Handle one routed Datoviz input callback."""
        if self._closed or getattr(self.renderer, "_closed", False):
            return
        activate_panel = getattr(self.renderer, "activate_panel", None)
        if activate_panel is not None:
            activate_panel(self.view.panel_id)
        input_event = getattr(event_ptr, "contents", event_ptr)
        input_event_type = int(getattr(input_event, "type"))
        if input_event_type == _enum_value(
            self.renderer.dvz,
            "DvzInputEventType",
            "DVZ_INPUT_EVENT_POINTER",
            DVZ_INPUT_EVENT_POINTER,
        ):
            pointer_event = getattr(input_event.content, "pointer")
            self.handle_pointer_event(_router, pointer_event, _user_data)
            return
        if input_event_type == _enum_value(
            self.renderer.dvz,
            "DvzInputEventType",
            "DVZ_INPUT_EVENT_RESIZE",
            DVZ_INPUT_EVENT_RESIZE,
        ):
            self.handle_resize_event(getattr(input_event.content, "resize"))
            return
        if input_event_type == _enum_value(
            self.renderer.dvz,
            "DvzInputEventType",
            "DVZ_INPUT_EVENT_SCALE",
            DVZ_INPUT_EVENT_SCALE,
        ):
            resize_frame = getattr(self.renderer, "frame_resize", None)
            if resize_frame is not None:
                resize_frame(input_event.content.scale)
                return
            self.restore_reserve()
            _invalidate_consumed_layout(self, input_event.content.scale, scale_only=True)
            self._refresh_view_after_viewport_change()

    def handle_pointer_event(self, _router: Any, event_ptr: Any, _user_data: Any) -> None:
        """Handle one raw Datoviz pointer callback."""
        if self._closed or getattr(self.renderer, "_closed", False):
            return
        if self.layout_stale:
            return
        if getattr(self.renderer, "frame_navigation", None) is not None:
            self.renderer.activate_panel(self.view.panel_id)
        if self._refresh_panel_rect:
            _ = self.panel_rect
            if self._refresh_panel_rect and callable(
                getattr(self.renderer.dvz, "dvz_panel_resolve_frame", None)
            ):
                return  # Native frame has not yet solved the resized target.
            self._refresh_panel_rect = False
        event = getattr(event_ptr, "contents", event_ptr)
        consumed_layout = cast(
            ResolvedLayoutSnapshot | None,
            getattr(self.renderer, "consumed_layout_snapshot", None),
        )
        pointer_event = _navigation_pointer_event_from_datoviz(
            self.renderer.dvz,
            event,
            pixel_origin=(
                consumed_layout.render_target.pixel_origin if consumed_layout is not None else None
            ),
        )
        if pointer_event is None:
            return
        if consumed_layout is None:
            self._refresh_rect_at_gesture_start(pointer_event)
        if pointer_event.kind is NavigationPointerEventKind.BUTTON_RELEASE:
            # A short drag can deliver its final position only on DRAG_STOP or
            # RELEASE. Consume that displacement before clearing the gesture.
            # The raw RELEASE following DRAG_STOP is harmless: the adapter has
            # already cleared its drag state, so it cannot apply it twice.
            self._apply_event(replace(pointer_event, kind=NavigationPointerEventKind.MOUSE_MOVE))
        self._apply_event(pointer_event)

    def reset_view(self) -> None:
        """Reset this panel regardless of the location of the host's reset control."""
        rect = self.panel_rect
        self._apply_event(
            NavigationPointerEvent(
                NavigationPointerEventKind.DOUBLE_CLICK,
                rect.x + rect.width / 2,
                rect.y + rect.height / 2,
            )
        )

    def _refresh_rect_at_gesture_start(self, event: NavigationPointerEvent) -> None:
        """Re-read the solved native rect when a gesture starts.

        A window manager can size a new window without a resize callback reaching this
        navigation (tiling at map time), so the rect cached at creation may be stale. The
        frame-coordinated path owns its rect (installed on accept) and is left alone; the
        snapshot is resolved at most once per native render serial.
        """
        if event.kind not in _GESTURE_START or self._pending_resize is not None:
            return
        if (
            getattr(self.renderer, "frame_navigation", None) is not None
            or getattr(self.renderer, "frame_resize", None) is not None
        ):
            return
        serial = _render_serial(self.renderer, self.live_view)
        if serial is not None and serial == self._rect_serial:
            return
        native = _native_live_panel_rect(self.renderer, self.view.panel_id)
        if native is not None:
            self._panel_rect = native
            self._rect_serial = serial

    def restore_reserve(self) -> None:
        """End the navigation floor on resize, reset or a new authored view."""
        if self._original_reserve is not None:
            restore_navigation_reserve(self.renderer, self.view.panel_id, self._original_reserve)
            self._original_reserve = None

    def handle_resize_event(self, event: Any) -> None:
        """Update the live logical panel size from one Datoviz resize event."""
        if self._closed or getattr(self.renderer, "_closed", False):
            return
        resize_frame = getattr(self.renderer, "frame_resize", None)
        if resize_frame is not None:
            resize_frame(event)
            return
        if getattr(self.renderer, "consumed_layout_snapshot", None) is not None:
            _invalidate_consumed_layout(self, event)
            request_frame = getattr(self.renderer.dvz, "dvz_view_request_frame", None)
            if request_frame is not None:
                request_frame(self.live_view)
            return
        width, height = _datoviz_resize_logical_size(event)
        if width <= 0.0 or height <= 0.0:
            return
        self.restore_reserve()
        self.adapter.handle_pointer_event(
            NavigationPointerEvent(
                kind=NavigationPointerEventKind.BUTTON_RELEASE, x_px=0.0, y_px=0.0
            )
        )
        if callable(getattr(self.renderer.dvz, "dvz_panel_resolve_frame", None)):
            # The native frame solves the new target after this callback: wait for it.
            self._pending_resize = _PendingResize(
                _render_serial(self.renderer, self.live_view), (width, height)
            )
            self._refresh_panel_rect = True
        else:
            self._panel_rect = LogicalPixelRect(x=0.0, y=0.0, width=width, height=height)
            self.adapter.set_panel_rect(self._panel_rect)
        self._refresh_view_after_viewport_change()

    def _apply_event(self, event: NavigationPointerEvent) -> None:
        consumed_layout = cast(
            ResolvedLayoutSnapshot | None,
            getattr(self.renderer, "consumed_layout_snapshot", None),
        )
        if consumed_layout is None:
            self.adapter.set_panel_rect(self.panel_rect)
        before = (
            copy(self.adapter)
            if getattr(self.renderer, "frame_navigation", None) is not None
            else None
        )
        action = self.adapter.handle_pointer_event(event)
        if action is None:
            return
        result = _apply_view2d_navigation_action(
            self.controller,
            self.view,
            self.adapter.panel_rect,
            action,
            next_view2d_revision=self._next_revision(),
            view_snapshot_id=f"view-snapshot:datoviz-live-{self.revision_index}",
            expected_layout_snapshot_id=self.layout_snapshot_id,
            layout_snapshot=consumed_layout,
        )
        if not result.accepted or result.view is None or result.new_view2d_revision is None:
            return
        propose = getattr(self.renderer, "frame_navigation", None)
        if propose is not None:
            if not propose(result.view):
                if before is not None:
                    self.adapter = before
                    self.adapter.handle_pointer_event(
                        replace(event, kind=NavigationPointerEventKind.BUTTON_RELEASE)
                    )
                return
            accepted = self.renderer.view
            if accepted is None or accepted.panel_id != self.view.panel_id:
                raise RuntimeError("coordinated navigation lost its active panel")
            self.view = accepted
            self.controller = replace(
                self.controller, current_view2d_revision=result.new_view2d_revision
            )
            self.adapter.accept_navigation_result(result)
            return
        if isinstance(action, ResetViewAction):
            self.restore_reserve()
        elif (
            consumed_layout is None
            and self._original_reserve is None
            and isinstance(action, (PanByAction, ZoomAboutAction))
        ):
            self._original_reserve = hold_navigation_reserve(self.renderer, self.view.panel_id)
        self.view = result.view
        assert result.new_view2d_revision is not None
        self.controller = replace(
            self.controller, current_view2d_revision=result.new_view2d_revision
        )
        self.adapter.accept_navigation_result(result)
        self.renderer.apply_retained_view2d_navigation(result.view)
        propagate = getattr(self.renderer, "propagate_view2d_links", None)
        if propagate is not None:
            propagate(result.view)
        request_frame = getattr(self.renderer.dvz, "dvz_view_request_frame", None)
        if request_frame is not None:
            request_frame(self.live_view)

    def accept_linked_view(self, view: View2D) -> None:
        """Adopt a range imposed by a linked view's navigation (GSP-SCENE-021)."""
        if view.id != self.view.id:
            raise ValueError("linked navigation targets a different View2D")
        result = NavigationResult(
            accepted=True,
            controller_id=self.controller.id,
            old_view2d_revision=self.controller.current_view2d_revision,
            new_view2d_revision=self._next_revision(),
            view=view,
            view_snapshot_id=f"view-snapshot:datoviz-live-{self.revision_index}",
            layout_snapshot_id=self.layout_snapshot_id,
        )
        self.view = view
        assert result.new_view2d_revision is not None
        self.controller = replace(
            self.controller, current_view2d_revision=result.new_view2d_revision
        )
        self.adapter.accept_navigation_result(result)

    def _refresh_view_after_viewport_change(self) -> None:
        self.renderer.update_view2d_axes(self.view)
        request_frame = getattr(self.renderer.dvz, "dvz_view_request_frame", None)
        if request_frame is not None:
            request_frame(self.live_view)

    def _next_revision(self) -> str:
        self.revision_index += 1
        return f"view-rev:datoviz-live-{self.revision_index}"


def _wheel_zoom_scale(view: View3D, home: View3D, steps: float, *, embedded: bool = False) -> float:
    """Embedded plots can extend their depth range. Native windows keep fixed clipping."""
    maximum = 5.0 if embedded else 2.0
    scale = math.pow(1.1, max(-100.0, min(100.0, steps)))
    if scale >= 1.0 and not embedded:
        return scale
    projection = view.projection
    if isinstance(projection, OrthographicProjection3D):
        if not isinstance(home.projection, OrthographicProjection3D):
            return scale
        extent = abs(projection.xlim[1] - projection.xlim[0])
        initial = abs(home.projection.xlim[1] - home.projection.xlim[0])
        limit = maximum * initial
    else:
        extent = math.dist(view.camera.eye, view.camera.target)
        initial = math.dist(home.camera.eye, home.camera.target)
        limit = maximum * initial
        if not embedded:
            limit = min(limit, initial + 0.5 * max(0.0, projection.near_far[1] - initial))
    if scale >= 1.0:
        minimum = initial / maximum
        if not isinstance(projection, OrthographicProjection3D):
            minimum = max(minimum, projection.near_far[0] * 1.01)
        return min(scale, max(1.0, extent / minimum))
    return max(scale, min(1.0, extent / limit))


def _embedded_dolly(view: View3D, home: View3D, scale: float) -> ResetView3DPayload:
    """Move camera and far plane together, retaining the original depth behind the target."""
    camera = zoom_view3d(view, Zoom3DPayload(scale=scale)).camera
    initial = math.dist(home.camera.eye, home.camera.target)
    extra = max(0.0, math.dist(camera.eye, camera.target) - initial)
    near, far = home.projection.near_far
    projection = replace(view.projection, near_far=(near, far + extra))
    return ResetView3DPayload(camera=camera, projection=projection)


class _DatovizLiveView3DNavigation:
    """Translate Datoviz pointer callbacks into S037 semantic View3D navigation."""

    def __init__(
        self,
        *,
        renderer: DatovizV04ProtocolRenderer,
        router: Any,
        live_view: Any,
        view3d: View3D,
        controller_id: str,
        layout_snapshot_id: str,
    ) -> None:
        self.renderer = renderer
        self.router = router
        self.live_view = live_view
        self.view3d = view3d
        self.home_view3d = view3d
        self.controller_id = controller_id
        self.layout_snapshot_id = layout_snapshot_id
        self._panel_rect = self._initial_panel_rect()
        self._drag_last_px: tuple[float, float] | None = None
        # Resolve orbit from the press pose so coalescing motion events cannot change roll.
        self._orbit_anchor: tuple[Camera3D, tuple[float, float]] | None = None
        self._drag_mode: Literal["orbit", "pan"] | None = None
        self.subscription_id: Any = None
        self._closed = False
        self._refresh_panel_rect = False
        self._pending_resize: _PendingResize | None = None
        self._rect_serial: int | None = None
        self.layout_stale = False

    @property
    def panel_rect(self) -> LogicalPixelRect:
        """Return the live Datoviz panel rectangle in host logical pixels."""
        if getattr(self, "_refresh_panel_rect", False):
            pending = getattr(self, "_pending_resize", None)
            if pending is not None:
                native = _resolve_pending_panel_rect(self, self.view3d.panel_id, pending)
            else:
                native = _native_live_panel_rect(self.renderer, self.view3d.panel_id)
            if native is not None:
                self._panel_rect = native
                self._refresh_panel_rect = False
                self._pending_resize = None
        return self._panel_rect

    def _initial_panel_rect(self) -> LogicalPixelRect:
        """Return the initial live Datoviz panel rectangle in host logical pixels."""
        consumed_layout = cast(
            ResolvedLayoutSnapshot | None,
            getattr(self.renderer, "consumed_layout_snapshot", None),
        )
        if consumed_layout is not None:
            return consumed_layout.only_panel().plot_rect_px
        native_rect = _native_live_panel_rect(self.renderer, self.view3d.panel_id)
        if native_rect is not None:
            return native_rect
        return LogicalPixelRect(
            x=0.0,
            y=0.0,
            width=float(self.renderer.resolved_canvas.host_logical_width),
            height=float(self.renderer.resolved_canvas.host_logical_height),
        )

    def _cancel_drag(self) -> None:
        self._drag_last_px = None
        self._drag_mode = None
        self._orbit_anchor = None

    def close(self) -> None:
        """Unsubscribe from Datoviz pointer callbacks."""
        if self._closed:
            return
        self._cancel_drag()
        unsubscribe = getattr(self.renderer.dvz, "dvz_input_unsubscribe", None)
        if unsubscribe is not None and self.subscription_id is not None:
            unsubscribe(self.router, self.subscription_id)
        else:
            unsubscribe_event = getattr(self.renderer.dvz, "dvz_input_unsubscribe_event", None)
            if unsubscribe_event is not None:
                unsubscribe_event(self.router, self.handle_input_event, None)
        self._closed = True

    def handle_input_event(self, _router: Any, event_ptr: Any, _user_data: Any) -> None:
        """Handle one routed Datoviz input callback."""
        if self._closed or getattr(self.renderer, "_closed", False):
            return
        activate_panel = getattr(self.renderer, "activate_panel", None)
        if activate_panel is not None:
            activate_panel(self.view3d.panel_id)
        input_event = getattr(event_ptr, "contents", event_ptr)
        input_event_type = int(getattr(input_event, "type"))
        if input_event_type == _enum_value(
            self.renderer.dvz,
            "DvzInputEventType",
            "DVZ_INPUT_EVENT_POINTER",
            DVZ_INPUT_EVENT_POINTER,
        ):
            pointer_event = getattr(input_event.content, "pointer")
            self.handle_pointer_event(_router, pointer_event, _user_data)
            return
        if input_event_type == _enum_value(
            self.renderer.dvz,
            "DvzInputEventType",
            "DVZ_INPUT_EVENT_RESIZE",
            DVZ_INPUT_EVENT_RESIZE,
        ):
            self.handle_resize_event(getattr(input_event.content, "resize"))
            return
        if input_event_type == _enum_value(
            self.renderer.dvz,
            "DvzInputEventType",
            "DVZ_INPUT_EVENT_SCALE",
            DVZ_INPUT_EVENT_SCALE,
        ):
            self._cancel_drag()
            _invalidate_consumed_layout(self, input_event.content.scale, scale_only=True)
            self._request_frame()

    def handle_pointer_event(self, _router: Any, event_ptr: Any, _user_data: Any) -> None:
        """Handle one raw Datoviz pointer callback."""
        if self._closed or getattr(self.renderer, "_closed", False):
            return
        if self.layout_stale:
            self._cancel_drag()
            return
        if self._refresh_panel_rect:
            _ = self.panel_rect
            if self._refresh_panel_rect and callable(
                getattr(self.renderer.dvz, "dvz_panel_resolve_frame", None)
            ):
                return  # Native frame has not yet solved the resized target.
            self._refresh_panel_rect = False
        event = getattr(event_ptr, "contents", event_ptr)
        consumed_layout = getattr(self.renderer, "consumed_layout_snapshot", None)
        pointer_event = _navigation_pointer_event_from_datoviz(
            self.renderer.dvz,
            event,
            pixel_origin=(
                consumed_layout.render_target.pixel_origin if consumed_layout is not None else None
            ),
        )
        if pointer_event is None:
            return
        if consumed_layout is None:
            self._refresh_rect_at_gesture_start(pointer_event)
        self._apply_event(pointer_event)

    def _refresh_rect_at_gesture_start(self, event: NavigationPointerEvent) -> None:
        """Re-read the solved native rect when a gesture starts.

        A window manager can size a new window without a resize callback reaching this
        navigation (tiling at map time), so the rect cached at creation may be stale. The
        frame-coordinated path owns its rect (installed on accept) and is left alone; the
        snapshot is resolved at most once per native render serial.
        """
        if event.kind not in _GESTURE_START or self._pending_resize is not None:
            return
        if (
            getattr(self.renderer, "frame_navigation", None) is not None
            or getattr(self.renderer, "frame_resize", None) is not None
        ):
            return
        serial = _render_serial(self.renderer, self.live_view)
        if serial is not None and serial == self._rect_serial:
            return
        native = _native_live_panel_rect(self.renderer, self.view3d.panel_id)
        if native is not None:
            self._panel_rect = native
            self._rect_serial = serial

    def handle_resize_event(self, event: Any) -> None:
        """Update the live logical panel size from one Datoviz resize event."""
        if self._closed or getattr(self.renderer, "_closed", False):
            return
        self._cancel_drag()
        if getattr(self.renderer, "consumed_layout_snapshot", None) is not None:
            _invalidate_consumed_layout(self, event)
            self._request_frame()
            return
        width, height = _datoviz_resize_logical_size(event)
        if width <= 0.0 or height <= 0.0:
            return
        if callable(getattr(self.renderer.dvz, "dvz_panel_resolve_frame", None)):
            # The native frame solves the new target after this callback: wait for it.
            self._pending_resize = _PendingResize(
                _render_serial(self.renderer, self.live_view), (width, height)
            )
            self._refresh_panel_rect = True
        else:
            self._panel_rect = LogicalPixelRect(x=0.0, y=0.0, width=width, height=height)
        self._request_frame()

    def _apply_event(self, event: NavigationPointerEvent) -> None:
        inside_panel = (
            self.panel_rect.x <= event.x_px <= self.panel_rect.x + self.panel_rect.width
            and self.panel_rect.y <= event.y_px <= self.panel_rect.y + self.panel_rect.height
        )
        if event.kind is NavigationPointerEventKind.BUTTON_PRESS:
            if not inside_panel:
                return
            if event.left_button:
                self._drag_mode = "orbit"
            elif event.right_button:
                self._drag_mode = "pan"
            else:
                return
            self._drag_last_px = (event.x_px, event.y_px)
            self._orbit_anchor = (self.view3d.camera, self._drag_last_px)
            return
        if event.kind is NavigationPointerEventKind.BUTTON_RELEASE:
            self._apply_drag_event(event)
            self._cancel_drag()
            return
        if event.kind is NavigationPointerEventKind.MOUSE_MOVE:
            self._apply_drag_event(event)
            return
        if event.kind is NavigationPointerEventKind.WHEEL and event.scroll_steps != 0.0:
            if not inside_panel:
                return
            self._cancel_drag()
            embedded = _embedded_input(self.renderer)
            scale = _wheel_zoom_scale(
                self.view3d, self.home_view3d, event.scroll_steps, embedded=embedded
            )
            if scale == 1.0:
                return
            if embedded and not isinstance(self.view3d.projection, OrthographicProjection3D):
                # RESET is the protocol's atomic camera + projection update.
                self._apply_payload(
                    View3DNavigationActionKind.RESET,
                    _embedded_dolly(self.view3d, self.home_view3d, scale),
                )
            else:
                self._apply_payload(View3DNavigationActionKind.ZOOM, Zoom3DPayload(scale=scale))
            return
        if event.kind is NavigationPointerEventKind.DOUBLE_CLICK:
            if inside_panel:
                self.reset_view()

    def reset_view(self) -> None:
        """Restore the home camera and projection of this panel."""
        self._cancel_drag()
        self._apply_payload(
            View3DNavigationActionKind.RESET,
            ResetView3DPayload(
                camera=self.home_view3d.camera,
                projection=self.home_view3d.projection,
            ),
        )

    def _apply_drag_event(self, event: NavigationPointerEvent) -> None:
        if self._drag_last_px is None or self._drag_mode is None:
            return
        last_x, last_y = self._drag_last_px
        self._drag_last_px = (event.x_px, event.y_px)
        dx_px = event.x_px - last_x
        dy_px = event.y_px - last_y
        if dx_px == 0.0 and dy_px == 0.0:
            return
        if self._drag_mode == "orbit":
            anchor = self._orbit_anchor
            if anchor is None:
                self._cancel_drag()
                return
            camera, start = anchor
            self._apply_payload(
                View3DNavigationActionKind.SET_CAMERA,
                self._trackball_payload(start, (event.x_px, event.y_px), camera=camera),
            )
        else:
            self._apply_payload(
                View3DNavigationActionKind.PAN,
                self._pan_payload_from_pixels(dx_px, dy_px),
            )

    def _apply_payload(
        self,
        kind: View3DNavigationActionKind,
        payload: Orbit3DPayload
        | Pan3DPayload
        | Zoom3DPayload
        | ResetView3DPayload
        | SetCamera3DPayload,
    ) -> None:
        snapshot = resolve_view3d_projection_snapshot(
            self.view3d,
            layout_snapshot=getattr(self.renderer, "consumed_layout_snapshot", None),
            layout_snapshot_id=self.layout_snapshot_id,
        )
        action = View3DNavigationAction(
            kind=kind,
            view_id=self.view3d.id,
            base_view_revision=self.view3d.revision,
            base_view_projection_snapshot_id=snapshot.view_projection_snapshot_id,
            payload=payload,
            base_layout_snapshot_id=self.layout_snapshot_id,
        )
        result = self.renderer.apply_gsp_view3d_navigation_action(
            action, layout_snapshot_id=self.layout_snapshot_id
        )
        if not result.accepted or result.view is None:
            return
        self.view3d = result.view
        self._request_frame()

    def _trackball_payload(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        camera: Camera3D,
    ) -> SetCamera3DPayload:
        rect = self.panel_rect
        consumed = getattr(self.renderer, "consumed_layout_snapshot", None)
        top_left = (
            consumed is not None and consumed.render_target.pixel_origin is PixelOrigin.TOP_LEFT
        )

        def ndc(point: tuple[float, float]) -> tuple[float, float]:
            x = 2.0 * (point[0] - rect.x) / rect.width - 1.0
            y = 2.0 * (point[1] - rect.y) / rect.height - 1.0
            return x, -y if top_left else y

        return SetCamera3DPayload(trackball_camera3d(camera, ndc(start), ndc(end)))

    def _pan_payload_from_pixels(self, dx_px: float, dy_px: float) -> Pan3DPayload:
        rect = self.panel_rect
        consumed_layout = getattr(self.renderer, "consumed_layout_snapshot", None)
        projection = self.view3d.projection
        if isinstance(projection, OrthographicProjection3D):
            x_span = projection.xlim[1] - projection.xlim[0]
            y_span = projection.ylim[1] - projection.ylim[0]
        else:
            basis = self.view3d.camera.basis()
            target_distance = max(
                sum(
                    (target - eye) * forward
                    for target, eye, forward in zip(
                        self.view3d.camera.target,
                        self.view3d.camera.eye,
                        basis.forward,
                        strict=True,
                    )
                ),
                projection.near_far[0],
            )
            aspect_ratio = projection.aspect_ratio or (rect.width / rect.height)
            half_height = target_distance * math.tan(math.radians(projection.fov_y_degrees) * 0.5)
            x_span = 2.0 * half_height * aspect_ratio
            y_span = 2.0 * half_height
        return Pan3DPayload(
            delta_view_right=-dx_px / rect.width * x_span,
            delta_view_up=(
                dy_px / rect.height * y_span
                if (
                    consumed_layout is not None
                    and consumed_layout.render_target.pixel_origin is PixelOrigin.TOP_LEFT
                )
                else -dy_px / rect.height * y_span
            ),
        )

    def _request_frame(self) -> None:
        request_frame = getattr(self.renderer.dvz, "dvz_view_request_frame", None)
        if request_frame is not None:
            request_frame(self.live_view)


def _navigation_pointer_event_from_datoviz(
    dvz: Any,
    event: Any,
    *,
    pixel_origin: PixelOrigin | None = None,
) -> NavigationPointerEvent | None:
    event_type = int(getattr(event, "type"))
    x_px = float(event.pos[0])
    y_px = _datoviz_pointer_y_to_gsp_logical_px(event, pixel_origin=pixel_origin)
    if event_type == _enum_value(
        dvz,
        "DvzPointerEventType",
        "DVZ_POINTER_EVENT_PRESS",
        DVZ_POINTER_EVENT_PRESS,
    ):
        left_button = int(getattr(event, "button", 0)) == _enum_value(
            dvz,
            "DvzPointerButton",
            "DVZ_POINTER_BUTTON_LEFT",
            DVZ_POINTER_BUTTON_LEFT,
        )
        right_button = int(getattr(event, "button", 0)) == _enum_value(
            dvz,
            "DvzPointerButton",
            "DVZ_POINTER_BUTTON_RIGHT",
            DVZ_POINTER_BUTTON_RIGHT,
        )
        return NavigationPointerEvent(
            NavigationPointerEventKind.BUTTON_PRESS,
            x_px,
            y_px,
            left_button=left_button,
            right_button=right_button,
        )
    if event_type == _enum_value(
        dvz,
        "DvzPointerEventType",
        "DVZ_POINTER_EVENT_RELEASE",
        DVZ_POINTER_EVENT_RELEASE,
    ):
        return NavigationPointerEvent(NavigationPointerEventKind.BUTTON_RELEASE, x_px, y_px)
    if event_type == _enum_value(
        dvz,
        "DvzPointerEventType",
        "DVZ_POINTER_EVENT_MOVE",
        DVZ_POINTER_EVENT_MOVE,
    ):
        return None
    if event_type in (
        _enum_value(
            dvz, "DvzPointerEventType", "DVZ_POINTER_EVENT_DRAG_START", DVZ_POINTER_EVENT_DRAG_START
        ),
        _enum_value(dvz, "DvzPointerEventType", "DVZ_POINTER_EVENT_DRAG", DVZ_POINTER_EVENT_DRAG),
    ):
        return NavigationPointerEvent(NavigationPointerEventKind.MOUSE_MOVE, x_px, y_px)
    if event_type == _enum_value(
        dvz,
        "DvzPointerEventType",
        "DVZ_POINTER_EVENT_DRAG_STOP",
        DVZ_POINTER_EVENT_DRAG_STOP,
    ):
        return NavigationPointerEvent(NavigationPointerEventKind.BUTTON_RELEASE, x_px, y_px)
    if event_type == _enum_value(
        dvz,
        "DvzPointerEventType",
        "DVZ_POINTER_EVENT_WHEEL",
        DVZ_POINTER_EVENT_WHEEL,
    ):
        return NavigationPointerEvent(
            NavigationPointerEventKind.WHEEL,
            x_px,
            y_px,
            scroll_steps=float(event.content.w.dir[1]),
        )
    if event_type == _enum_value(
        dvz,
        "DvzPointerEventType",
        "DVZ_POINTER_EVENT_DOUBLE_CLICK",
        DVZ_POINTER_EVENT_DOUBLE_CLICK,
    ):
        return NavigationPointerEvent(
            NavigationPointerEventKind.DOUBLE_CLICK,
            x_px,
            y_px,
        )
    return None


def _datoviz_pointer_y_to_gsp_logical_px(
    event: Any, *, pixel_origin: PixelOrigin | None = None
) -> float:
    if pixel_origin is PixelOrigin.TOP_LEFT:
        return float(event.pos[1])
    window_size = getattr(event, "window_size", None)
    if window_size is not None:
        height = float(window_size[1])
        if height > 0.0:
            return height - float(event.pos[1])
    return float(event.pos[1])


def _datoviz_resize_logical_size(event: Any) -> tuple[float, float]:
    width = float(getattr(event, "window_width", 0))
    height = float(getattr(event, "window_height", 0))
    if width > 0.0 and height > 0.0:
        return width, height

    framebuffer_width = float(getattr(event, "framebuffer_width", 0))
    framebuffer_height = float(getattr(event, "framebuffer_height", 0))
    scale_x = float(getattr(event, "content_scale_x", 1.0))
    scale_y = float(getattr(event, "content_scale_y", 1.0))
    if framebuffer_width > 0.0 and framebuffer_height > 0.0 and scale_x > 0.0 and scale_y > 0.0:
        return framebuffer_width / scale_x, framebuffer_height / scale_y
    return 0.0, 0.0


def _apply_view2d_navigation_action(
    controller: View2DNavigationController,
    current_view: View2D,
    panel_rect: LogicalPixelRect,
    action: NavigationAction,
    *,
    next_view2d_revision: str,
    view_snapshot_id: str | None,
    expected_layout_snapshot_id: str,
    layout_snapshot: ResolvedLayoutSnapshot | None = None,
) -> NavigationResult:
    if action.controller_id != controller.id:
        return _reject_navigation_action(
            controller,
            action,
            NavigationDiagnosticCode.NAVIGATION_UNSUPPORTED,
            "navigation action targets a different controller",
        )
    if action.view2d_revision != controller.current_view2d_revision:
        return _reject_navigation_action(
            controller,
            action,
            NavigationDiagnosticCode.NAVIGATION_STALE_VIEW,
            "navigation action references a stale View2D revision",
        )
    if action.layout_snapshot_id not in (None, expected_layout_snapshot_id):
        return _reject_navigation_action(
            controller,
            action,
            NavigationDiagnosticCode.NAVIGATION_STALE_LAYOUT,
            "navigation action references a stale layout snapshot",
        )
    if isinstance(action, PanByAction):
        next_view = pan_view2d(
            current_view,
            panel_rect,
            action.dx_px,
            action.dy_px,
            layout_snapshot=layout_snapshot,
        )
    elif isinstance(action, ZoomAboutAction):
        next_view = zoom_view2d_about(
            current_view,
            panel_rect,
            action.anchor_px,
            action.factor_x,
            action.factor_y,
            layout_snapshot=layout_snapshot,
        )
    elif isinstance(action, SetViewAction):
        next_view = action.view
    elif isinstance(action, ResetViewAction) and controller.home_view is not None:
        next_view = controller.home_view
    else:
        return _reject_navigation_action(
            controller,
            action,
            NavigationDiagnosticCode.NAVIGATION_UNSUPPORTED,
            "unsupported navigation action",
        )
    return NavigationResult(
        accepted=True,
        controller_id=controller.id,
        old_view2d_revision=controller.current_view2d_revision,
        new_view2d_revision=next_view2d_revision,
        view=next_view,
        view_snapshot_id=view_snapshot_id,
        layout_snapshot_id=action.layout_snapshot_id or expected_layout_snapshot_id,
    )


def _reject_navigation_action(
    controller: View2DNavigationController,
    action: NavigationAction,
    code: NavigationDiagnosticCode,
    message: str,
) -> NavigationResult:
    return NavigationResult(
        accepted=False,
        controller_id=controller.id,
        old_view2d_revision=action.view2d_revision,
        diagnostics=(f"{code.value}: {message}",),
        layout_snapshot_id=action.layout_snapshot_id,
    )
