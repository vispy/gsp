"""Live navigation of immutable stock marker scenes.

Datoviz keeps stock rows, lengths and paint fixed while the panel domain, window size and
device scale change. Each frame it bounds the float32 error of every marker center, and it
rejects the *whole* frame when one center may be off by more than 1/64 physical pixel.
There is no native probe for a candidate view, so this module bounds the same arithmetic
before any change: a view outside the bound is refused and the accepted view stays shown.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from gsp.protocol import (
    NavigationPointerEvent,
    PanByAction,
    StockMarkerBatchV1,
    StockMarkerProfile,
    View2D,
    linked_view2d_updates,
)

from ._state import DatovizV04Unsupported
from ._stock_markers import _capacity, _live
from .native_api import _is_null_handle
from .navigation import _apply_view2d_navigation_action, _DatovizLiveView2DNavigation

if TYPE_CHECKING:
    from gsp.scene import Scene
    from ._state import NavigationAction
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer

# ``_stock_marker_stage`` in Datoviz: three roundings of scale, translation and position,
# then at most seven per stage of (P*V)*M*position. One more covers second-order terms.
_ROUNDING = 24 * 2.0**-24
_MAX_CENTER_ERROR_PX = 1.0 / 64
# Keep the DATA scale far from binary32 overflow and denormal flushing.
_SCALE_RANGE = (1e-30, 1e30)
_FLOAT32 = np.finfo(np.float32)
# Datoviz bounds the marker radius plus its stroke and antialiasing margin.
_MAX_REACH_PX = math.sqrt(float(_FLOAT32.max)) / 16

LIMIT_DIAGNOSTIC = (
    "stock_marker_navigation_limited: a pan or zoom was refused because Datoviz could not "
    "place every stock marker within 1/64 pixel"
)
INVALID_DIAGNOSTIC = (
    "stock_marker_navigation_invalid: a pan or zoom was refused because it has no valid view"
)
WIDENED_DIAGNOSTIC = (
    "stock_marker_view_widened: the window grew beyond the stock marker precision of the "
    "shown limits, so they were widened about their center"
)


class StockViewRefused(DatovizV04Unsupported):
    """A candidate view refused before any native change."""


def _axis_excess(limits: tuple[float, float], origin: float, reach: float, pixels: float) -> float:
    """Worst center error of one axis, relative to the native tolerance."""
    span = limits[1] - limits[0]
    scale = 2.0 / span if span else math.inf
    if not _SCALE_RANGE[0] < abs(scale) < _SCALE_RANGE[1]:
        return math.inf
    magnitude = abs(scale) * reach + abs((origin - limits[0]) * scale - 1.0)
    return magnitude * _ROUNDING * pixels / 2 / _MAX_CENTER_ERROR_PX


def _widen(limits: tuple[float, float], factor: float) -> tuple[float, float]:
    center = limits[0] + (limits[1] - limits[0]) / 2
    half = (limits[1] - limits[0]) / 2 * factor
    return (center - half, center + half)


@dataclass(frozen=True)
class _Lengths:
    """Retained logical lengths of one batch, as Datoviz stores them."""

    diameters: npt.NDArray[np.float32]
    stroke: np.float32
    edge: bool
    # Every profile but the open plus needs distinct inner and outer stroke radii.
    ring: bool

    def drawable(self, device_scale: float) -> bool:
        """Mirror the physical length checks of ``_stock_marker_stage``."""
        half = np.float32(0.5)
        with np.errstate(all="ignore"):
            scale = np.float32(device_scale)
            diameters = self.diameters * scale
            stroke = self.stroke * scale
            radii, half_stroke = diameters * half, stroke * half
            reach = diameters.astype(np.float64) * 0.5 + 2 * float(stroke) + 2
            valid = (radii >= _FLOAT32.tiny) & (reach <= _MAX_REACH_PX)
            if self.ring:
                valid &= radii + half_stroke != np.abs(radii - half_stroke)
        stroke_valid = half_stroke >= _FLOAT32.tiny if self.edge else stroke == 0
        return bool(stroke_valid and valid.all())


def _batch_lengths(visual: StockMarkerBatchV1, canvas_scale: float) -> _Lengths:
    edge = visual.edge_rgba8 is not None
    return _Lengths(
        (visual.nominal_sizes_px * canvas_scale).astype(np.float32),
        np.float32(visual.style.stroke_width_px * canvas_scale),
        edge,
        edge and visual.style.profile is not StockMarkerProfile.OPEN_PLUS,
    )


@dataclass
class StockLive:
    """Precision limits and failure state of one live stock marker scene."""

    renderer: Renderer
    # Per panel and batch: ((x origin, x reach), (y origin, y reach)).
    batches: dict[str, tuple[tuple[tuple[float, float], ...], ...]]
    extent: tuple[float, float]
    lengths: tuple[_Lengths, ...] = ()
    failure: Exception | None = field(default=None, init=False)
    _serial: int = field(default=0, init=False)
    _restoring: bool = field(default=False, init=False)

    def _views(self) -> dict[str, View2D]:
        renderer = self.renderer
        views = {s.view.id: s.view for s in renderer._panel_states.values() if s.view is not None}
        return views | {nav.view.id: nav.view for nav in renderer.live_navigations.values()}

    def _ratio(self, view: View2D, axes: tuple[bool, bool] = (True, True)) -> float:
        """Error ratio of one view alone, over the selected axes."""
        return max(
            (
                _axis_excess(limits, *batch[axis], self.extent[axis])
                for batch in self.batches.get(view.panel_id, ())
                for axis, limits in enumerate((view.x_range, view.y_range))
                if axes[axis]
            ),
            default=0.0,
        )

    def excess(self, view: View2D) -> float:
        """Error ratio of a candidate and of the linked ranges it would change."""
        views = self._views()
        ratios = [self._ratio(view)]
        for linked in linked_view2d_updates(self.renderer.view2d_links, views, view):
            old = views[linked.id]
            changed = (linked.x_range != old.x_range, linked.y_range != old.y_range)
            ratios.append(self._ratio(linked, changed))
        return max(ratios)

    def require_view(self, view: View2D) -> None:
        # A rollback must reach the native view even when the target has outgrown it.
        if not self._restoring and not self.excess(view) <= 1.0:
            raise StockViewRefused(LIMIT_DIAGNOSTIC)

    def require_lengths(self, device_scale: float) -> None:
        if not all(lengths.drawable(device_scale) for lengths in self.lengths):
            raise DatovizV04Unsupported(
                f"stock marker lengths cannot be drawn at device scale {device_scale:g}"
            )

    def report(self, diagnostic: str) -> None:
        if diagnostic not in self.renderer.live_layout_diagnostics:
            self.renderer.live_layout_diagnostics += (diagnostic,)

    def transact(self, action: Callable[[], None]) -> None:
        """Run one view change; on any error restore every changed view, then raise."""
        renderer = self.renderer
        active = renderer.panel_id
        renderer.activate_panel(active)  # Store the active view with the others.
        shown = {panel_id: state.view for panel_id, state in renderer._panel_states.items()}
        saved = [
            (n, n.view, n.controller, copy(n.adapter), n.revision_index, n._original_reserve)
            for n in renderer.live_navigations.values()
        ]
        try:
            action()
        except Exception:
            undo: list[Callable[[], None]] = []
            for nav, view, controller, adapter, revision, reserve in saved:
                nav.view, nav.controller, nav.adapter = view, controller, adapter
                nav.revision_index = revision
                if reserve is None:
                    undo.append(nav.restore_reserve)
            self._restore(shown, undo)
            raise
        finally:
            renderer.activate_panel(active)

    def _restore(self, shown: dict[str, View2D | None], undo: list[Callable[[], None]]) -> None:
        """Undo native changes; try every one before raising the first error."""
        renderer = self.renderer
        renderer.activate_panel(renderer.panel_id)

        def show(panel_id: str, view: View2D) -> None:
            renderer.activate_panel(panel_id)
            renderer.apply_retained_view2d_navigation(view)

        for panel_id, view in shown.items():
            # The renderer records a view just before it changes the native one.
            if view is not None and renderer._panel_states[panel_id].view is not view:
                undo.append(partial(show, panel_id, view))
        errors: list[Exception] = []
        self._restoring = True
        try:
            for step in undo:
                try:
                    step()
                except Exception as error:
                    errors.append(error)
        finally:
            self._restoring = False
        if errors:
            raise DatovizV04Unsupported(
                f"stock marker view rollback failed: {errors[0]}"
            ) from errors[0]

    def _fitted(self) -> dict[str, View2D]:
        """Stage the views that a larger target needs, linked ranges included."""
        shown = self._views()
        views = dict(shown)
        for view_id in shown:
            view = views[view_id]
            ratio = self._ratio(view)
            if ratio <= 1.0:
                continue
            if not math.isfinite(ratio):
                break
            # The error is inversely proportional to the span about a fixed center.
            factor = ratio * 1.01
            view = replace(
                view,
                x_range=_widen(view.x_range, factor),
                y_range=_widen(view.y_range, factor),
            )
            views[view_id] = view
            for linked in linked_view2d_updates(self.renderer.view2d_links, views, view):
                views[linked.id] = linked
        if not all(self._ratio(view) <= 1.0 for view in views.values()):
            raise DatovizV04Unsupported("stock marker view cannot fit the live window")
        return {view_id: view for view_id, view in views.items() if view is not shown[view_id]}

    def fit(self) -> None:
        """Widen the shown views that a larger target makes too imprecise, all or none."""
        staged = self._fitted()
        if not staged:
            return
        renderer = self.renderer
        navigations = {nav.view.id: nav for nav in renderer.live_navigations.values()}
        if not staged.keys() <= navigations.keys():
            raise DatovizV04Unsupported("stock marker view cannot fit the live window")

        def widen() -> None:
            # Adopt every range first, so that each native change sees consistent links.
            for view in staged.values():
                navigations[view.id].accept_linked_view(view)
            for view in staged.values():
                renderer.activate_panel(view.panel_id)
                renderer.apply_retained_view2d_navigation(view)

        self.transact(widen)
        self.report(WIDENED_DIAGNOSTIC)
        renderer.dvz.dvz_view_request_frame(renderer.live_view)

    def set_target(self, width: float, height: float) -> None:
        """Check the live target and the export target, which shares the native figure."""
        canvas = self.renderer.resolved_canvas
        self.extent = (
            max(float(width), float(canvas.framebuffer_width)),
            max(float(height), float(canvas.framebuffer_height)),
        )

    def after_frame(self, frames: int = 1) -> None:
        """Raise what ``frames`` native frames could not, and follow the window's actual size."""
        try:
            if self.failure is None:
                self._follow_target(frames)
        except Exception as error:
            self.failure = error
        if self.failure is not None:
            raise DatovizV04Unsupported(
                f"live stock marker scene failed; close it or render again: {self.failure}"
            ) from self.failure

    def _follow_target(self, frames: int) -> None:
        renderer = self.renderer
        previous = self._serial
        self._serial = int(renderer.dvz.dvz_view_render_serial(renderer.live_view))
        size = renderer.dvz.dvz_view_resolved_size(renderer.live_view)
        if size.framebuffer_width <= 0 or size.framebuffer_height <= 0:
            return  # Minimized.
        if size.device_scale_x != size.device_scale_y:
            raise DatovizV04Unsupported("stock marker dimensions require isotropic scaling")
        self.require_lengths(size.device_scale_x)
        # A window manager can size a window without a resize callback.
        self.set_target(size.framebuffer_width, size.framebuffer_height)
        self.fit()
        if self._serial < previous + frames:
            # dvz_app_run drops the status of a frame that was not submitted. Render again,
            # with the fitted views, to tell an unavailable surface from a rejected scene.
            if renderer.dvz.dvz_view_render_once(renderer.live_view) < 0:
                raise DatovizV04Unsupported("Datoviz could not render the stock marker frame")
            self._serial = int(renderer.dvz.dvz_view_render_serial(renderer.live_view))
        if self._serial == previous:
            return
        active = renderer.panel_id
        try:
            for panel_id in renderer._panel_states:
                renderer.activate_panel(panel_id)
                _capacity(renderer, 0)
        finally:
            renderer.activate_panel(active)


class StockNavigation(_DatovizLiveView2DNavigation):
    """View2D navigation whose view changes are all-or-nothing."""

    def _stock(self) -> StockLive:
        live = self.renderer.stock_live
        if not isinstance(live, StockLive):
            raise DatovizV04Unsupported("stock marker navigation is not admitted")
        return live

    def handle_input_event(self, _router: Any, event_ptr: Any, _user_data: Any) -> None:
        live = self.renderer.stock_live
        if live is None or live.failure is not None:
            return
        try:
            super().handle_input_event(_router, event_ptr, _user_data)
        except Exception as error:
            # ctypes would print and drop it. The event pump raises it instead.
            live.failure = error

    def handle_resize_event(self, event: Any) -> None:
        width = float(getattr(event, "framebuffer_width", 0))
        height = float(getattr(event, "framebuffer_height", 0))
        if width > 0 and height > 0:
            self._stock().set_target(width, height)
        super().handle_resize_event(event)

    def _apply_event(self, event: NavigationPointerEvent) -> None:
        live = self._stock()
        apply = super()._apply_event
        advanced = copy(self.adapter)
        advanced.set_panel_rect(self.panel_rect)
        action = advanced.handle_pointer_event(event)
        try:
            if action is not None:
                self._require_action(live, action)
            live.transact(lambda: apply(event))
        except StockViewRefused as error:
            if isinstance(action, PanByAction):
                # Follow the pointer, so that a reversed drag moves the view at once.
                self.adapter = advanced
            live.report(str(error))

    def _require_action(self, live: StockLive, action: NavigationAction) -> None:
        """Refuse a gesture before it changes any state; later errors are failures."""
        try:
            result = _apply_view2d_navigation_action(
                self.controller,
                self.view,
                self.panel_rect,
                action,
                next_view2d_revision=self.controller.current_view2d_revision,
                view_snapshot_id=None,
                expected_layout_snapshot_id=self.layout_snapshot_id,
            )
        except ValueError as error:
            raise StockViewRefused(INVALID_DIAGNOSTIC) from error
        if result.view is not None:
            live.require_view(result.view)

    def _refresh_view_after_viewport_change(self) -> None:
        super()._refresh_view_after_viewport_change()
        self._stock().fit()


def _admit(renderer: Renderer, scene: Scene) -> StockLive:
    if renderer._closed:
        raise RuntimeError("renderer is closed")
    if not renderer.stock_scene or _live(renderer.dvz) is None:
        raise DatovizV04Unsupported("live stock markers require a verified native scene")
    if (
        renderer.consumed_layout_snapshot is not None
        or renderer._authoritative_scene_layout_snapshot is not None
    ):
        raise DatovizV04Unsupported("live stock markers require adapter-resolved layout")
    for name in ("dvz_view_resolved_size", "dvz_view_render_serial", "dvz_view_request_frame"):
        if not callable(getattr(renderer.dvz, name, None)):
            raise DatovizV04Unsupported(f"live stock markers require {name}")
    batches = {}
    for panel in scene.panels:
        bounds = []
        for visual in scene.visuals_for_panel(panel.id):
            if isinstance(visual, StockMarkerBatchV1):
                # Native positions are stored relative to the first row.
                origin = visual.positions[0]
                reach = np.abs(visual.positions - origin).max(axis=0)
                bounds.append(tuple((float(o), float(r)) for o, r in zip(origin, reach)))
        batches[panel.id] = tuple(bounds)
    lengths = tuple(
        _batch_lengths(visual, renderer._canvas_px_scale())
        for visual in scene.visuals
        if isinstance(visual, StockMarkerBatchV1)
    )
    live = StockLive(renderer, batches, (0.0, 0.0), lengths)
    live.require_lengths(renderer.resolved_canvas.device_scale_x)
    live.set_target(0.0, 0.0)
    for view in live._views().values():
        live.require_view(view)
    return live


@contextmanager
def live_stock_scene(renderer: Renderer, scene: Scene) -> Iterator[None]:
    """Admit a stock scene while its window and navigation are created, or undo both."""
    if (
        not any(isinstance(v, StockMarkerBatchV1) for v in scene.visuals)
        or renderer.stock_live is not None
    ):
        yield
        return
    renderer.stock_live = _admit(renderer, scene)
    try:
        yield
    except BaseException:
        if renderer.live_view is None or _is_null_handle(renderer.live_view):
            # No window: the scene stays offscreen.
            renderer.live_view = None
            renderer.stock_live = None
        else:
            # Datoviz cannot destroy one view, and this window has no guard: retire its app.
            renderer.close()
        raise
