"""Synchronous preparation and acceptance of complete 2D figure frames.

No renderer handles or Matplotlib source objects cross this boundary.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from threading import get_ident

from .scene import Scene
from .updates import prepare_visual_replacements
from .protocol import (
    CanvasSize,
    PointVisual,
    ImageVisual,
    FigureImageLayer,
    PixelOrigin,
    RenderTarget,
    ResolvedCanvas,
    ResolvedLayoutSnapshot,
    ResolvedPanelLayout,
    View2D,
    resolve_panel_layout_intent,
)
from .protocol.figure_layers import validate_figure_layer_size

FRAME_UPDATES_CAPABILITY = "scene.frame_updates.v1"
FRAME_OUTCOMES_CAPABILITY = "scene.frame_outcomes.v1"
FRAME_DATA_UPDATES_CAPABILITY = "scene.frame_data_updates.v1"
FrameDataVisual = PointVisual | ImageVisual


class FrameHeldError(RuntimeError):
    """Presentation is held; recover with a full render or close the owner."""


class FrameReason(str, Enum):
    NAVIGATION = "navigation"
    RESIZE = "resize"
    SOURCE = "source"


@dataclass(frozen=True, slots=True)
class FrameRequest:
    scene_id: str
    expected_revision: int
    base_layout_snapshot_id: str
    request_id: int
    source_generation: int
    reason: FrameReason
    canvas_size: CanvasSize
    resolved_canvas: ResolvedCanvas
    views2d: tuple[View2D, ...]
    layout_snapshot: ResolvedLayoutSnapshot


def _view_transforms(
    layout: ResolvedLayoutSnapshot, views: tuple[View2D, ...]
) -> ResolvedLayoutSnapshot:
    by_panel = {view.panel_id: view for view in views}
    panels = []
    for panel in layout.panels:
        view = by_panel.get(panel.panel_id)
        if view is None:
            panels.append(panel)
            continue
        rect = panel.plot_rect_px
        # GSP-SCENE-029: the affine part, applied after the per-axis scale.
        x0, x1 = view.scaled_x_range
        y0, y1 = view.scaled_y_range
        sx, sy = rect.width / (x1 - x0), -rect.height / (y1 - y0)
        panels.append(
            replace(
                panel,
                view_id=view.id,
                x_scale=view.x_scale,
                y_scale=view.y_scale,
                data_to_screen_transform=(
                    sx,
                    0.0,
                    rect.x - sx * x0,
                    0.0,
                    sy,
                    rect.y - sy * y1,
                    0.0,
                    0.0,
                    1.0,
                ),
            )
        )
    return replace(layout, panels=tuple(panels))


@dataclass(frozen=True, slots=True)
class FrameUpdate:
    request: FrameRequest
    layers: tuple[FigureImageLayer, ...]
    views2d: tuple[View2D, ...]
    layout_snapshot: ResolvedLayoutSnapshot
    visuals: tuple[FrameDataVisual, ...] = ()

    @classmethod
    def from_request(
        cls,
        request: FrameRequest,
        layers: tuple[FigureImageLayer, ...],
        *,
        views2d: tuple[View2D, ...] | None = None,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        visuals: tuple[FrameDataVisual, ...] = (),
    ) -> FrameUpdate:
        views = request.views2d if views2d is None else views2d
        return cls(
            request,
            layers,
            views,
            _view_transforms(
                request.layout_snapshot if layout_snapshot is None else layout_snapshot,
                views,
            ),
            visuals,
        )


@dataclass(frozen=True, slots=True)
class FrameReceipt:
    scene_id: str
    revision: int
    request_id: int
    source_generation: int
    layout_snapshot_id: str


FramePreparer = Callable[[FrameRequest], FrameUpdate | None]


class FrameOutcomeStatus(str, Enum):
    COMMITTED = "committed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class FrameOutcome:
    """One terminal producer notification, while presentation is still paused."""

    request: FrameRequest
    status: FrameOutcomeStatus
    receipt: FrameReceipt | None = None
    error: BaseException | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, FrameRequest) or not isinstance(
            self.status, FrameOutcomeStatus
        ):
            raise TypeError("frame outcomes require a FrameRequest and FrameOutcomeStatus")
        if self.status is FrameOutcomeStatus.COMMITTED:
            if not isinstance(self.receipt, FrameReceipt) or self.error is not None:
                raise ValueError("committed outcome requires a receipt and no error")
            if (
                self.receipt.scene_id != self.request.scene_id
                or self.receipt.request_id != self.request.request_id
                or self.receipt.source_generation != self.request.source_generation
                or self.receipt.layout_snapshot_id != self.request.layout_snapshot.snapshot_id
            ):
                raise ValueError("committed receipt does not match the frame request")
        elif self.status is FrameOutcomeStatus.CANCELLED:
            if self.receipt is not None or self.error is not None:
                raise ValueError("cancelled outcome cannot carry a receipt or error")
        elif self.receipt is not None or not isinstance(self.error, BaseException):
            raise ValueError("failed outcome requires an error and no receipt")


FrameOutcomeHandler = Callable[[FrameOutcome], None]


def initial_frame_layout(scene: Scene, canvas: ResolvedCanvas) -> ResolvedLayoutSnapshot:
    target = RenderTarget(
        canvas.canvas_width_px,
        canvas.canvas_height_px,
        device_scale=canvas.framebuffer_per_canvas_px,
        dpi=canvas.output_dpi,
        pixel_origin=PixelOrigin.TOP_LEFT,
        query_coordinate_space="plot",
    )
    views = {v.panel_id: v.id for v in scene.views2d}
    return _view_transforms(
        ResolvedLayoutSnapshot(
            f"layout:frame:{scene.id}:initial",
            target,
            tuple(
                ResolvedPanelLayout(
                    p.panel_id, p.panel_rect_px, p.panel_rect_px, view_id=views.get(p.panel_id)
                )
                for p in resolve_panel_layout_intent(scene.panel_layout, target)
            ),
        ),
        scene.views2d,
    )


class FrameSubscription:
    def __init__(self, close: Callable[[], None]) -> None:
        self._close: Callable[[], None] | None = close

    def close(self) -> None:
        if self._close is not None:
            self._close()
            self._close = None


class FrameCoordinator:
    """One GUI-thread owner; adapters supply the guarded backend commit."""

    def __init__(
        self,
        *,
        current: Callable[[], tuple[Scene, int, ResolvedLayoutSnapshot]],
        resolve: Callable[[CanvasSize], ResolvedCanvas],
        apply: Callable[[Scene, ResolvedCanvas, ResolvedLayoutSnapshot], None],
        accept: Callable[[Scene], int],
        hold: Callable[[], None],
        pause: Callable[[], None],
        resume: Callable[[], None],
        cleanup: Callable[[], None] | None = None,
        data_updates: bool = False,
        preflight: Callable[[Scene], None] | None = None,
    ) -> None:
        self._current, self._resolve = current, resolve
        self._apply, self._accept, self._hold = apply, accept, hold
        self._pause, self._resume = pause, resume
        self._cleanup = cleanup
        if type(data_updates) is not bool:
            raise TypeError("data_updates must be a bool")
        self._data_updates = data_updates
        self._preflight = preflight
        self._owner = get_ident()
        self._handler: FramePreparer | None = None
        self._on_outcome: FrameOutcomeHandler | None = None
        self._notifying = False
        self._subscription_serial = 0
        self._serial = 0
        self.source_generation = 0
        # Submitted logical operations, never physical GPU transfer counters.
        self.traffic = dict.fromkeys(
            (
                "frames_committed",
                "view_updates",
                "point_visual_updates",
                "point_items_uploaded",
                "image_visual_updates",
                "image_texels_uploaded",
                "layer_uploads",
                "layer_replacements",
            ),
            0,
        )
        self.state = "ready"

    @property
    def can_draw(self) -> bool:
        return self.state == "ready"

    @property
    def has_preparer(self) -> bool:
        return self._handler is not None and self.state != "closed"

    def invalidate(self) -> None:
        """An external surface change failed preparation; no new frame is safe."""
        self.require_ready()
        self.state = "held"
        self._hold()

    def require_ready(self) -> None:
        self.require_owner()
        if self.state == "held":
            raise FrameHeldError("frame coordinator is held")
        if self.state != "ready":
            raise RuntimeError(f"frame coordinator is {self.state}")

    def require_owner(self) -> None:
        if get_ident() != self._owner:
            raise RuntimeError("frame updates require the owning GUI thread")

    def subscribe(
        self, handler: FramePreparer, *, on_outcome: FrameOutcomeHandler | None = None
    ) -> FrameSubscription:
        self.require_ready()
        if not callable(handler):
            raise TypeError("frame preparer must be callable")
        if on_outcome is not None and not callable(on_outcome):
            raise TypeError("frame outcome handler must be callable")
        if self._handler is not None:
            raise RuntimeError("scene already has a frame preparer")
        self._handler = handler
        self._on_outcome = on_outcome
        self._subscription_serial += 1
        token = self._subscription_serial

        def unsubscribe() -> None:
            if self.state == "closed":
                return
            self.require_owner()
            if self._notifying or self.state in ("preparing", "committing"):
                raise RuntimeError("cannot unsubscribe during a frame transaction")
            if self._subscription_serial == token:
                self._handler = None
                self._on_outcome = None

        return FrameSubscription(unsubscribe)

    def refresh(
        self,
        *,
        expected_revision: int,
        source_generation: int,
        views2d: tuple[View2D, ...] | None = None,
        canvas_size: CanvasSize | None = None,
        reason: FrameReason = FrameReason.SOURCE,
    ) -> FrameReceipt | None:
        self.require_ready()
        if self._handler is None:
            raise RuntimeError("scene requires a frame preparer")
        handler, on_outcome = self._handler, self._on_outcome
        scene, revision, old_layout = self._current()
        from .scene import _require_explicit_mutation_layout

        _require_explicit_mutation_layout(scene)
        if type(expected_revision) is not int or expected_revision != revision:
            raise ValueError("frame update has a stale expected_revision")
        if type(source_generation) is not int or source_generation < self.source_generation:
            raise ValueError("frame update has a stale or invalid source_generation")
        if not isinstance(reason, FrameReason):
            raise TypeError("reason must be a FrameReason")
        size = scene.canvas_size if canvas_size is None else canvas_size
        if not isinstance(size, CanvasSize):
            raise TypeError("frame update requires a CanvasSize")
        if scene.canvas_size is not None and size.reference_dpi != scene.canvas_size.reference_dpi:
            raise ValueError("frame updates cannot change reference DPI; render a new scene")
        views = scene.views2d if views2d is None else views2d
        _validate_views(scene, views)
        resolved = self._resolve(size)
        self._serial += 1
        target = RenderTarget(
            resolved.canvas_width_px,
            resolved.canvas_height_px,
            device_scale=resolved.framebuffer_per_canvas_px,
            dpi=resolved.output_dpi,
            pixel_origin=PixelOrigin.TOP_LEFT,
            query_coordinate_space="plot",
        )
        if (target.framebuffer_width_px, target.framebuffer_height_px) != (
            resolved.framebuffer_width,
            resolved.framebuffer_height,
        ):
            raise ValueError("frame target cannot represent the resolved canvas scale")
        panels = []
        for panel in resolve_panel_layout_intent(scene.panel_layout, target):
            old = old_layout.panel(panel.panel_id)
            a, b = old.panel_rect_px, panel.panel_rect_px
            p = old.plot_rect_px
            plot = replace(
                p,
                x=b.x + (p.x - a.x) * b.width / a.width,
                y=b.y + (p.y - a.y) * b.height / a.height,
                width=p.width * b.width / a.width,
                height=p.height * b.height / a.height,
            )
            panels.append(ResolvedPanelLayout(panel.panel_id, b, plot, view_id=old.view_id))
        layout = _view_transforms(
            ResolvedLayoutSnapshot(
                f"layout:frame:{scene.id}:{self._serial}",
                target,
                tuple(panels),
            ),
            views,
        )
        request = FrameRequest(
            scene.id,
            revision,
            old_layout.snapshot_id,
            self._serial,
            source_generation,
            reason,
            size,
            resolved,
            views,
            layout,
        )
        self.state = "preparing"
        attempted = False
        receipt: FrameReceipt | None = None
        failure: BaseException | None = None
        backend_failure = False
        try:
            self._pause()
            attempted = True
            update = handler(request)
            if update is None:
                return None
            if not isinstance(update, FrameUpdate) or update.request is not request:
                raise ValueError("frame preparer returned an unrelated or stale request")
            _validate_views(scene, update.views2d)
            if not isinstance(update.layers, tuple) or any(
                not isinstance(x, FigureImageLayer) for x in update.layers
            ):
                raise TypeError("frame layers must be a tuple of FigureImageLayer values")
            if [(x.id, x.phase, x.order) for x in update.layers] != [
                (x.id, x.phase, x.order) for x in scene.figure_layers
            ]:
                raise ValueError("frame update cannot change layer topology or order")
            validate_figure_layer_size(
                update.layers, resolved.framebuffer_width, resolved.framebuffer_height
            )
            fresh = update.layout_snapshot
            if fresh.snapshot_id != layout.snapshot_id or fresh.render_target != target:
                raise ValueError("frame layout identity or target does not match request")
            if tuple(p.panel_id for p in fresh.panels) != tuple(p.panel_id for p in layout.panels):
                raise ValueError("frame layout must contain all panels in scene order")
            if any(
                p.panel_rect_px != q.panel_rect_px
                or p.view_id != q.view_id
                or p.guide_boxes
                or p.guide_anchors
                or p.tick_label_boxes
                or p.axis_label_boxes
                or p.title_boxes
                or p.legend_boxes
                or p.colorbar_boxes
                for p, q in zip(fresh.panels, layout.panels, strict=True)
            ):
                raise ValueError("frame layout cannot change panel allocations or add guides")
            if fresh != _view_transforms(fresh, update.views2d):
                raise ValueError("frame layout has stale view transforms")
            if type(update.visuals) is not tuple:
                raise TypeError("frame visuals must be a tuple")
            if update.visuals:
                if not self._data_updates:
                    raise ValueError("adapter does not support scene.frame_data_updates.v1")
                if request.reason is not FrameReason.SOURCE:
                    raise ValueError("visual replacements require a SOURCE frame")
                if request.source_generation <= self.source_generation:
                    raise ValueError("visual replacements require a new source_generation")
                visuals = prepare_visual_replacements(scene, update.visuals)
            else:
                visuals = scene.visuals
            latest_scene, latest_revision, latest_layout = self._current()
            if (
                latest_scene is not scene
                or latest_revision != revision
                or latest_layout.snapshot_id != old_layout.snapshot_id
            ):
                raise ValueError("frame base changed during preparation")
            updated = replace(
                scene,
                visuals=visuals,
                views2d=update.views2d,
                figure_layers=update.layers,
                canvas_size=size,
            )
            if self._preflight is not None:
                self._preflight(updated)
            self.state = "committing"
            try:
                self._apply(updated, resolved, fresh)
                accepted = self._accept(updated)
            except BaseException:
                backend_failure = True
                raise
            self.source_generation = source_generation
            self.traffic["frames_committed"] += 1
            if scene.views2d != update.views2d:
                self.traffic["view_updates"] += 1
            receipt = FrameReceipt(
                scene.id, accepted, request.request_id, source_generation, fresh.snapshot_id
            )
            return receipt
        except BaseException as error:
            failure = error
            raise
        finally:
            if attempted and on_outcome is not None:
                outcome = FrameOutcome(
                    request,
                    FrameOutcomeStatus.FAILED
                    if failure is not None
                    else FrameOutcomeStatus.COMMITTED
                    if receipt is not None
                    else FrameOutcomeStatus.CANCELLED,
                    receipt,
                    failure,
                )
                self._notifying = True
                try:
                    on_outcome(outcome)
                except BaseException as callback_error:
                    self.state = "held"
                    self._hold()
                    if failure is not None:
                        if not isinstance(callback_error, Exception):
                            raise callback_error from failure
                        failure.add_note(f"frame outcome observer failed: {callback_error!r}")
                        raise failure
                    raise
                finally:
                    self._notifying = False
            if backend_failure:
                self.state = "held"
                self._hold()
            if self.state in ("preparing", "committing"):
                try:
                    self._resume()
                except BaseException:
                    self.state = "held"
                    self._hold()
                    raise
                self.state = "ready"

    def close(self) -> None:
        if get_ident() != self._owner:
            raise RuntimeError("frame close requires the owning GUI thread")
        if self._notifying or self.state in ("preparing", "committing"):
            raise RuntimeError("cannot close during a frame transaction")
        if self.state == "closed":
            return
        self._pause()
        if self._cleanup is not None:
            self._cleanup()
        self._handler = None
        self._on_outcome = None
        self.state = "closed"


def _validate_views(scene: Scene, views: tuple[View2D, ...]) -> None:
    if not isinstance(views, tuple) or any(not isinstance(x, View2D) for x in views):
        raise TypeError("frame views must be a tuple of View2D values")
    if [(v.id, v.panel_id, v.kind, v.aspect_policy) for v in views] != [
        (v.id, v.panel_id, v.kind, v.aspect_policy) for v in scene.views2d
    ]:
        raise ValueError("frame update cannot change view topology")
