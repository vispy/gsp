"""Direct mouse navigation for canonical projected 3D scenes."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

from gsp import Scene
from gsp.protocol import (
    Camera3D,
    OrthographicProjection3D,
    Pan3DPayload,
    View3D,
    Zoom3DPayload,
    pan_view3d,
    resolve_view3d_projection_snapshot,
    zoom_view3d,
)
from gsp.protocol.view3d import trackball_camera3d

from ._axes3d import render_axes3d_guide
from ._panel_state import (
    _replace_resolved_panel,
    _set_panel_view_snapshot_id,
    _snapshot_for_panel,
)
from .layout import resolve_matplotlib_layout_snapshot
from .protocol_renderer import (
    MatplotlibProtocolRenderResult,
    _render_protocol_panel_visuals,
)


class _MatplotlibLiveView3DBinding:
    """Keep mouse gestures, rendered artists and query camera snapshots together."""

    def __init__(
        self,
        *,
        result: MatplotlibProtocolRenderResult,
        scene: Scene,
        view: View3D,
        axes: Any,
        depth_order: str = "legacy",
    ) -> None:
        self.result, self.scene, self.view, self.axes = result, scene, view, axes
        self.home = view
        self.depth_order = depth_order
        self.closed = False
        self.layout_stale = False
        self._device_scale = float(getattr(result.figure.canvas, "device_pixel_ratio", 1.0))
        # Resolve orbit from the press pose so coalescing motion events cannot change roll.
        self._orbit_anchor: tuple[Camera3D, tuple[float, float]] | None = None
        self._drag: tuple[float, float, Any] | None = None
        self._size = tuple(result.figure.canvas.get_width_height())
        canvas = result.figure.canvas
        self._callbacks = (
            canvas.mpl_connect("button_press_event", self._press),
            canvas.mpl_connect("button_release_event", self._release),
            canvas.mpl_connect("motion_notify_event", self._move),
            canvas.mpl_connect("scroll_event", self._scroll),
            canvas.mpl_connect("resize_event", self._resize),
            canvas.mpl_connect("close_event", self._close_event),
        )

    def _cancel_drag(self) -> None:
        self._drag = None
        self._orbit_anchor = None

    def _active(self) -> bool:
        toolbar = getattr(self.result.figure.canvas, "toolbar", None)
        return (
            not self.closed
            and not self.layout_stale
            and not getattr(toolbar, "mode", "")
            and self.axes.bbox.width > 0
            and self.axes.bbox.height > 0
        )

    def _ndc(self, x: float, y: float) -> tuple[float, float]:
        box = self.axes.bbox
        return (2.0 * (x - box.x0) / box.width - 1.0, 2.0 * (y - box.y0) / box.height - 1.0)

    def _press(self, event: Any) -> None:
        if not self._active() or event.inaxes is not self.axes:
            return
        if event.dblclick:
            self._cancel_drag()
            self._accept(
                replace(
                    self.view,
                    camera=self.home.camera,
                    projection=self.home.projection,
                    revision=self.view.revision + 1,
                )
            )
        elif event.button in (1, 3):
            self._drag = (event.x, event.y, event.button)
            self._orbit_anchor = (self.view.camera, self._ndc(event.x, event.y))

    def _release(self, event: Any) -> None:
        if event.x is not None and event.y is not None:
            self._move(event)
        self._cancel_drag()

    def _move(self, event: Any) -> None:
        if self._drag is None or event.x is None or event.y is None:
            return
        if not self._active():
            self._cancel_drag()
            return
        x, y, button = self._drag
        self._drag = (event.x, event.y, button)
        if event.x == x and event.y == y:
            return
        if button == 1:
            anchor = self._orbit_anchor
            if anchor is None:
                self._cancel_drag()
                return
            camera_at_press, start = anchor
            camera = trackball_camera3d(camera_at_press, start, self._ndc(event.x, event.y))
            self._accept(replace(self.view, camera=camera, revision=self.view.revision + 1))
        else:
            projection = self.view.projection
            if isinstance(projection, OrthographicProjection3D):
                x_span = projection.xlim[1] - projection.xlim[0]
                y_span = projection.ylim[1] - projection.ylim[0]
            else:
                distance = math.dist(self.view.camera.eye, self.view.camera.target)
                y_span = 2.0 * distance * math.tan(math.radians(projection.fov_y_degrees) / 2.0)
                x_span = y_span * (
                    projection.aspect_ratio or self.axes.bbox.width / self.axes.bbox.height
                )
            self._accept(
                pan_view3d(
                    self.view,
                    Pan3DPayload(
                        delta_view_right=-(event.x - x) / self.axes.bbox.width * x_span,
                        delta_view_up=-(event.y - y) / self.axes.bbox.height * y_span,
                    ),
                )
            )

    def _scroll(self, event: Any) -> None:
        if self._active() and event.inaxes is self.axes and event.step:
            self._cancel_drag()
            self._accept(
                zoom_view3d(self.view, Zoom3DPayload(scale=1.1 ** max(-20, min(20, event.step))))
            )

    def _resize(self, event: Any) -> None:
        size = tuple(self.result.figure.canvas.get_width_height())
        scale = float(getattr(self.result.figure.canvas, "device_pixel_ratio", 1.0))
        if self.closed or (
            size == self._size and scale == self._device_scale and not self.layout_stale
        ):
            return
        self._size = size
        self._device_scale = scale
        self._cancel_drag()
        if self.result.layout_was_consumed:
            self.layout_stale = True
            refresh = getattr(self, "layout_refresh", None)
            if refresh is not None:
                refresh()
        else:
            self._accept(self.view)

    def _accept(self, view: View3D) -> None:
        self.view = view
        ids = {visual.id for visual in self.scene.visuals_for_panel(view.panel_id)}
        # Preserve panel guides and the native axes itself, including its event identity.
        for artist in tuple(self.axes.get_children()):
            if artist.get_gid() in ids or ids.intersection(getattr(artist, "_gsp_visual_ids", ())):
                artist.remove()
        _render_protocol_panel_visuals(
            self.axes,
            self.scene.visuals_for_panel(view.panel_id),
            view3d=view,
            color_scales={scale.id: scale for scale in self.scene.color_scales},
            transform_resources={resource.id: resource for resource in self.scene.transforms},
            visual_z_orders={item.visual_id: item.z_order for item in self.scene.attachments},
            depth_order=self.depth_order,
        )
        for guide in self.scene.axes3d_guides:
            if guide.view_id == view.id:
                render_axes3d_guide(
                    self.axes, view, guide, background_rgba=self.scene.background_rgba
                )
        if not self.result.layout_was_consumed:
            panel = resolve_matplotlib_layout_snapshot(
                self.result.figure,
                self.axes,
                panel_id=view.panel_id,
                view3d=view,
                snapshot_id=f"layout:matplotlib-live-3d-{view.revision}",
                panel_text_guides=tuple(
                    guide
                    for guide in self.scene.panel_text_guides
                    if guide.panel_id == view.panel_id
                ),
                panel_rect_px=self.result.layout_snapshot.panel(view.panel_id).panel_rect_px,
            )
            object.__setattr__(
                self.result,
                "layout_snapshot",
                _replace_resolved_panel(self.result.layout_snapshot, panel),
            )
        projection = resolve_view3d_projection_snapshot(
            view, layout_snapshot=_snapshot_for_panel(self.result.layout_snapshot, view.panel_id)
        )
        snapshots = tuple(
            (panel_id, projection if panel_id == view.panel_id else old)
            for panel_id, old in self.result.panel_view3d_projection_snapshots
        )
        object.__setattr__(self.result, "panel_view3d_projection_snapshots", snapshots)
        if len(snapshots) == 1:
            object.__setattr__(self.result, "view3d_projection_snapshot", projection)
        _set_panel_view_snapshot_id(
            self.result, view.panel_id, projection.view_projection_snapshot_id
        )
        self.result.figure.canvas.draw_idle()

    def _close_event(self, event: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.closed:
            return
        self._cancel_drag()
        for callback in self._callbacks:
            self.result.figure.canvas.mpl_disconnect(callback)
        self.closed = True
