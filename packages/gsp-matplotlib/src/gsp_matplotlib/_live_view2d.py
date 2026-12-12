"""Native axes synchronization with canonical session-owned View2D state."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable
from typing import Any

from gsp import Scene
from gsp.protocol import View2D

from .layout import resolve_matplotlib_layout_snapshot
from ._axes2 import update_extra_guides
from .guides import render_axis_guides
from .protocol_renderer import MatplotlibProtocolRenderResult
from ._panel_state import _replace_resolved_panel, _set_panel_view_snapshot_id


class _MatplotlibLiveView2DBinding:
    """Synchronize native axes limits with one canonical session-owned View2D."""

    def __init__(
        self,
        *,
        result: MatplotlibProtocolRenderResult,
        scene: Scene,
        view: View2D,
        axes: Any,
    ) -> None:
        self.result = result
        self.scene = scene
        self.view = view
        self.axes = axes
        self.revision_index = 1
        self.view2d_revision = "view-rev:matplotlib-live-1"
        self.view_snapshot_id = (
            result.view_snapshot_id_for_panel(view.panel_id) or "view-snapshot:matplotlib-live-1"
        )
        self._applying_canonical_view = False
        self.home = view
        self.layout_stale = False
        self._device_scale = float(getattr(result.figure.canvas, "device_pixel_ratio", 1.0))
        self._drag: tuple[float, float] | None = None
        self._canvas_size = tuple(result.figure.canvas.get_width_height())
        self._closed = False
        self.frame_propose: Callable[[View2D], bool] | None = None
        self.frame_resize: Callable[[], None] | None = None
        self._callback_ids = (
            axes.callbacks.connect("xlim_changed", self._on_native_limits),
            axes.callbacks.connect("ylim_changed", self._on_native_limits),
        )
        self._canvas_callbacks = (
            result.figure.canvas.mpl_connect("button_press_event", self._press),
            result.figure.canvas.mpl_connect("button_release_event", self._release),
            result.figure.canvas.mpl_connect("motion_notify_event", self._move),
            result.figure.canvas.mpl_connect("scroll_event", self._scroll),
            result.figure.canvas.mpl_connect("resize_event", self._resize),
            result.figure.canvas.mpl_connect("close_event", self._close_event),
        )
        _set_panel_view_snapshot_id(result, view.panel_id, self.view_snapshot_id)

    @property
    def closed(self) -> bool:
        return self._closed

    def apply_canonical_view(self, view: View2D) -> None:
        """Apply accepted canonical state without recursively accepting callbacks."""
        if self._closed:
            raise RuntimeError("live View2D binding is closed")
        if view.id != self.view.id or view.panel_id != self.view.panel_id:
            raise ValueError("canonical View2D target does not match live binding")
        propose = getattr(self, "frame_propose", None)
        if propose is not None:
            if not propose(view):
                self._drag = None
            return
        self._applying_canonical_view = True
        try:
            self.axes.set_xlim(view.x_range)
            self.axes.set_ylim(view.y_range)
        finally:
            self._applying_canonical_view = False
        self._accept_view(view)

    def close(self) -> None:
        if self._closed:
            return
        for callback_id in self._callback_ids:
            self.axes.callbacks.disconnect(callback_id)
        for callback_id in self._canvas_callbacks:
            self.result.figure.canvas.mpl_disconnect(callback_id)
        self._drag = None
        self._closed = True

    def _active(self) -> bool:
        toolbar = getattr(self.result.figure.canvas, "toolbar", None)
        return (
            not self._closed
            and not self.layout_stale
            and not getattr(toolbar, "mode", "")
            and self.axes.bbox.width > 0
            and self.axes.bbox.height > 0
        )

    def _press(self, event: Any) -> None:
        if not self._active() or event.inaxes is not self.axes or event.button != 1:
            return
        if event.dblclick:
            self._drag = None
            self.apply_canonical_view(self.home)
            self.result.figure.canvas.draw_idle()
        else:
            self._drag = (event.x, event.y)

    def _release(self, event: Any) -> None:
        self._drag = None

    def _move(self, event: Any) -> None:
        if self._drag is None:
            return
        if not self._active():
            self._drag = None
            return
        x, y = self._drag
        self._drag = (event.x, event.y)
        x0, x1 = self.view.x_range
        y0, y1 = self.view.y_range
        dx = (event.x - x) / self.axes.bbox.width * (x1 - x0)
        dy = (event.y - y) / self.axes.bbox.height * (y1 - y0)
        self.apply_canonical_view(
            replace(self.view, x_range=(x0 - dx, x1 - dx), y_range=(y0 - dy, y1 - dy))
        )
        self.result.figure.canvas.draw_idle()

    def _scroll(self, event: Any) -> None:
        if not self._active() or event.inaxes is not self.axes or not event.step:
            return
        factor = 1.1 ** max(-20, min(20, event.step))
        x0, x1 = self.view.x_range
        y0, y1 = self.view.y_range
        x = x0 + (event.x - self.axes.bbox.x0) / self.axes.bbox.width * (x1 - x0)
        y = y0 + (event.y - self.axes.bbox.y0) / self.axes.bbox.height * (y1 - y0)
        self.apply_canonical_view(
            replace(
                self.view,
                x_range=(x + (x0 - x) / factor, x + (x1 - x) / factor),
                y_range=(y + (y0 - y) / factor, y + (y1 - y) / factor),
            )
        )
        self.result.figure.canvas.draw_idle()

    def _resize(self, event: Any) -> None:
        refresh_frame = getattr(self, "frame_resize", None)
        if refresh_frame is not None:
            refresh_frame()
            return
        size = tuple(self.result.figure.canvas.get_width_height())
        scale = float(getattr(self.result.figure.canvas, "device_pixel_ratio", 1.0))
        if (
            size != self._canvas_size or scale != self._device_scale or self.layout_stale
        ) and self.result.layout_was_consumed:
            self.layout_stale = True
            refresh = getattr(self, "layout_refresh", None)
            if refresh is not None:
                refresh()
            self._drag = None
        self._canvas_size = size
        self._device_scale = scale

    def _close_event(self, event: Any) -> None:
        self.close()

    def _on_native_limits(self, _axes: Any) -> None:
        if self._closed or self._applying_canonical_view:
            return
        axes = self.axes
        x0, x1 = axes.get_xlim()
        y0, y1 = axes.get_ylim()
        if getattr(self, "frame_propose", None) is not None:
            # Native limit notifications occur after mutation. Undo them without
            # a draw, then prepare/commit the complete candidate frame.
            axes.set_xlim(self.view.x_range, emit=False)
            axes.set_ylim(self.view.y_range, emit=False)
            self.apply_canonical_view(
                replace(
                    self.view,
                    x_range=(float(x0), float(x1)),
                    y_range=(float(y0), float(y1)),
                )
            )
            return
        self._accept_view(
            replace(
                self.view,
                x_range=(float(x0), float(x1)),
                y_range=(float(y0), float(y1)),
            )
        )

    def _accept_view(self, view: View2D) -> None:
        if view == self.view:
            return
        self.revision_index += 1
        self.view = view
        self._applying_canonical_view = True
        try:
            render_axis_guides(
                self.axes,
                view,
                tuple(guide for guide in self.scene.axis_guides if guide.view_id == view.id),
            )
            update_extra_guides(self.axes, view)  # ARCH-AXES-2: twins follow (F6)
        finally:
            self._applying_canonical_view = False
        self.view2d_revision = f"view-rev:matplotlib-live-{self.revision_index}"
        self.view_snapshot_id = f"view-snapshot:matplotlib-live-{self.revision_index}"
        if not self.result.layout_was_consumed:
            panel_snapshot = resolve_matplotlib_layout_snapshot(
                self.result.figure,
                self.axes,
                snapshot_id=f"layout:matplotlib-live-{self.revision_index}",
                panel_id=view.panel_id,
                view=view,
                axis_guides=tuple(
                    guide for guide in self.scene.axis_guides if guide.view_id == view.id
                ),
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
                _replace_resolved_panel(self.result.layout_snapshot, panel_snapshot),
            )
        _set_panel_view_snapshot_id(self.result, view.panel_id, self.view_snapshot_id)
