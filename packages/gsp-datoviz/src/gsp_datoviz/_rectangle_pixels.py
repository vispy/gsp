"""One physical ITEM sample and a separate continuous pointer on a verified frame."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer
    from gsp.protocol import ResolvedLayoutSnapshot
import ctypes
import math
from dataclasses import dataclass

from gsp.protocol import PixelOrigin
from .native_api import _is_null_handle

_Pair = tuple[float, float]


# Error bound for checking a native inverse, never applied to choose a cell.
_MAX_PIXEL_ERROR = 1 / 64


def _convert(renderer: Renderer, op: Any, pair: _Pair) -> _Pair | None:
    dvz = renderer.dvz
    out = (ctypes.c_double * 2)()
    if not op(renderer.panel, dvz.DVZ_PANEL_COORD_PANEL_PX, (ctypes.c_double * 2)(*pair), out):
        return None
    return (out[0], out[1]) if all(map(math.isfinite, out)) else None


@dataclass(frozen=True)
class RectanglePixels:
    origin: tuple[float, float]
    scale: float
    sample: tuple[float, float]
    pointer: tuple[float, float]
    cell: tuple[int, int]

    def _roundtrip(
        self, renderer: Renderer, data: _Pair | None, local: _Pair, *, sample: bool
    ) -> bool:
        if data is None or not all(map(math.isfinite, data)):
            return False
        back = _convert(renderer, renderer.dvz.dvz_panel_data_to_position, data)
        if back is None or any(
            abs(u - v) * self.scale > _MAX_PIXEL_ERROR for u, v in zip(back, local)
        ):
            return False
        return (
            not sample
            or tuple(math.floor((o + x) * self.scale) for o, x in zip(self.origin, back))
            == self.cell
        )

    def matches(self, raw: Any) -> bool:
        # The current DvzQueryResult.framebuffer_position stores *logical* figure pixels.
        expected = tuple(math.floor((n + 0.5) / self.scale) for n in self.cell)
        return (
            tuple(raw.panel_position) == self.sample and tuple(raw.framebuffer_position) == expected
        )

    def inverse(self, renderer: Renderer, raw: Any) -> _Pair | None:
        if not self._roundtrip(renderer, tuple(raw.data_position[:2]), self.sample, sample=True):
            return None
        native = renderer.dvz.dvz_panel_position_to_data
        center = _convert(renderer, native, self.sample)
        if not self._roundtrip(renderer, center, self.sample, sample=True):
            return None
        data = _convert(renderer, native, self.pointer)
        return data if self._roundtrip(renderer, data, self.pointer, sample=False) else None


def rectangle_pixels(
    renderer: Renderer, layout: ResolvedLayoutSnapshot, coordinate: _Pair
) -> RectanglePixels | None:
    """Require the guide-free native panel to be precisely the consumed DATA plot."""
    from ._axes3d import active_data_offset

    dvz = renderer.dvz
    target = layout.render_target
    panel = layout.only_panel()
    scale = target.device_scale
    if (
        scale not in (1, 2)
        or renderer.view2d_axis_state is not None
        or active_data_offset(renderer) is not None
        or not all(
            callable(getattr(dvz, name, None))
            for name in ("dvz_panel_position_to_data", "dvz_panel_data_to_position")
        )
    ):
        return None
    for rect in (panel.panel_rect_px, panel.plot_rect_px):
        if not all(
            float(n * scale).is_integer() for n in (rect.x, rect.y, rect.width, rect.height)
        ):
            return None
    handle = dvz.dvz_panel_resolve_frame(renderer.panel)
    if _is_null_handle(handle):
        return None
    info = dvz.DvzPanelFrameInfo()
    try:
        if not dvz.dvz_panel_frame_info(handle, ctypes.byref(info)):
            return None
    finally:
        dvz.dvz_panel_frame_unref(handle)
    width, height = target.framebuffer_width_px, target.framebuffer_height_px
    if (
        not info.has_view2d
        or (info.logical_width_px, info.logical_height_px)
        != (target.logical_width_px, target.logical_height_px)
        or (info.framebuffer_width_px, info.framebuffer_height_px) != (width, height)
        or (info.device_scale_x, info.device_scale_y) != (scale, scale)
    ):
        return None
    plot = panel.plot_rect_px
    bottom = target.pixel_origin is PixelOrigin.BOTTOM_LEFT
    top = target.logical_height_px - plot.y - plot.height if bottom else plot.y
    origin = (plot.x, top)
    for r in (info.panel_rect_px, info.plot_rect_px):
        if (r.x, r.y, r.width, r.height) != (*origin, plot.width, plot.height):
            return None
    u, v = (a * scale for a in coordinate)
    col, row = math.floor(u), height - 1 - math.floor(v) if bottom else math.floor(v)
    if not (0 <= col < width and 0 <= row < height):
        return None
    local = ((col + 0.5) / scale - plot.x, (row + 0.5) / scale - top)
    pointer = (u / scale - plot.x, (height - v if bottom else v) / scale - top)
    result = RectanglePixels(origin, scale, local, pointer, (col, row))
    # With linear primary attachments the affine map is determined by the
    # corners. Also check interior anchors against the live native transform.
    if renderer.view is None:
        return None
    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1), (0.25, 0.5), (0.75, 0.25)):
        expected = (a * plot.width, b * plot.height)
        x, y = renderer.view.x_range, renderer.view.y_range
        data = (x[0] + a * (x[1] - x[0]), y[1] + b * (y[0] - y[1]))
        if not result._roundtrip(renderer, data, expected, sample=False):
            return None
    return result
