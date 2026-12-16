"""Vector marker symbols drawn by the analytic Datoviz stock symbol shader.

One native batch shares a disc or an outline of at most 16 vertices. The GPU rotates, scales and
strokes it once per item, and integrates its coverage over each pixel.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import MarkerSymbol, MarkerVisual, View2D
from gsp.retained import RetainedStructureError

from ._state import DatovizV04Unsupported
from .colors import _marker_fill_colors, _rgba8_broadcast
from .native_api import (
    _add_visual_to_panel,
    _enum_value,
    _is_null_handle,
    _visual_attach_desc,
    current_attach_domains,
)

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

# Native V1 codes (``DvzStockSymbol*CodeV1``).
_TOPOLOGY = {"disc": 0, "polygon": 1, "star": 1, "polyline": 2, "spokes": 3, "open_polygon": 4}
_JOIN = {"round": 0, "miter": 1, "bevel": 2}
_CAP = {"butt": 0, "projecting": 1, "round": 2}
_SPLIT = {"none": 0, "left": 1, "right": 2, "top": 3, "bottom": 4}
_STROKE_ONLY = ("polyline", "spokes")
_MAX_ITEMS = 1048576


def analytic_marker_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Why this runtime cannot draw analytic symbols (empty when it can)."""
    required = ("dvz_stock_symbol_desc_v1", "dvz_stock_symbol_v1", "dvz_visual_destroy")
    return tuple(f"missing {name}" for name in required if not callable(getattr(dvz, name, None)))


def _refusal(renderer: DatovizV04ProtocolRenderer, visual: MarkerVisual) -> str | None:
    """Return the first reason the native batch cannot represent this visual."""
    symbol = visual.symbol
    if symbol is None or symbol.kind not in _TOPOLOGY:
        return "a disc, polygon, open_polygon, star, polyline or spokes symbol is required"
    if not isinstance(renderer.view, View2D) or renderer.view3d is not None:
        return "a 2D data view is required"
    if renderer._cpu_map_data_visuals_to_view or current_attach_domains() != (0, 0):
        return "only the primary native data domain is supported"
    canvas = renderer.resolved_canvas
    if (
        canvas.canvas_to_host_scale_x != canvas.canvas_to_host_scale_y
        or canvas.device_scale_x != canvas.device_scale_y
    ):
        return "isotropic canvas and device scales are required"
    if not 1 <= len(visual.positions) <= _MAX_ITEMS:
        return f"a batch must have 1 to {_MAX_ITEMS} items"
    if symbol.kind in _STROKE_ONLY and not symbol.edge_matches_face:
        if np.any(_marker_fill_colors(visual, color_scales=None)[:, 3]):
            return "a stroke-only symbol requires transparent fill colors"
    return None


def _set_style(style: Any, symbol: MarkerSymbol, stroke_width: float) -> None:
    style.topology = _TOPOLOGY[symbol.kind]
    style.join = _JOIN[symbol.join]
    style.cap = _CAP[symbol.cap]
    style.split = _SPLIT[symbol.split]
    style.stroke_width_px = stroke_width
    style.alternate_rgba8[:] = symbol.alternate_rgba or (0, 0, 0, 0)
    style.vertex_count = len(symbol.vertices)
    vertices = np.zeros(len(style.vertices), dtype=np.float64)
    vertices[: 2 * len(symbol.vertices)] = np.asarray(symbol.vertices, np.float64).reshape(-1)
    style.vertices[:] = vertices.tolist()


def _set_span(span: Any, values: npt.NDArray[Any], ctype: Any) -> None:
    span.data = values.ctypes.data_as(ctypes.POINTER(ctype))
    span.byte_size = values.nbytes


def _item_lengths(values: Any, count: int, scale: float = 1.0) -> npt.NDArray[np.float64]:
    """Return one contiguous float64 value per item from a scalar or an ``(N,)`` array."""
    return np.ascontiguousarray(
        np.broadcast_to(np.asarray(values, dtype=np.float64) * scale, (count,))
    )


def _descriptor(
    renderer: DatovizV04ProtocolRenderer, visual: MarkerVisual, symbol: MarkerSymbol
) -> Any:
    """Describe the batch. The descriptor keeps the arrays behind its spans alive."""
    dvz = renderer.dvz
    count = len(visual.positions)
    scale = renderer._canvas_px_scale()
    stroke_width = float(visual.stroke_width) * scale
    positions = np.ascontiguousarray(visual.positions, dtype=np.float64)
    sizes = _item_lengths(visual.sizes, count, scale)
    angles = _item_lengths(visual.angle, count)
    face = _marker_fill_colors(visual, color_scales=None)
    edge = face if symbol.edge_matches_face else _rgba8_broadcast(visual.stroke_color, count)

    desc = dvz.dvz_stock_symbol_desc_v1()
    desc.item_count = count
    _set_style(desc.style, symbol, stroke_width)
    _set_span(desc.positions, positions, ctypes.c_double)
    _set_span(desc.nominal_sizes_px, sizes, ctypes.c_double)
    _set_span(desc.angles_rad, angles, ctypes.c_double)
    _set_span(desc.face_rgba8, face, ctypes.c_uint8)
    if stroke_width > 0:
        _set_span(desc.edge_rgba8, edge, ctypes.c_uint8)
    desc._arrays = (positions, sizes, angles, face, edge)
    return desc


def _refused(visual: MarkerVisual, reason: str) -> DatovizV04Unsupported:
    return DatovizV04Unsupported(
        f"Datoviz refused the analytic marker symbol {visual.id!r} ({reason})"
    )


def _create(
    renderer: DatovizV04ProtocolRenderer, visual: MarkerVisual, symbol: MarkerSymbol
) -> Any:
    """Copy the batch into one native visual. Native code validates every value."""
    dvz = renderer.dvz
    desc = _descriptor(renderer, visual, symbol)
    handle = ctypes.POINTER(dvz.DvzVisual)()
    result = dvz.dvz_stock_symbol_v1(renderer.scene, ctypes.byref(desc), ctypes.byref(handle))
    if result != 0 or _is_null_handle(handle):
        raise _refused(visual, "value out of range, or scene visual capacity reached")
    return handle


def prepare_analytic_update(
    renderer: DatovizV04ProtocolRenderer, visual: MarkerVisual, native: Any
) -> Callable[[], None]:
    """Validate a same-count replacement now; return its atomic native update."""
    dvz = renderer.dvz
    for name in ("dvz_stock_symbol_update_v1", "dvz_stock_symbol_validate_v1"):
        if not callable(getattr(dvz, name, None)):
            raise RetainedStructureError(f"marker symbol updates are unavailable: missing {name}")
    reason = _refusal(renderer, visual)
    if reason is not None:
        raise DatovizV04Unsupported(f"analytic marker symbol {visual.id!r}: {reason}")
    assert visual.symbol is not None
    desc = _descriptor(renderer, visual, visual.symbol)
    if dvz.dvz_stock_symbol_validate_v1(ctypes.byref(desc)) != 0:
        raise _refused(visual, "value out of range")

    def update() -> None:
        if dvz.dvz_stock_symbol_update_v1(native, ctypes.byref(desc)) != 0:
            raise _refused(visual, "retained update failed")

    return update


def add_analytic_marker(renderer: DatovizV04ProtocolRenderer, visual: MarkerVisual) -> Any:
    """Create and attach one symbol batch; register it only once it is attached."""
    dvz = renderer.dvz
    diagnostics = analytic_marker_diagnostics(dvz)
    if diagnostics:
        raise DatovizV04Unsupported(
            "analytic marker symbols are unavailable: " + ", ".join(diagnostics)
        )
    reason = _refusal(renderer, visual)
    if reason is not None:
        raise DatovizV04Unsupported(f"analytic marker symbol {visual.id!r}: {reason}")
    assert visual.symbol is not None
    attach = _visual_attach_desc(dvz, coord_space="data", z_layer=renderer.grid_band)
    attach.clip_rect = _enum_value(dvz, "DvzVisualClipRect", "DVZ_VISUAL_CLIP_PLOT", 2)
    attach.viewport_rect = _enum_value(dvz, "DvzVisualViewportRect", "DVZ_VISUAL_VIEWPORT_PLOT", 2)
    handle = _create(renderer, visual, visual.symbol)
    try:
        _add_visual_to_panel(dvz, renderer.panel, handle, attach)
    except DatovizV04Unsupported as error:
        dvz.dvz_visual_destroy(handle)
        raise DatovizV04Unsupported(
            f"analytic marker symbol {visual.id!r} could not be attached; "
            "it requires linear Cartesian 2D data axes"
        ) from error
    except Exception:
        dvz.dvz_visual_destroy(handle)
        raise
    renderer.visuals[visual.id] = handle
    return handle
