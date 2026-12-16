"""Filled vector paths drawn as native distance-field markers.

Each path becomes one multi-channel distance field, made by Datoviz from the outline. The field
has no color or size, so every marker batch of a scene that repeats a path shares its symbol.
"""

from __future__ import annotations

import ctypes
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import MarkerSymbol, MarkerVisual, View2D
from gsp.protocol.visuals import CoordinateSpace

from ._axes3d import active_data_offset
from ._state import DVZ_QUERY_CAPABILITY_ITEM, DatovizV04Unsupported
from ._surface_quads import _destroy_function
from .colors import _marker_fill_colors, _rgba8
from .geometry import _adapt_visual_positions, _diameters_from_pixel_diameters, _positions_3d
from .native_api import (
    _add_visual_to_panel,
    _datoviz_marker_diagnostics,
    _is_null_handle,
    _require_datoviz_success,
    _set_alpha_mode_if_translucent,
    _set_marker_style,
    _set_query_capabilities,
    _set_visual_data,
    _visual_attach_desc,
)

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

# Each symbol has its own native set, and a Datoviz scene holds 64 sets.
MAX_SYMBOLS = 64

_FIELD_SIZE = 128
# Half extent of the frame over the half extent of the path. The margin holds the stroke.
_FRAME_MARGIN = 1.75
# Texels of distance range. A short range keeps more precision, a long one allows small markers
# and wide strokes. Half of the longest range is still inside the frame margin.
_RANGES = (8, 16, 32, 48)
_INVALID_ID = 0xFFFFFFFF
_REQUIRED = (
    "dvz_marker_set_symbols",
    "dvz_symbol_image_desc",
    "dvz_symbol_set",
    "dvz_symbol_svg_path_frame",
)
_COMMANDS = {1: ("M", 1), 2: ("L", 1), 3: ("Q", 2), 4: ("C", 3)}

_Point = tuple[float, float]
_Key = tuple[str, float, int]


def _refuse(reason: str) -> DatovizV04Unsupported:
    return DatovizV04Unsupported(f"path marker symbol is unsupported: {reason}")


def _svg_path(symbol: MarkerSymbol) -> tuple[str, float, bool]:
    """Return SVG data (y down), the half extent about the anchor, and whether it is closed."""
    parts: list[str] = []
    drawn: list[_Point] = []
    closed = True
    start = last = (0.0, 0.0)
    open_contour = False
    i = 0
    while i < len(symbol.codes):
        code = symbol.codes[i]
        if code == 79:
            parts.append("Z")
            last, open_contour = start, False
            i += 1
            continue
        command, count = _COMMANDS[code]
        points = [(float(x), -float(y)) for x, y in symbol.vertices[i : i + count]]
        i += count
        if code == 1:
            closed = closed and (not open_contour or last == start)
            start, open_contour = points[0], True
        elif all(point == last for point in points):
            continue  # A segment without length has no direction.
        parts.append(command + " ".join(f"{x!r},{y!r}" for x, y in points))
        drawn += points
        last = points[-1]
    closed = closed and (not open_contour or last == start)
    array = np.array(drawn, dtype=np.float64)
    if not np.all(np.ptp(array, axis=0) > 0):
        raise _refuse("the path has no area")
    return "".join(parts), float(np.max(np.abs(array))), closed


def _stroke_width(visual: MarkerVisual, symbol: MarkerSymbol) -> float:
    """Return the visible centered stroke, in canvas pixels."""
    if visual.stroke_width == 0:
        return 0.0
    if not symbol.edge_matches_face:
        edge = _rgba8(visual.stroke_color)
        if edge[3] == 0:
            return 0.0
    if symbol.join != "round":
        raise _refuse(f"a stroke needs round joins, not {symbol.join}")
    return float(visual.stroke_width)


def _distance_range(sizes: npt.NDArray[np.float32], stroke: float, half_extent: float) -> int:
    """Choose the shortest range that holds the stroke and antialiasing of every marker."""
    painted = sizes if stroke else sizes[sizes > 0]
    smallest = float(np.min(painted, initial=math.inf))
    if smallest > 0:
        texels = (_FIELD_SIZE - 1) / (2 * _FRAME_MARGIN * half_extent * smallest)
        needed = (stroke + 1.0) * texels
        for value in _RANGES:
            if needed <= value:
                return value
    if stroke:
        raise _refuse("the stroke is too wide for the smallest marker")
    return _RANGES[-1]


def _native_symbol(renderer: DatovizV04ProtocolRenderer, key: _Key) -> tuple[Any, int]:
    """Return the symbol set and id of one path, creating them once per native scene."""
    cache: dict[_Key, tuple[Any, int]] | None = getattr(renderer, "_distance_symbols", None)
    if cache is None:
        cache = {}
        setattr(renderer, "_distance_symbols", cache)
    if key in cache:
        return cache[key]
    if len(cache) >= MAX_SYMBOLS:
        raise _refuse(f"a scene holds at most {MAX_SYMBOLS} path symbols")
    dvz = renderer.dvz
    svg, half_frame, distance_range = key
    symbols = dvz.dvz_symbol_set(renderer.scene, 0)
    if _is_null_handle(symbols):
        raise _refuse("Datoviz has no free symbol set")
    desc = dvz.dvz_symbol_image_desc()
    desc.distance_range_px = float(distance_range)
    frame = (ctypes.c_double * 4)(-half_frame, -half_frame, half_frame, half_frame)
    native_desc = ctypes.byref(desc) if isinstance(desc, ctypes.Structure) else desc
    symbol_id = int(
        dvz.dvz_symbol_svg_path_frame(
            symbols, b"gsp-path", svg.encode(), frame, _FIELD_SIZE, _FIELD_SIZE, native_desc
        )
    )
    # Scene sets cannot be freed. Remember a failure so that a retry does not use up another.
    cache[key] = (symbols, symbol_id)
    return cache[key]


def add_distance_marker(renderer: DatovizV04ProtocolRenderer, visual: MarkerVisual) -> Any:
    """Draw a batch of one filled path, with an optional centered stroke."""
    symbol = visual.symbol
    if symbol is None or symbol.kind != "path":
        raise ValueError("a distance marker requires a path symbol")
    dvz = renderer.dvz
    missing = _datoviz_marker_diagnostics(dvz) + tuple(
        f"missing {name}" for name in _REQUIRED if not callable(getattr(dvz, name, None))
    )
    if missing:
        raise _refuse(", ".join(missing))
    if (
        visual.coordinate_space is not CoordinateSpace.DATA
        or visual.positions.shape[1] != 2
        or not isinstance(renderer.view, View2D)
        or renderer.view3d is not None
    ):
        raise _refuse("it requires 2D DATA positions in a View2D")
    canvas = renderer.resolved_canvas
    if not (
        math.isclose(canvas.canvas_to_host_scale_x, canvas.canvas_to_host_scale_y)
        and math.isclose(canvas.device_scale_x, canvas.device_scale_y)
    ):
        raise _refuse("it requires an isotropic canvas scale")

    colors = _marker_fill_colors(visual, color_scales=renderer.color_scales)
    stroke = _stroke_width(visual, symbol)
    svg, half_extent, closed = _svg_path(symbol)
    if stroke and not closed:
        raise _refuse("a stroke needs closed contours")
    sizes = _diameters_from_pixel_diameters(visual.sizes, len(visual.positions))
    # Antialiasing spans one framebuffer pixel.
    framebuffer_scale = renderer._canvas_px_scale() * canvas.device_scale_x
    distance_range = _distance_range(
        sizes * np.float32(framebuffer_scale), stroke * framebuffer_scale, half_extent
    )
    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            renderer.view,
            renderer.transform_resources,
            cpu_map_data_to_view=renderer._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(renderer),
        )
    )
    symbols, symbol_id = _native_symbol(
        renderer, (svg, _FRAME_MARGIN * half_extent, distance_range)
    )
    if symbol_id == _INVALID_ID:
        raise _refuse("Datoviz could not build its distance field")

    native = dvz.dvz_marker(renderer.scene, 0)
    if _is_null_handle(native):
        raise DatovizV04Unsupported(
            "Datoviz marker visual allocation failed (scene visual capacity reached?)"
        )
    try:
        _require_datoviz_success(
            dvz.dvz_marker_set_symbols(native, symbols), "Datoviz marker symbol binding failed"
        )
        # Width and color are visual state. Changing paint never changes the atlas frame.
        edge = (
            np.array([0, 0, 0, 255], dtype=np.uint8)
            if symbol.edge_matches_face
            else visual.stroke_color
        )
        _set_marker_style(
            dvz,
            native,
            edge,
            renderer._scale_canvas_px(stroke),
            edge_from_face=symbol.edge_matches_face and stroke > 0,
        )
        edge_rgba = _rgba8(edge)
        blend = edge_rgba.reshape(1, 4) if stroke and edge_rgba[3] < 255 else colors
        _set_alpha_mode_if_translucent(dvz, native, blend)
        _set_query_capabilities(dvz, native, DVZ_QUERY_CAPABILITY_ITEM)
        _set_visual_data(dvz, native, "position", positions)
        _set_visual_data(dvz, native, "color", colors)
        # The frame includes padding for both the outline and AA.
        squares = sizes * (2 * _FRAME_MARGIN * half_extent)
        _set_visual_data(dvz, native, "diameter_px", renderer._scale_canvas_px_array(squares))
        # The distance-field shader turns clockwise for a positive angle.
        _set_visual_data(dvz, native, "angle", np.ascontiguousarray(-visual.angle_values()))
        _set_visual_data(dvz, native, "shape", np.full(len(positions), symbol_id, dtype=np.uint32))
        _add_visual_to_panel(
            dvz,
            renderer.panel,
            native,
            _visual_attach_desc(
                dvz,
                coord_space=renderer._visual_coord_space(visual.coordinate_space),
                z_layer=renderer.grid_band,
            ),
        )
    except Exception:
        destroy = _destroy_function(dvz)
        if callable(destroy):
            destroy(native)
        raise
    renderer.visuals[visual.id] = native
    renderer._retain_view2d_position_upload(
        visual.id,
        native,
        "position",
        visual.positions,
        visual.transform,
        visual.coordinate_space,
    )
    return native
