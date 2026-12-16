"""Data-anchored screen-space triangles (``primitivevisual.pixel_offset.v1``).

The glyph shader moves each vertex from its anchor to ``mix(bounds.xy, bounds.zw, corner)``.
Equal bound pairs make the corner irrelevant, so each vertex takes any pixel offset and a
glyph visual draws arbitrary triangles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import PrimitiveVisual

from ._axes3d import active_data_offset
from ._state import DVZ_ALPHA_BLENDED, DatovizV04Unsupported
from .colors import _primitive_colors
from .geometry import _adapt_visual_positions, _positions_3d
from .native_api import (
    _add_visual_to_panel,
    _alpha_mode_value,
    _is_null_handle,
    _require_datoviz_success,
    _set_visual_data,
    _visual_attach_desc,
)
from .visual_lowering import anchored_stroke_diagnostics

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def _upload_bounds(
    renderer: DatovizV04ProtocolRenderer, offsets_px: npt.NDArray[Any], dvz_visual: Any
) -> None:
    """Write collapsed glyph bounds, in framebuffer pixels with +y down."""
    canvas = renderer.resolved_canvas
    scale = renderer._canvas_px_scale() * 0.5 * (canvas.device_scale_x + canvas.device_scale_y)
    local = np.asarray(offsets_px, dtype=np.float64) * (scale, -scale)
    bounds = np.ascontiguousarray(np.tile(local, (1, 2)), dtype=np.float32)
    _set_visual_data(renderer.dvz, dvz_visual, "bounds", bounds)


def refresh_marker_mesh(renderer: DatovizV04ProtocolRenderer, visual: PrimitiveVisual) -> None:
    """Rewrite the offsets of a realized visual after the canvas display scale changed."""
    if visual.offsets_px is not None:
        _upload_bounds(renderer, visual.offsets_px, renderer.visuals[visual.id])


def add_marker_mesh(renderer: DatovizV04ProtocolRenderer, visual: PrimitiveVisual) -> Any:
    """Draw the triangles of ``visual`` in source order as one glyph visual."""
    if visual.offsets_px is None:
        raise ValueError("a marker mesh requires offsets_px")
    dvz = renderer.dvz
    diagnostics = anchored_stroke_diagnostics(dvz)  # Same glyph and field entry points.
    if diagnostics:
        raise DatovizV04Unsupported(
            "primitivevisual.pixel_offset.v1 is unavailable: " + ", ".join(diagnostics)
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
    count = len(positions)
    dvz_visual = dvz.dvz_glyph(renderer.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz glyph visual allocation failed (scene visual capacity reached?)"
        )
    _require_datoviz_success(
        dvz.dvz_visual_set_alpha_mode(
            dvz_visual, _alpha_mode_value(dvz, "DVZ_ALPHA_BLENDED", DVZ_ALPHA_BLENDED)
        ),
        "Datoviz alpha blending configuration failed",
    )
    _set_visual_data(dvz, dvz_visual, "position", positions)
    _upload_bounds(renderer, visual.offsets_px, dvz_visual)
    _set_visual_data(dvz, dvz_visual, "texcoords", np.full((count, 4), 0.5, dtype=np.float32))
    _set_visual_data(dvz, dvz_visual, "color", _primitive_colors(visual, renderer.color_scales))
    _set_visual_data(dvz, dvz_visual, "angle", np.zeros(count, dtype=np.float32))
    # An opaque white texel is full coverage under every glyph atlas encoding.
    from ._screen_geometry import bind_coverage

    bind_coverage(renderer, dvz_visual)
    _add_visual_to_panel(
        dvz,
        renderer.panel,
        dvz_visual,
        _visual_attach_desc(
            dvz,
            coord_space=renderer._visual_coord_space(visual.coordinate_space),
            z_layer=renderer.grid_band,
        ),
    )
    renderer.visuals[visual.id] = dvz_visual
    renderer._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position",
        visual.positions,
        visual.transform,
        visual.coordinate_space,
    )
    return dvz_visual
