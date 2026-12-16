"""Native ``TextVisual`` boxes and arrows as analytic rectangles of one glyph visual."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gsp.protocol import CoordinateSpace, StrokeCap, TextMarkup, TextVisual
from gsp.protocol.text_box import decoration_strokes
import numpy as np

from ._axes3d import active_data_offset
from ._state import DVZ_ALPHA_BLENDED, DatovizV04Unsupported
from ._font_roles import text_font
from ._text_markup import _measure_rc
from .geometry import _adapt_visual_positions, _positions_3d
from .native_api import (
    _add_visual_to_panel,
    _alpha_mode_value,
    _is_null_handle,
    _require_datoviz_success,
    _set_visual_data,
    _visual_attach_desc,
)
from .text import _text_renderer_value

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def native_text_widths(renderer: DatovizV04ProtocolRenderer, visual: TextVisual) -> list[float]:
    """Advance widths of plain items in GSP canvas pixels, measured with the native font."""
    dvz, scale = renderer.dvz, renderer._canvas_px_scale()
    if not callable(getattr(dvz, "dvz_text_measure", None)):
        raise DatovizV04Unsupported("text boxes require dvz_text_measure")
    widths = []
    for text, size in zip(visual.texts, visual.font_size_values(), strict=True):
        style = dvz.dvz_text_style()
        style.renderer = _text_renderer_value(dvz)
        font = text_font(renderer, visual.font_role.value)
        if font is not None:
            style.font = font
        rc, extent = _measure_rc(
            dvz, renderer.scene, text, float(size) * scale, style, TextMarkup.PLAIN
        )
        if rc != 0:
            raise DatovizV04Unsupported(f"dvz_text_measure refused {text!r}")
        widths.append(float(extent.width_px) / scale)
    return widths


def add_text_decoration(renderer: DatovizV04ProtocolRenderer, visual: TextVisual) -> Any:
    """Draw the box and arrow of one text visual; call before adding its glyphs.

    DATA anchors follow the view like the glyphs. AXES anchors use the plot viewport with a
    fixed controller, so they keep their plot fraction under navigation and resize.
    """
    from .visual_lowering import (
        _STROKE_PAD_PX,
        anchored_stroke_diagnostics,
    )

    dvz = renderer.dvz
    diagnostics = anchored_stroke_diagnostics(dvz)
    if diagnostics:
        raise DatovizV04Unsupported("text boxes are unavailable: " + ", ".join(diagnostics))
    if visual.id in renderer.panel_clip_visual_ids:
        # The plot viewport would cut the box where the glyphs continue.
        raise DatovizV04Unsupported("text boxes do not support ClipScope.PANEL")
    strokes = decoration_strokes(visual, native_text_widths(renderer, visual))
    if not len(strokes.widths_px):
        return None
    bounds, angles, rows = _geometry(renderer, strokes)
    anchors = np.asarray(np.repeat(visual.positions[:1], len(rows), axis=0), dtype=np.float64)
    axes_space = visual.coordinate_space is CoordinateSpace.AXES
    if axes_space:
        positions = _positions_3d((2.0 * anchors - 1.0).astype(np.float32))
    else:
        positions = _positions_3d(
            _adapt_visual_positions(
                visual.id,
                anchors,
                None,
                visual.coordinate_space,
                renderer.view,
                renderer.transform_resources,
                cpu_map_data_to_view=renderer._cpu_map_data_visuals_to_view,
                data_offset=active_data_offset(renderer),
            )
        )

    native = dvz.dvz_glyph(renderer.scene, 0)
    if _is_null_handle(native):
        raise DatovizV04Unsupported("Datoviz glyph visual allocation failed for a text box")
    _require_datoviz_success(
        dvz.dvz_visual_set_alpha_mode(
            native, _alpha_mode_value(dvz, "DVZ_ALPHA_BLENDED", DVZ_ALPHA_BLENDED)
        ),
        "Datoviz alpha blending configuration failed",
    )
    # A negative first UV bound selects the analytic rectangle; the second is its padding.
    texcoords = np.tile(np.array([-1.0, _STROKE_PAD_PX, 0.0, 0.0], np.float32), (len(rows), 1))
    _set_visual_data(dvz, native, "position", positions)
    _set_visual_data(dvz, native, "bounds", np.ascontiguousarray(bounds[rows]))
    _set_visual_data(dvz, native, "texcoords", texcoords)
    _set_visual_data(dvz, native, "color", np.ascontiguousarray(strokes.rgba[rows]))
    _set_visual_data(dvz, native, "angle", np.ascontiguousarray(angles[rows]))
    # The glyph pipeline needs a bound atlas, although rectangles never use its texel.
    from ._screen_geometry import bind_coverage

    bind_coverage(renderer, native)
    _add_visual_to_panel(
        dvz,
        renderer.panel,
        native,
        _visual_attach_desc(
            dvz,
            coord_space="view"
            if axes_space
            else renderer._visual_coord_space(visual.coordinate_space),
            z_layer=renderer.grid_band,
            controller_mode="fixed" if axes_space else "apply",
        ),
    )
    # A separate entry also keeps these glyphs out of an earlier, lower text batch.
    key = f"{visual.id}:decoration"
    renderer.visuals[key] = native
    renderer._retain_view2d_position_upload(
        key, native, "position", anchors, None, visual.coordinate_space
    )
    return native


def refresh_decoration(renderer: DatovizV04ProtocolRenderer, visual: TextVisual) -> None:
    native = renderer.visuals.get(f"{visual.id}:decoration")
    if native is None:
        return
    strokes = decoration_strokes(visual, native_text_widths(renderer, visual))
    bounds, angles, rows = _geometry(renderer, strokes)
    _set_visual_data(renderer.dvz, native, "bounds", np.ascontiguousarray(bounds[rows]))
    _set_visual_data(renderer.dvz, native, "angle", np.ascontiguousarray(angles[rows]))


def _geometry(renderer: DatovizV04ProtocolRenderer, strokes: Any) -> tuple[Any, Any, Any]:
    from .visual_lowering import _anchored_stroke_quads

    canvas = getattr(renderer, "resolved_canvas", None)
    scale = renderer._canvas_px_scale() * (
        0.5 * (canvas.device_scale_x + canvas.device_scale_y) if canvas else 1.0
    )
    bounds, angles = _anchored_stroke_quads(
        strokes.offsets_px * scale, strokes.widths_px * scale, StrokeCap.BUTT
    )
    rows = np.repeat(np.arange(len(bounds)), 6)  # Two triangles per stroke.
    return bounds, angles, rows
