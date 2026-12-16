"""Figure title guides realized as a native title on a reserved, viewless band panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gsp_datoviz._text_markup import (
    native_formula_box_extent,
    native_text_extent,
    native_text_box_extent,
    set_style_markup,
)
from gsp.protocol import FigureTitleGuide, TextMarkup, is_formula

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

FIGURE_TITLE_ADAPTATION = (
    "figure_title_native_panel_title_on_reserved_band: one viewless native panel covers the "
    "producer-reserved band and carries the native top-centred title; gaps centre the line "
    "vertically using the measured native font/formula box and 1.2 em line advance, keeping the one-pixel plot the "
    "native reserve requires"
)
LINE_BOX_EM = 1.2


def add_figure_title(renderer: DatovizV04ProtocolRenderer, guide: FigureTitleGuide) -> None:
    """Create the band panel and its native title; native objects stay scene-owned."""
    from ._state import DatovizV04Unsupported
    from ._titles import align_title, title_api_ready
    from .layout import _create_panel
    from .native_api import (
        _ctypes_pointer_arg,
        _datoviz_call_succeeded,
        _require_datoviz_success,
        _set_panel_background_color,
    )
    from .text import _text_renderer_value

    dvz = renderer.dvz
    if not title_api_ready(dvz) or not callable(getattr(dvz, "dvz_panel_title_set_layout", None)):
        raise DatovizV04Unsupported("figure titles require the native panel title API")
    rect = guide.rect
    panel = _create_panel(dvz, renderer.figure, (rect.left, rect.top, rect.width, rect.height))
    _set_panel_background_color(dvz, panel, renderer.background_rgba8)
    size_px = guide.style.font_size_px
    if not size_px:
        from .guides import NATIVE_THEME_TITLE_PT, native_theme_px, renderer_native_theme_scale

        size_px = native_theme_px(NATIVE_THEME_TITLE_PT, renderer_native_theme_scale(renderer))
    band_px = rect.height * renderer.resolved_canvas.canvas_height_px
    # The native reserve (line box + 2 gaps) must leave a nonempty plot area in its
    # panel: keep one pixel free and split the rest evenly above and below the line.
    line_px = LINE_BOX_EM * size_px
    exact_box = False
    if is_formula(guide.text, guide.markup):
        # PLAN-MATH-1 M4: the native reserve is max(1.2 em, formula box) + 2 gaps. The box
        # comes from the NM4-01 extent fields when the runtime has them; a V0 extent only
        # reports ink, so the gap is then bisected against the native reserve below.
        # AUTO and MSDF can select different role-face metrics. Measure with the
        # renderer and style used below so the native reserve sees the same box.
        measure_style = dvz.dvz_text_style()
        measure_style.renderer = _text_renderer_value(dvz)
        measure_style.bold = guide.style.bold
        box = native_formula_box_extent(dvz, renderer.scene, guide.text, size_px, measure_style)
        if box is not None:
            exact_box = True
            line_px = max(line_px, box[0] + box[1])
        else:
            _w, ascent, descent = native_text_extent(
                dvz, renderer.scene, guide.text, size_px, measure_style
            )
            line_px = max(line_px, ascent + descent)
    else:
        # Plain native titles include the font descent too. A fixed 1.2 em estimate can
        # over-allocate the gap and make a fitting title fail its native reserve check.
        measure_style = dvz.dvz_text_style()
        measure_style.renderer = _text_renderer_value(dvz)
        measure_style.bold = guide.style.bold
        box = native_text_box_extent(
            dvz,
            getattr(renderer, "scene", None),
            guide.text,
            size_px,
            measure_style,
            TextMarkup.PLAIN,
        )
        if box is not None:
            line_px = max(line_px, box[0] + box[1])
    gap_px = max(0.0, (band_px - line_px - 1.0) / 2.0)
    desc = dvz.dvz_panel_title_desc()
    align_title(dvz, desc, guide.alignment)
    text = guide.text.encode("utf-8")
    desc.text = text
    desc.gap_px = 0.0
    title = dvz.dvz_panel_title(panel, _ctypes_pointer_arg(desc))
    if not title:
        raise DatovizV04Unsupported("Datoviz rejected the figure title (band too small?)")
    style = dvz.dvz_text_style()
    style.size_px = renderer._scale_canvas_px(size_px)
    rgba = guide.style.color_rgba
    style.color[:] = (32, 32, 32, 255) if rgba is None else tuple(round(255 * c) for c in rgba)
    style.bold = guide.style.bold
    style.renderer = _text_renderer_value(dvz)
    set_style_markup(dvz, style, guide.markup)  # PLAN-MATH-1 M4
    _require_datoviz_success(
        dvz.dvz_panel_title_set_style(title, _ctypes_pointer_arg(style)),
        "Datoviz figure title style does not fit its band",
    )
    ok = dvz.dvz_panel_title_set_layout(title, 0.0, renderer._scale_canvas_px(gap_px))
    if not _datoviz_call_succeeded(ok) and is_formula(guide.text, guide.markup) and not exact_box:
        # V0 DvzTextExtent (no box fields, NM4-01 open): keep the largest gap the band
        # accepts. With the box fields the gap is exact and a refusal is reported as is.
        ok = _largest_accepted_gap(dvz, title, renderer._scale_canvas_px(gap_px))
    _require_datoviz_success(ok, "Datoviz figure title layout does not fit its band")
    renderer.figure_title_handles[guide.id] = (panel, title)


def _largest_accepted_gap(dvz: object, title: object, upper_px: float) -> int:
    """Bisect the native-accepted title gap in ``[0, upper_px]``; return the last result code."""
    from .native_api import _datoviz_call_succeeded

    set_layout = dvz.dvz_panel_title_set_layout  # type: ignore[attr-defined]
    if not _datoviz_call_succeeded(set_layout(title, 0.0, 0.0)):
        return -1
    low, high = 0.0, float(upper_px)
    for _ in range(16):
        middle = (low + high) / 2.0
        if _datoviz_call_succeeded(set_layout(title, 0.0, middle)):
            low = middle
        else:
            high = middle
    return int(set_layout(title, 0.0, low))
