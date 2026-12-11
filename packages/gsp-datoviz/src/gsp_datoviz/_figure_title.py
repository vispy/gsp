"""Figure title guides realized as a native title on a reserved, viewless band panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gsp.protocol import FigureTitleGuide

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

FIGURE_TITLE_ADAPTATION = (
    "figure_title_native_panel_title_on_reserved_band: one viewless native panel covers the "
    "producer-reserved band and carries the native top-centred title; gaps centre the line "
    "vertically using the native 1.2 em title line box, keeping the one-pixel plot the "
    "native reserve requires"
)
LINE_BOX_EM = 1.2


def add_figure_title(renderer: DatovizV04ProtocolRenderer, guide: FigureTitleGuide) -> None:
    """Create the band panel and its native title; native objects stay scene-owned."""
    from ._state import DatovizV04Unsupported
    from ._titles import title_api_ready
    from .layout import _create_panel
    from .native_api import (
        _ctypes_pointer_arg,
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
    gap_px = max(0.0, (band_px - LINE_BOX_EM * size_px - 1.0) / 2.0)
    desc = dvz.dvz_panel_title_desc()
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
    _require_datoviz_success(
        dvz.dvz_panel_title_set_style(title, _ctypes_pointer_arg(style)),
        "Datoviz figure title style does not fit its band",
    )
    _require_datoviz_success(
        dvz.dvz_panel_title_set_layout(title, 0.0, renderer._scale_canvas_px(gap_px)),
        "Datoviz figure title layout does not fit its band",
    )
    renderer.figure_title_handles[guide.id] = (panel, title)
