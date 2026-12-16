"""Optional RC4 retained titles, including resolved-layout placement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gsp_datoviz._text_markup import set_style_markup
from gsp.protocol import PanelTextGuide, PanelTextRole, ResolvedLayoutSnapshot, TitleAlignment

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

TITLE_ADAPTATION = "panel_text_title_adapted_native_reserve_or_consumed_title_box"
TITLE_UNSUPPORTED = "panel_text_title_unsupported_no_public_renderer_path"


def title_api_ready(dvz: Any) -> bool:
    """Probe optional bindings without importing Datoviz or creating resources."""
    return dvz is not None and all(
        callable(getattr(dvz, name, None))
        for name in (
            "dvz_panel_title_desc",
            "dvz_panel_title",
            "dvz_panel_title_set_style",
            "dvz_text_style",
        )
    )


_ALIGN_FLAGS = {
    TitleAlignment.LEFT: "DVZ_PANEL_TITLE_ALIGN_LEFT",
    TitleAlignment.RIGHT: "DVZ_PANEL_TITLE_ALIGN_RIGHT",
}


def align_title(dvz: Any, desc: Any, alignment: TitleAlignment) -> None:
    """Apply the same native title alignment on panel and figure bands."""
    from ._state import DatovizV04Unsupported

    if alignment is TitleAlignment.CENTER:
        return
    if not title_alignment_ready(dvz):
        raise DatovizV04Unsupported(
            "Datoviz panel titles cannot align left/right (needs DVZ_PANEL_TITLE_ALIGN_*)"
        )
    desc.title_flags |= int(getattr(dvz, _ALIGN_FLAGS[alignment]))


def title_alignment_ready(dvz: Any) -> bool:
    """Whether native titles align left/right over the plot (GSP-SCENE-022)."""
    return title_api_ready(dvz) and all(hasattr(dvz, name) for name in _ALIGN_FLAGS.values())


def add_panel_title(
    renderer: DatovizV04ProtocolRenderer,
    guide: PanelTextGuide,
    layout: ResolvedLayoutSnapshot | None,
) -> None:
    """Attach one retained title, preserving consumed plot geometry."""
    from ._state import DatovizV04Unsupported
    from .text import _text_renderer_value
    from .layout import _create_panel
    from .native_api import _ctypes_pointer_arg, _require_datoviz_success

    if guide.role is not PanelTextRole.TITLE:
        raise DatovizV04Unsupported("Datoviz panel subtitles are unsupported")
    dvz = renderer.dvz
    panel = renderer.panel
    # Explicit GSP style sizes are canvas px; Datoviz text and gaps are logical px
    # (the native runtime applies the device scale itself), as for axis text.
    font_size = guide.style.title_font_size_px
    if font_size is not None:
        font_size = renderer._scale_canvas_px(font_size)
    gap = guide.style.guide_margin_px
    if gap is not None:
        gap = renderer._scale_canvas_px(gap)
    multiline = "\n" in guide.text
    if "\r" in guide.text:
        raise DatovizV04Unsupported("Datoviz panel titles refuse carriage returns")
    if layout is not None:
        if multiline:
            raise DatovizV04Unsupported("consumed layouts support single-line titles only")
        bounds, font_size = _consumed_title_geometry(guide, layout)
        panel = _create_panel(dvz, renderer.figure, bounds)
        gap = 0.0
    desc = dvz.dvz_panel_title_desc()
    if guide.alignment is not TitleAlignment.CENTER:
        if layout is not None:
            raise DatovizV04Unsupported("consumed layouts support centred titles only")
        align_title(dvz, desc, guide.alignment)
    text = guide.text.encode("utf-8")
    desc.text = text
    if gap is not None:
        desc.gap_px = gap
    title = dvz.dvz_panel_title(panel, _ctypes_pointer_arg(desc))
    if not title:
        raise DatovizV04Unsupported(
            "Datoviz rejected the multi-line panel title (needs a Datoviz with multi-line "
            "titles, GSP-SCENE-022)"
            if multiline
            else "Datoviz rejected the panel title"
        )
    style = dvz.dvz_text_style()
    if font_size is None:
        from .guides import NATIVE_THEME_TITLE_PT, native_theme_px, renderer_native_theme_scale

        font_size = native_theme_px(NATIVE_THEME_TITLE_PT, renderer_native_theme_scale(renderer))
    style.size_px = font_size
    title_rgba = guide.style.title_rgba  # GSP-SCENE-036
    style.color[:] = (
        (32, 32, 32, 255) if title_rgba is None else tuple(round(255 * c) for c in title_rgba)
    )
    style.renderer = _text_renderer_value(dvz)
    set_style_markup(dvz, style, guide.markup)  # PLAN-MATH-1 M4
    _require_datoviz_success(
        dvz.dvz_panel_title_set_style(title, _ctypes_pointer_arg(style)),
        "Datoviz title style configuration failed",
    )
    # Native scene owns the objects; retain Python handles for inspection only.
    renderer.panel_title_handles[guide.id] = (panel, title)


def _consumed_title_geometry(guide: PanelTextGuide, layout: ResolvedLayoutSnapshot) -> Any:
    from ._state import DatovizV04Unsupported

    font_size = guide.style.title_font_size_px
    resolved = layout.only_panel()
    boxes = tuple(box for box in resolved.title_boxes if box.guide_id == guide.id)
    if len(boxes) != 1:
        raise DatovizV04Unsupported("consumed layout requires one matching title box")
    box = boxes[0].rect_px
    target = layout.render_target
    font_size = font_size if font_size is not None else box.height / 1.2
    # Native title construction starts with an 18px font. Leave room for it
    # before applying the final style, without changing the plot panel.
    height = max(23.0, 1.2 * font_size + 1.0)
    width = max(box.width, resolved.panel_rect_px.width)
    width = min(width, target.logical_width_px)
    x = max(0.0, min(box.x + box.width / 2 - width / 2, target.logical_width_px - width))
    y = box.y
    if target.pixel_origin.value != "top-left":
        y = target.logical_height_px - box.y - box.height
    # The source snapshot rounds the 3D viewport to whole logical pixels after
    # measuring its title. A title touching the top edge may then overhang by
    # half a pixel. Pin this auxiliary panel without moving the shared viewport.
    if -0.5 <= y < 0:
        y = 0.0
    if y < 0 or y + height > target.logical_height_px:
        raise DatovizV04Unsupported("consumed title panel extends outside the canvas")
    return (
        x / target.logical_width_px,
        y / target.logical_height_px,
        width / target.logical_width_px,
        height / target.logical_height_px,
    ), font_size


def refresh_consumed_titles(
    renderer: Any, guides: tuple[PanelTextGuide, ...], layout: ResolvedLayoutSnapshot
) -> None:
    from dataclasses import replace
    from .native_api import _ctypes_pointer_arg, _require_datoviz_success

    for guide in guides:
        handles = renderer.panel_title_handles.get(guide.id)
        if handles is None:
            continue
        one = replace(layout, panels=(layout.panel(guide.panel_id),))
        bounds, _ = _consumed_title_geometry(guide, one)
        desc = renderer.dvz.dvz_panel_desc()
        desc.x, desc.y, desc.width, desc.height = bounds
        _require_datoviz_success(
            renderer.dvz.dvz_panel_set_desc(handles[0], _ctypes_pointer_arg(desc)),
            "live consumed title placement failed",
        )
