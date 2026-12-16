"""Datoviz realization of ``guide.legend.v1`` legend guides.

Datoviz's native ``dvz_legend`` draws square swatches for a categorical scale
outside the plot, so it cannot express line or marker handles, a frame, or a
box inside the plot. This module composes the legend from public Datoviz
primitives instead: a triangle-list frame, path strokes, triangle-list patches,
markers and screen-placed text, all attached in panel-local logical pixels
(``DVZ_VISUAL_COORD_PANEL_PIXEL``) with a fixed controller, so panning and
zooming never move the legend. The box position comes from the panel's resolved
plot rectangle and label widths from the font atlas used by Datoviz text.

The placement is resolved when the scene is built: a later live resize keeps
the box at its resolved panel-pixel position. This is reported as an
adaptation by the session.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import math
from typing import Any

import numpy as np
from gsp.protocol import (
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    LegendLayout,
    LegendMarker,
    MarkerShape,
    StrokeDash,
    TextMarkup,
    is_formula,
)

from ._state import DatovizV04Unsupported
from ._text_markup import native_text_width_px, set_style_markup
from .native_api import _ctypes_pointer_arg, _is_null_handle, _require_datoviz_success
from .text import _assign_rgba8, _text_renderer_value

LEGEND_ADAPTATION = (
    "legend_adapted: guide.legend.v1 is composed from panel-pixel Datoviz primitives; "
    "placement is resolved once against the plot rectangle and is not re-laid on live resize"
)
_SUPPORTED_MARKERS = (MarkerShape.DISC, MarkerShape.SQUARE, MarkerShape.TRIANGLE)
# Draw above data and grid, below the glyph visuals Datoviz places at INT32_MAX / 4.
_Z_FRAME = (2**31 - 1) // 4 - 3
_Z_HANDLE = (2**31 - 1) // 4 - 2
_CORNER_SEGMENTS = 6
_LINE_SPACING = 1.2
_FIT_TOLERANCE_PX = 0.5


class _AtlasGlyph(ctypes.Structure):
    """Public ``DvzTextAtlasGlyph`` layout (datoviz/scene/types.h).

    The generated Python binding declares this struct without fields, so the
    returned pointer is read through this mirror of the public C declaration.
    """

    _fields_ = [
        ("codepoint", ctypes.c_uint32),
        ("glyph_id", ctypes.c_uint32),
        ("advance", ctypes.c_float),
        ("xoff", ctypes.c_float),
        ("yoff", ctypes.c_float),
        ("width", ctypes.c_float),
        ("height", ctypes.c_float),
        ("plane_bounds", ctypes.c_float * 4),
        ("atlas_bounds", ctypes.c_float * 4),
        ("uv", ctypes.c_float * 4),
        ("valid", ctypes.c_bool),
    ]


@dataclass(frozen=True, slots=True)
class _TextMetrics:
    """Maximum line widths by entry and title width, in panel pixels."""

    widths: tuple[float, ...]
    title_width: float


@dataclass(frozen=True, slots=True)
class LegendBox:
    """Resolved legend geometry in panel-local pixels (top-left origin)."""

    x: float
    y: float
    width: float
    height: float
    title_center: tuple[float, float] | None
    handle_boxes: tuple[tuple[float, float, float, float], ...]
    label_anchors: tuple[tuple[float, float], ...]


def validate_legend_guide(guide: LegendGuide) -> None:
    """Refuse handle features this realization cannot draw faithfully."""
    for entry in guide.entries:
        marker = entry.handle.marker
        if marker is not None and marker.shape not in _SUPPORTED_MARKERS:
            raise DatovizV04Unsupported(
                f"legend marker shape {marker.shape.value!r} is unsupported by the Datoviz adapter"
            )


def resolve_legend_box(
    guide: LegendGuide,
    plot_rect: tuple[float, float, float, float],
    metrics: _TextMetrics,
    scale: float,
) -> LegendBox:
    """Lay out the legend columns (GSP-SCENE-027) against ``plot_rect`` (x, y, w, h)."""
    layout: LegendLayout = guide.layout
    fs = layout.font_size_px * scale
    tfs = layout.title_font_size_px * scale
    pad = layout.border_pad_px * scale
    spacing = layout.label_spacing_px * scale
    handle_w = layout.handle_length_px * scale
    handle_h = layout.handle_height_px * scale
    text_pad = layout.handle_text_pad_px * scale
    axes_pad = layout.border_axes_pad_px * scale
    column_gap = layout.column_spacing_px * scale

    columns = legend_columns(len(guide.entries), layout.columns)
    heights = [
        max(fs + entry.label.count("\n") * _LINE_SPACING * fs, handle_h) for entry in guide.entries
    ]
    column_widths = [
        handle_w + text_pad + max(metrics.widths[i] for i in column) for column in columns
    ]
    rows_h = max(
        sum(heights[i] for i in column) + (len(column) - 1) * spacing for column in columns
    )
    rows_w = sum(column_widths) + (len(columns) - 1) * column_gap
    title_h = tfs if guide.title is not None else 0.0
    title_gap = spacing if guide.title is not None else 0.0
    content_w = max(rows_w, metrics.title_width)
    width = content_w + 2.0 * pad
    height = title_h + title_gap + rows_h + 2.0 * pad

    fx, fy = guide.location.fractions
    px, py, pw, ph = plot_rect
    if guide.anchor is not None:
        # An anchor point is a zero-size container at a plot fraction.
        px, py, pw, ph = px + guide.anchor[0] * pw, py + guide.anchor[1] * ph, 0.0, 0.0
    x = px + axes_pad + fx * (pw - 2.0 * axes_pad - width)
    y = py + axes_pad + fy * (ph - 2.0 * axes_pad - height)

    title_center = (x + width / 2.0, y + pad + title_h / 2.0) if guide.title is not None else None
    top = y + pad + title_h + title_gap
    # Matplotlib packs the columns, top-aligned, from the content box's left edge.
    handle_boxes: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * len(
        guide.entries
    )
    label_anchors: list[tuple[float, float]] = [(0.0, 0.0)] * len(guide.entries)
    left = x + pad
    for column, column_w in zip(columns, column_widths, strict=True):
        row_top = top
        for index in column:
            center_y = row_top + heights[index] / 2.0
            row_top += heights[index] + spacing
            handle_boxes[index] = (left, center_y - handle_h / 2.0, handle_w, handle_h)
            label_anchors[index] = (left + handle_w + text_pad, center_y)
        left += column_w + column_gap
    return LegendBox(x, y, width, height, title_center, tuple(handle_boxes), tuple(label_anchors))


def require_legend_in_panel(
    guide: LegendGuide, box: LegendBox, panel_size: tuple[float, float], scale: float
) -> None:
    """Refuse an anchored legend that the panel scissor would cut."""
    if guide.anchor is None:
        return
    frame = guide.frame
    edge = 0.5 * frame.edge_width_px * scale if frame.visible else 0.0
    shadow = frame.shadow_offset_px * scale
    overflow = max(
        edge - box.x,
        edge - box.y,
        box.x + box.width + edge + shadow - panel_size[0],
        box.y + box.height + edge + shadow - panel_size[1],
    )
    if overflow > _FIT_TOLERANCE_PX:
        raise DatovizV04Unsupported(
            f"legend {guide.id!r} anchored at {guide.anchor} extends {overflow:.1f} px outside "
            "its panel; reserve a larger plot margin on that side"
        )


def legend_columns(count: int, columns: int) -> list[list[int]]:
    """Split entry indices into columns as Matplotlib does (``np.array_split``)."""
    base, extra = divmod(count, columns)
    out: list[list[int]] = []
    start = 0
    for column in range(columns):
        size = base + (1 if column < extra else 0)
        if size:
            out.append(list(range(start, start + size)))
        start += size
    return out


def legend_bounds(
    guide: LegendGuide, box: LegendBox, scale: float
) -> tuple[float, float, float, float]:
    """Outer painted bounds, including the frame stroke and its shadow."""
    frame = guide.frame
    edge = 0.5 * frame.edge_width_px * scale if frame.visible else 0.0
    shadow = frame.shadow_offset_px * scale if frame.visible else 0.0
    return (
        box.x - edge,
        box.y - edge,
        box.x + box.width + edge + shadow,
        box.y + box.height + edge + shadow,
    )


def check_legend_overlap(
    bounds: tuple[float, float, float, float], previous: list[tuple[float, float, float, float]]
) -> None:
    """Frames share one painter layer, so later frames cannot obscure earlier handles."""
    x0, y0, x1, y1 = bounds
    if any(
        x0 < right and y0 < bottom and left < x1 and top < y1
        for left, top, right, bottom in previous
    ):
        raise DatovizV04Unsupported("overlapping legends require independent painter layers")


def add_legend_guide(
    renderer: Any,
    guide: LegendGuide,
    *,
    occupied: list[tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Realize one legend on the renderer's active panel; return its native handles."""
    validate_legend_guide(guide)
    dvz = renderer.dvz
    scale = renderer._canvas_px_scale()
    plot_rect, panel_size = _panel_local_rects(dvz, renderer.panel)
    layout = guide.layout
    metrics = _measure(
        dvz,
        renderer.scene,
        [entry.label for entry in guide.entries],
        guide.title,
        layout.font_size_px * scale,
        layout.title_font_size_px * scale,
        markups=[entry.markup for entry in guide.entries],
        title_markup=guide.title_markup,
    )
    box = resolve_legend_box(guide, plot_rect, metrics, scale)
    require_legend_in_panel(guide, box, panel_size, scale)
    if occupied is not None:
        bounds = legend_bounds(guide, box, scale)
        check_legend_overlap(bounds, occupied)
        occupied.append(bounds)
    native: dict[str, Any] = {}
    frame = guide.frame
    if frame.visible:
        radius = min(frame.corner_radius_px * scale, box.width / 2.0, box.height / 2.0)
        outline = _rounded_rect(box.x, box.y, box.width, box.height, radius)
        if frame.shadow_offset_px:
            shifted = outline + frame.shadow_offset_px * scale
            r, g, b, _ = frame.face_rgba
            shade = (0.3 * r, 0.3 * g, 0.3 * b, 0.5)
            native["shadow_face"] = _add_triangles(renderer, _fan(shifted), shade, _Z_FRAME - 1)
            if frame.edge_width_px:
                native["shadow_edge"] = _add_path(
                    renderer,
                    [np.vstack([shifted, shifted[:1]])],
                    shade,
                    frame.edge_width_px * scale,
                    _Z_FRAME - 1,
                    "round",
                )
        if frame.face_rgba[3] > 0.0:
            native["frame_face"] = _add_triangles(
                renderer, _fan(outline), frame.face_rgba, _Z_FRAME
            )
        edge = frame.edge_width_px * scale
        if edge > 0.0 and frame.edge_rgba[3] > 0.0:
            native["frame_edge"] = _add_path(
                renderer,
                [np.vstack([outline, outline[:1]])],
                frame.edge_rgba,
                edge,
                _Z_FRAME,
                "round",
            )
    for index, (entry, hbox) in enumerate(zip(guide.entries, box.handle_boxes, strict=True)):
        native.update(_add_handle(renderer, index, entry.handle, hbox, scale))
    native["labels"] = [
        _add_text(
            renderer,
            line,
            position,
            (0.0, 0.5),
            layout.font_size_px * scale,
            entry.text_rgba or guide.text_rgba,
            entry.markup,
        )
        for entry, anchor in zip(guide.entries, box.label_anchors, strict=True)
        for line, position in _label_lines(entry.label, anchor, layout.font_size_px * scale)
    ]
    if guide.title is not None and box.title_center is not None:
        native["title"] = _add_text(
            renderer,
            guide.title,
            box.title_center,
            (0.5, 0.5),
            layout.title_font_size_px * scale,
            guide.title_rgba or guide.text_rgba,
            guide.title_markup,
        )
    native["box"] = box
    return native


def _label_lines(
    label: str, anchor: tuple[float, float], size_px: float
) -> list[tuple[str, tuple[float, float]]]:
    """Left-align the lines and center the block on its handle."""
    lines = label.split("\n")
    middle = (len(lines) - 1) / 2
    x, y = anchor
    return [(line, (x, y + (i - middle) * _LINE_SPACING * size_px)) for i, line in enumerate(lines)]


def _add_handle(
    renderer: Any,
    index: int,
    handle: LegendHandle,
    hbox: tuple[float, float, float, float],
    scale: float,
) -> dict[str, Any]:
    x, y, w, h = hbox
    cx, cy = x + w / 2.0, y + h / 2.0
    out: dict[str, Any] = {}
    if handle.kind is LegendHandleKind.PATCH:
        rect = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
        if handle.rgba[3] > 0.0:
            out[f"patch:{index}"] = _add_triangles(renderer, _fan(rect), handle.rgba, _Z_HANDLE)
        edge = handle.edge_width_px * scale
        if edge > 0.0 and handle.edge_rgba[3] > 0.0:
            out[f"patch_edge:{index}"] = _add_path(
                renderer, [np.vstack([rect, rect[:1]])], handle.edge_rgba, edge, _Z_HANDLE, "miter"
            )
        return out
    for part, stroke in enumerate(handle.strokes):
        ends = np.array([stroke.start, stroke.end]) * (scale, -scale) + (cx, cy)
        out[f"stroke:{index}:{part}"] = _add_path(
            renderer,
            [ends],
            stroke.rgba,
            stroke.width_px * scale,
            _Z_HANDLE,
            "miter",
            cap=stroke.cap.value,
        )
    if handle.kind is LegendHandleKind.LINE and handle.width_px > 0.0:
        line = np.array([[x, cy], [x + w, cy]], dtype=np.float64)
        out[f"line:{index}"] = _add_path(
            renderer,
            [line],
            handle.rgba,
            handle.width_px * scale,
            _Z_HANDLE,
            "miter",
            cap=handle.cap.value,
            dash=None if handle.dash is None else handle.dash.scaled(scale),
        )
    if handle.marker is not None:
        out[f"marker:{index}"] = _add_marker(renderer, handle.marker, (cx, cy), scale)
    return out


def _panel_local_rects(
    dvz: Any, panel: Any
) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    """Return the panel-local plot rectangle and the panel size."""
    snapshot = dvz.dvz_panel_resolve_frame(panel)
    if _is_null_handle(snapshot):
        raise DatovizV04Unsupported("legend placement needs a resolved Datoviz panel frame")
    try:
        info = dvz.DvzPanelFrameInfo()
        if not dvz.dvz_panel_frame_info(snapshot, _ctypes_pointer_arg(info)):
            raise DatovizV04Unsupported("Datoviz panel frame info copy failed")
        panel_rect = info.panel_rect_px
        plot = info.plot_rect_px
        rect = (
            float(plot.x) - float(panel_rect.x),
            float(plot.y) - float(panel_rect.y),
            float(plot.width),
            float(plot.height),
        )
        panel_size = (float(panel_rect.width), float(panel_rect.height))
    finally:
        frame_unref = getattr(dvz, "dvz_panel_frame_unref", None)
        if frame_unref is not None:
            frame_unref(snapshot)
    if not all(math.isfinite(v) for v in rect) or rect[2] <= 0.0 or rect[3] <= 0.0:
        raise DatovizV04Unsupported("legend placement needs a non-empty plot rectangle")
    return rect, panel_size


def _measure(
    dvz: Any,
    scene: Any,
    labels: list[str],
    title: str | None,
    size_px: float,
    title_size_px: float,
    *,
    markups: list[TextMarkup] | None = None,
    title_markup: TextMarkup = TextMarkup.PLAIN,
) -> _TextMetrics:
    """Measure single-line widths exactly as Datoviz text lays them out.

    Plain labels use the SDF font atlas advances; formulas (PLAN-MATH-1 M4) use the
    GPU-free ``dvz_text_measure`` of the native formula engine.
    """
    font = _default_font(dvz, scene)
    markups = markups if markups is not None else [TextMarkup.PLAIN] * len(labels)

    def width(string: str, markup: TextMarkup, size: float) -> float:
        if is_formula(string, markup):
            return native_text_width_px(dvz, scene, string, size, dvz.dvz_text_style())
        return _string_width(dvz, font, string, size)

    widths = tuple(
        max(width(line, markup, size_px) for line in label.split("\n"))
        for label, markup in zip(labels, markups, strict=True)
    )
    title_width = width(title, title_markup, title_size_px) if title is not None else 0.0
    return _TextMetrics(widths, title_width)


def _default_font(dvz: Any, scene: Any) -> Any:
    # The scene default SDF font is created lazily under this exact identity;
    # creating it here first lets text objects reuse the same resource.
    desc = dvz.DvzFontDesc()
    desc.struct_size = ctypes.sizeof(dvz.DvzFontDesc)
    desc.flags = 0
    desc.family = b"Source Sans 3"
    desc.style = b"Regular"
    font = dvz.dvz_font(scene, _ctypes_pointer_arg(desc))
    if _is_null_handle(font):
        raise DatovizV04Unsupported("Datoviz default font is unavailable for legend measurement")
    return font


def _string_width(dvz: Any, font: Any, string: str, size_px: float) -> float:
    spec = dvz.dvz_text_atlas_spec(_text_renderer_value(dvz), float(size_px))
    encoded = string.encode("utf-8")
    if not dvz.dvz_font_atlas_ensure_string(font, _ctypes_pointer_arg(spec), encoded):
        raise DatovizV04Unsupported("Datoviz font atlas could not cover a legend label")
    atlas = dvz.dvz_font_atlas(font, _ctypes_pointer_arg(spec))
    if _is_null_handle(atlas):
        raise DatovizV04Unsupported("Datoviz font atlas is unavailable for legend measurement")
    info = dvz.dvz_text_atlas_info(atlas)
    em = float(info.em_px)
    size = min(max(float(size_px), 1.0), 512.0)
    scale = size / em if em > 0.0 else 1.0
    width = 0.0
    for char in string:
        glyph = dvz.dvz_text_atlas_glyph(atlas, ord(char))
        if _is_null_handle(glyph):
            raise DatovizV04Unsupported(f"no Datoviz glyph for legend character {char!r}")
        width += float(ctypes.cast(glyph, ctypes.POINTER(_AtlasGlyph)).contents.advance) * scale
    return width


def _rounded_rect(x: float, y: float, w: float, h: float, r: float) -> np.ndarray:
    if r <= 0.0:
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
    points = []
    corners = (
        (x + w - r, y + r, -0.5 * math.pi),
        (x + w - r, y + h - r, 0.0),
        (x + r, y + h - r, 0.5 * math.pi),
        (x + r, y + r, math.pi),
    )
    for cx, cy, start in corners:
        for step in range(_CORNER_SEGMENTS + 1):
            angle = start + 0.5 * math.pi * step / _CORNER_SEGMENTS
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return np.asarray(points, dtype=np.float64)


def _fan(polygon: np.ndarray) -> np.ndarray:
    """Triangulate a convex polygon as a fan around its first vertex."""
    tris = [(polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1)]
    return np.asarray(tris, dtype=np.float64).reshape(-1, 2)


def _positions3(points: np.ndarray) -> np.ndarray:
    out = np.zeros((len(points), 3), dtype=np.float32)
    out[:, :2] = points
    return np.ascontiguousarray(out)


def _rgba8(rgba: tuple[float, float, float, float], count: int) -> np.ndarray:
    color = np.clip(np.round(np.asarray(rgba, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.tile(color, (count, 1)))


def _set_blended(dvz: Any, visual: Any) -> None:
    """Put every legend visual in the blended pass.

    Datoviz draws blended visuals after opaque ones; the translucent frame must
    stay below opaque handles, so all legend parts share the blended pass and
    keep their z-layer order.
    """
    from ._state import DVZ_ALPHA_BLENDED
    from .native_api import _alpha_mode_value

    setter = getattr(dvz, "dvz_visual_set_alpha_mode", None)
    if setter is None:
        raise DatovizV04Unsupported("Datoviz legends require dvz_visual_set_alpha_mode")
    _require_datoviz_success(
        setter(visual, _alpha_mode_value(dvz, "DVZ_ALPHA_BLENDED", DVZ_ALPHA_BLENDED)),
        "Datoviz legend alpha mode configuration failed",
    )


def _attach(renderer: Any, visual: Any, z_layer: int) -> None:
    from .native_api import _add_visual_to_panel, _enum_value, _visual_attach_desc

    desc = _visual_attach_desc(
        renderer.dvz, coord_space="panel_pixel", z_layer=z_layer, controller_mode="fixed"
    )
    # AUTO would scissor most families to the plot and cut a legend in the margin.
    desc.clip_rect = _enum_value(renderer.dvz, "DvzVisualClipRect", "DVZ_VISUAL_CLIP_PANEL", 1)
    _add_visual_to_panel(renderer.dvz, renderer.panel, visual, desc)


def _add_triangles(
    renderer: Any, points: np.ndarray, rgba: tuple[float, float, float, float], z_layer: int
) -> Any:
    from .native_api import _set_visual_data

    dvz = renderer.dvz
    visual = dvz.dvz_primitive(renderer.scene, int(dvz.DVZ_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST), 0)
    if _is_null_handle(visual):
        raise DatovizV04Unsupported("Datoviz legend frame allocation failed")
    colors = _rgba8(rgba, len(points))
    if renderer.view3d is None:
        from ._paint_order import set_unlit_for_source_paint

        set_unlit_for_source_paint(dvz, visual)  # legend frames draw in the SOURCE pass
    _set_blended(dvz, visual)
    _set_visual_data(dvz, visual, "position", _positions3(points))
    _set_visual_data(dvz, visual, "color", colors)
    _attach(renderer, visual, z_layer)
    return visual


def _add_path(
    renderer: Any,
    paths: list[np.ndarray],
    rgba: tuple[float, float, float, float],
    width_px: float,
    z_layer: int,
    join: str,
    cap: str = "butt",
    dash: StrokeDash | None = None,
) -> Any:
    from gsp.protocol import StrokeCap, StrokeJoin

    from .native_api import (
        _set_path_dash,
        _set_path_subpaths,
        _set_visual_data,
        _stroke_cap_value,
        _stroke_join_value,
    )

    dvz = renderer.dvz
    visual = dvz.dvz_path(renderer.scene, 0)
    if _is_null_handle(visual):
        raise DatovizV04Unsupported("Datoviz legend path allocation failed")
    cap_value = _stroke_cap_value(dvz, StrokeCap(cap))
    _require_datoviz_success(
        dvz.dvz_path_set_caps(visual, cap_value, cap_value), "legend path caps"
    )
    _require_datoviz_success(
        dvz.dvz_path_set_join(visual, _stroke_join_value(dvz, StrokeJoin(join)), 4.0),
        "legend path join",
    )
    positions = np.vstack(paths)
    lengths = np.ascontiguousarray(np.array([len(p) for p in paths], dtype=np.uint32))
    _require_datoviz_success(
        _set_path_subpaths(dvz, visual, len(paths), lengths), "legend path subpaths"
    )
    _set_path_dash(dvz, visual, dash, 1.0, StrokeCap(cap))  # Already in canvas pixels.
    colors = _rgba8(rgba, len(positions))
    _set_blended(dvz, visual)
    _set_visual_data(dvz, visual, "position", _positions3(positions))
    _set_visual_data(dvz, visual, "color", colors)
    _set_visual_data(
        dvz,
        visual,
        "stroke_width_px",
        np.full(len(positions), width_px, dtype=np.float32),
    )
    _attach(renderer, visual, z_layer)
    return visual


def _add_marker(
    renderer: Any, marker: LegendMarker, center: tuple[float, float], scale: float
) -> Any:
    from .native_api import (
        _marker_shapes,
        _set_marker_style,
        _set_visual_data,
    )

    dvz = renderer.dvz
    visual = dvz.dvz_marker(renderer.scene, 0)
    if _is_null_handle(visual):
        raise DatovizV04Unsupported("Datoviz legend marker allocation failed")
    colors = _rgba8(marker.face_rgba, 1)
    _set_blended(dvz, visual)
    _set_visual_data(dvz, visual, "position", _positions3(np.array([center], dtype=np.float64)))
    _set_visual_data(dvz, visual, "color", colors)
    _set_visual_data(
        dvz, visual, "diameter_px", np.array([marker.size_px * scale], dtype=np.float32)
    )
    _set_visual_data(dvz, visual, "angle", np.zeros(1, dtype=np.float32))
    _set_visual_data(dvz, visual, "shape", _marker_shapes(dvz, (marker.shape,)))
    _set_marker_style(dvz, visual, _rgba8(marker.edge_rgba, 1)[0], marker.edge_width_px * scale)
    _attach(renderer, visual, _Z_HANDLE)
    return visual


def _add_text(
    renderer: Any,
    string: str,
    position: tuple[float, float],
    anchor: tuple[float, float],
    size_px: float,
    rgba: tuple[float, float, float, float],
    markup: TextMarkup = TextMarkup.PLAIN,
) -> Any:
    from .text import _set_text_placement, _text_placement

    dvz = renderer.dvz
    text = dvz.dvz_text(renderer.panel, 0)
    if _is_null_handle(text):
        raise DatovizV04Unsupported("Datoviz legend text allocation failed")
    style = dvz.dvz_text_style()
    style.size_px = float(size_px)
    style.renderer = _text_renderer_value(dvz)
    _assign_rgba8(style.color, _rgba8(rgba, 1)[0])
    set_style_markup(dvz, style, markup)  # PLAN-MATH-1 M4
    _require_datoviz_success(dvz.dvz_text_set_style(text, style), "legend text style")
    placement = _text_placement(dvz)
    placement.mode = int(dvz.DVZ_TEXT_PLACEMENT_SCREEN)
    placement.anchor = int(dvz.DVZ_SCENE_ANCHOR_PANEL_TOP_LEFT)
    placement.position[0] = float(position[0])
    placement.position[1] = float(position[1])
    placement.position[2] = 0.0
    placement.text_anchor[0] = float(anchor[0])
    placement.text_anchor[1] = float(anchor[1])
    placement.has_text_anchor = True
    placement.angle = 0.0
    placement.depth_test = False
    _set_text_placement(dvz, text, placement)
    dvz.dvz_text_set_string(text, string.encode("utf-8"))
    return text
