"""ARCH-3D-1 stage 3D-5: the Matplotlib reference rendering of Axes3DGuide.

The reference adapter projects View3D geometry on the CPU (as for every 3D visual it draws),
so it draws the guide with the GSP rule ``axes3d_far_panes_v1``. Panes and grids sit below
the data, and axis lines, ticks and labels sit above it.

Text extents are estimates (0.6 em per character), as the ADR allows, and the label anchor is
rounded to Matplotlib's three horizontal and vertical alignments. Defaults follow the Datoviz
native style, so both backends start from the same look. Pixel parity with Matplotlib's
``mplot3d`` is not claimed.
"""

from __future__ import annotations

from typing import Any

import matplotlib.axes
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.text import Text
from gsp.protocol import (
    is_formula,
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    Axes3DDiagnosticCode,
    Axes3DGuide,
    DataBox3DDiagnosticCode,
    SphereVisual,
    View3D,
    project_view3d_data_point,
    resolve_axes3d_axis_ticks,
    resolve_view3d_axes3d_selection,
)
from gsp.protocol.axes3d_rule import axis_label_distance, cull_tick_labels, tick_label_anchor

from ._text_markup import mathtext_width_px, text_kwargs
from .guides import _px_to_points

MATPLOTLIB_AXES3D_CAPABILITIES = (DATA_BOX3D_CAPABILITY, AXES3D_GUIDE_CAPABILITY)

# Defaults shared with the Datoviz native style (dvz_axes3d_style), in logical px and RGBA.
PANE_RGBA = ((229, 231, 236), (222, 225, 231), (236, 237, 240))
GRID_RGBA = (190 / 255, 190 / 255, 198 / 255, 1.0)
AXIS_RGBA = (40 / 255, 40 / 255, 48 / 255, 1.0)
DEFAULTS = {
    "tick_length_px": 6.0,
    "tick_width_px": 1.2,
    "tick_label_font_size_px": 13.0,
    "tick_label_padding_px": 4.0,
    "axis_label_font_size_px": 16.0,
    "axis_label_padding_px": 8.0,
    "grid_width_px": 1.0,
}
AXIS_LINE_WIDTH_PX = 1.4
PANE_ZORDER, GRID_ZORDER, OVERLAY_ZORDER = -1.0e6, -1.0e6 + 1, 1.0e6
CHAR_WIDTH_EM = 0.6
CULL_MARGIN_PX = 2.0
PANE_PREBLEND_ADAPTATION = f"{Axes3DDiagnosticCode.AXES3D_ADAPTED.value}: pane_color_preblended"


def refuse_unrealized_axes3d(scene: Any) -> None:
    """Spheres keep DATA radii a non-uniform box cannot map; refuse them by name."""
    boxed = {view.id for view in scene.views3d if view.data_box is not None}
    if not boxed:
        return
    by_id = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if attachment.view_id in boxed and isinstance(
            by_id.get(attachment.visual_id), SphereVisual
        ):
            raise NotImplementedError(
                f"{DataBox3DDiagnosticCode.DATA_BOX_VISUAL_UNSUPPORTED.value}: SphereVisual "
                f"{attachment.visual_id!r} radii are DATA lengths a non-uniform box cannot map"
            )


def render_axes3d_guide(
    axes: matplotlib.axes.Axes,
    view: View3D,
    guide: Axes3DGuide,
    *,
    background_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> list[str]:
    """Draw one guide into ``axes`` (axes-fraction coordinates); return adaptations."""
    remove_axes3d_guide(axes, guide.id)
    width, height = _plot_size_px(axes)
    selection = resolve_view3d_axes3d_selection(view, guide.limits, (width, height))
    if selection is None:  # axes3d_box_behind_camera: no axes for this camera
        return []
    style = {name: _style(guide, name) for name in DEFAULTS}
    aspect = width / height
    limits = guide.limits

    def px(point: tuple[float, float, float]) -> tuple[float, float]:
        ndc = project_view3d_data_point(view, point, aspect_ratio=aspect)
        return ((ndc[0] + 1.0) * 0.5 * width, (1.0 - ndc[1]) * 0.5 * height)

    def frac(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] / width, 1.0 - p[1] / height)

    def point(values: dict[int, float]) -> tuple[float, float, float]:
        return (values[0], values[1], values[2])

    adaptations: list[str] = []
    artists: list[Any] = []
    far = {index: selection[name].far_side for index, name in enumerate("xyz")}
    ticks = {
        index: resolve_axes3d_axis_ticks(
            guide.axes[index], limits[index], selection[name].tick_target
        )
        for index, name in enumerate("xyz")
    }
    inside = {
        index: [
            (value, label)
            for value, label in zip(ticks[index].values, ticks[index].labels)
            if limits[index][0] <= value <= limits[index][1]
        ]
        for index in range(3)
    }

    # Panes: the far face of each axis, opaque, below data.
    for index, axis in enumerate(guide.axes):
        if not axis.pane_visible:
            continue
        b, c = [j for j in range(3) if j != index]
        fixed = limits[index][far[index]]
        corners = []
        for sb, sc in ((0, 0), (1, 0), (1, 1), (0, 1)):
            corners.append(frac(px(point({index: fixed, b: limits[b][sb], c: limits[c][sc]}))))
        rgba = _pane_rgba(axis.pane_color, index, background_rgba)
        if axis.pane_color is not None and axis.pane_color[3] < 1.0:
            adaptations.append(PANE_PREBLEND_ADAPTATION)
        artists.append(
            Polygon(corners, closed=True, facecolor=rgba, edgecolor="none", zorder=PANE_ZORDER)
        )

    # Grids: lines at each tick of axis a on the far panes of the other two axes.
    grid_rgba = guide.style.grid_color or GRID_RGBA
    for index, axis in enumerate(guide.axes):
        if not axis.grid_visible:
            continue
        for pane in [j for j in range(3) if j != index]:
            along = 3 - index - pane
            for value, _label in inside[index]:
                start = {index: value, pane: limits[pane][far[pane]], along: limits[along][0]}
                end = dict(start)
                end[along] = limits[along][1]
                (x0, y0), (x1, y1) = frac(px(point(start))), frac(px(point(end)))
                artists.append(
                    Line2D(
                        [x0, x1],
                        [y0, y1],
                        color=grid_rgba,
                        linewidth=_px_to_points(axes, style["grid_width_px"]),
                        zorder=GRID_ZORDER,
                    )
                )

    # Axis lines, ticks, tick labels and axis labels: on the tick edge, above data.
    axis_rgba = guide.style.axis_line_color or AXIS_RGBA
    boxes: list[tuple[float, float, float, float]] = []
    labels: list[Text] = []
    for index, name in enumerate("xyz"):
        axis = guide.axes[index]
        if not axis.axis_visible:
            continue
        item = selection[name]
        b, c = [j for j in range(3) if j != index]
        sb, sc = item.tick_edge
        base = {b: limits[b][sb], c: limits[c][sc]}
        p0 = px(point({**base, index: limits[index][0]}))
        p1 = px(point({**base, index: limits[index][1]}))
        artists.append(_line(axes, [frac(p0), frac(p1)], axis_rgba, AXIS_LINE_WIDTH_PX))
        ox, oy = item.outward_px
        tick_len = style["tick_length_px"]
        widest = 0.0
        for value, label in inside[index]:
            p = px(point({**base, index: value}))
            q = (p[0] + ox * tick_len, p[1] + oy * tick_len)
            artists.append(_line(axes, [frac(p), frac(q)], axis_rgba, style["tick_width_px"]))
            if item.labels_hidden:
                continue
            size = style["tick_label_font_size_px"]
            gap = tick_len + style["tick_label_padding_px"]
            anchor = tick_label_anchor(item.outward_px)
            text_w, text_h = CHAR_WIDTH_EM * size * len(label), size
            x = p[0] + ox * gap
            y = p[1] + oy * gap
            left = x - anchor[0] * text_w
            top = y - anchor[1] * text_h
            boxes.append(
                (
                    left - CULL_MARGIN_PX,
                    top - CULL_MARGIN_PX,
                    left + text_w + CULL_MARGIN_PX,
                    top + text_h + CULL_MARGIN_PX,
                )
            )
            widest = max(widest, text_w)
            fx, fy = frac((x, y))
            labels.append(
                Text(
                    fx,
                    fy,
                    label,
                    color=axis_rgba,
                    fontsize=_px_to_points(axes, size),
                    ha=_align(anchor[0], ("left", "center", "right")),
                    va=_align(anchor[1], ("top", "center", "bottom")),
                    zorder=OVERLAY_ZORDER,
                )
            )
        if axis.label_text:
            size = style["axis_label_font_size_px"]
            label_w = (
                # PLAN-MATH-1 M4: a formula's measured width feeds the label distance.
                mathtext_width_px(axis.label_text, size)
                if is_formula(axis.label_text, axis.label_markup)
                else CHAR_WIDTH_EM * size * len(axis.label_text)
            )
            distance = axis_label_distance(
                item.outward_px,
                item.label_rotation_deg,
                label_w,
                size,
                widest,
                0.0 if item.labels_hidden else style["tick_label_font_size_px"],
                tick_len,
                style["tick_label_padding_px"],
                style["axis_label_padding_px"],
            )
            mid = ((p0[0] + p1[0]) / 2 + ox * distance, (p0[1] + p1[1]) / 2 + oy * distance)
            fx, fy = frac(mid)
            artists.append(
                Text(
                    fx,
                    fy,
                    axis.label_text,
                    color=axis_rgba,
                    fontsize=_px_to_points(axes, size),
                    rotation=item.label_rotation_deg,
                    rotation_mode="anchor",
                    ha="center",
                    va="center",
                    zorder=OVERLAY_ZORDER,
                    **text_kwargs(axis.label_markup),
                )
            )
    kept = set(cull_tick_labels(boxes))
    artists.extend(label for index, label in enumerate(labels) if index in kept)
    for artist in artists:
        artist.set_transform(axes.transAxes)
        artist.set_clip_on(False)
        artist.set_gid(guide.id)
        setattr(artist, "_gsp_axes3d_guide", guide.id)
        axes.add_artist(artist)
    return sorted(set(adaptations))


def remove_axes3d_guide(axes: matplotlib.axes.Axes, guide_id: str) -> None:
    """Remove the artists of one guide (before a camera update redraws it)."""
    for artist in tuple(axes.get_children()):
        if getattr(artist, "_gsp_axes3d_guide", None) == guide_id:
            artist.remove()


def _plot_size_px(axes: matplotlib.axes.Axes) -> tuple[float, float]:
    from .protocol_renderer import _figure_canvas_size_px

    box = axes.get_position()
    canvas_w, canvas_h = _figure_canvas_size_px(axes.figure)
    return (max(float(box.width) * canvas_w, 1.0), max(float(box.height) * canvas_h, 1.0))


def _style(guide: Axes3DGuide, name: str) -> float:
    value = getattr(guide.style, name)
    return DEFAULTS[name] if value is None else float(value)


def _pane_rgba(
    color: tuple[float, float, float, float] | None,
    index: int,
    background: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    if color is None:
        r, g, b = (value / 255.0 for value in PANE_RGBA[index])
        return (r, g, b, 1.0)
    alpha = color[3]
    r, g, b = (alpha * color[k] + (1.0 - alpha) * background[k] for k in range(3))
    return (r, g, b, 1.0)


def _line(
    axes: matplotlib.axes.Axes,
    points: list[tuple[float, float]],
    rgba: tuple[float, float, float, float],
    width_px: float,
) -> Line2D:
    return Line2D(
        [points[0][0], points[1][0]],
        [points[0][1], points[1][1]],
        color=rgba,
        linewidth=_px_to_points(axes, width_px),
        solid_capstyle="butt",
        zorder=OVERLAY_ZORDER,
    )


def _align(value: float, names: tuple[str, str, str]) -> str:
    return names[min(range(3), key=lambda k: abs(value - 0.5 * k))]
