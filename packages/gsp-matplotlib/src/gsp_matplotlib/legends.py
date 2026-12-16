"""Matplotlib realization of ``guide.legend.v1`` legend guides.

The guide becomes one ``Axes.legend`` built from proxy handles, so Matplotlib
lays out text and handles itself. Canvas-pixel sizes convert to points with
the same factor the adapter uses for stroke widths.
"""

from __future__ import annotations

from typing import Any, Literal

from gsp_matplotlib.guides import unscaled_dashes
from gsp_matplotlib._text_markup import apply_markup
from gsp.protocol import (
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    LegendLocation,
    LegendMarker,
    MarkerShape,
    StrokeCap,
)

_LOCATIONS = {
    LegendLocation.UPPER_RIGHT: "upper right",
    LegendLocation.UPPER_LEFT: "upper left",
    LegendLocation.LOWER_LEFT: "lower left",
    LegendLocation.LOWER_RIGHT: "lower right",
    LegendLocation.RIGHT: "right",
    LegendLocation.CENTER_LEFT: "center left",
    LegendLocation.CENTER_RIGHT: "center right",
    LegendLocation.LOWER_CENTER: "lower center",
    LegendLocation.UPPER_CENTER: "upper center",
    LegendLocation.CENTER: "center",
}
_CAPSTYLES: dict[StrokeCap, Literal["butt", "projecting", "round"]] = {
    StrokeCap.SQUARE: "projecting",
    StrokeCap.BUTT: "butt",
    StrokeCap.ROUND: "round",
}
_FIT_TOLERANCE_PX = 0.5
_MARKERS = {MarkerShape.DISC: "o", MarkerShape.SQUARE: "s", MarkerShape.TRIANGLE: "^"}


_Bounds = tuple[float, float, float, float]


def add_legend_guides(
    axes: Any,
    guides: tuple[LegendGuide, ...],
    pixel_to_point: float,
    *,
    panel_bounds: _Bounds = (0, 0, 1, 1),
) -> None:
    """Add every legend guide of one panel to its axes."""
    for i, guide in enumerate(guides):
        legend = add_legend_guide(axes, guide, pixel_to_point, panel_bounds=panel_bounds)
        # Axes.legend replaces the managed legend. Keep earlier guides as artists.
        if i + 1 < len(guides):
            axes.add_artist(legend)


def add_legend_guide(
    axes: Any, guide: LegendGuide, pixel_to_point: float, *, panel_bounds: _Bounds = (0, 0, 1, 1)
) -> Any:
    """Realize one legend guide as a native Matplotlib legend."""
    layout = guide.layout
    font_pt = layout.font_size_px * pixel_to_point

    def em(value_px: float) -> float:
        return value_px / layout.font_size_px

    handles = [_proxy(entry.handle, pixel_to_point) for entry in guide.entries]
    handlers = {
        proxy: _StrokeHandler(entry.handle, pixel_to_point)
        for proxy, entry in zip(handles, guide.entries, strict=True)
        if entry.handle.strokes
    }
    frame = guide.frame
    # GSP anchors run from the top of the plot, Matplotlib's from the bottom.
    anchor = None if guide.anchor is None else (guide.anchor[0], 1.0 - guide.anchor[1])
    legend = axes.legend(
        handles,
        [entry.label for entry in guide.entries],
        handler_map=handlers,
        loc=_LOCATIONS[guide.location],
        bbox_to_anchor=anchor,
        title=guide.title,
        fontsize=font_pt,
        title_fontsize=layout.title_font_size_px * pixel_to_point,
        labelcolor=[entry.text_rgba or guide.text_rgba for entry in guide.entries],
        frameon=frame.visible,
        shadow=(
            {
                "ox": frame.shadow_offset_px * pixel_to_point,
                "oy": -frame.shadow_offset_px * pixel_to_point,
            }
            if frame.shadow_offset_px
            else False
        ),
        fancybox=frame.corner_radius_px > 0.0,
        borderpad=em(layout.border_pad_px),
        labelspacing=em(layout.label_spacing_px),
        handlelength=em(layout.handle_length_px),
        handleheight=em(layout.handle_height_px),
        handletextpad=em(layout.handle_text_pad_px),
        borderaxespad=em(layout.border_axes_pad_px),
        numpoints=1,
        scatterpoints=1,
        ncols=layout.columns,
        columnspacing=em(layout.column_spacing_px),
    )
    # PLAN-MATH-1 M4: each entry and the title read their own markup; PLAIN stays literal.
    for entry, text in zip(guide.entries, legend.get_texts(), strict=True):
        apply_markup(text, entry.markup)
    apply_markup(legend.get_title(), guide.title_markup)
    patch = legend.get_frame()
    # Explicit RGBA wins over the rc frame alpha, which would override both alphas.
    patch.set_alpha(None)
    patch.set_facecolor(frame.face_rgba)
    patch.set_edgecolor(frame.edge_rgba)
    patch.set_linewidth(frame.edge_width_px * pixel_to_point)
    if frame.corner_radius_px > 0.0:
        # The legend sets the patch mutation scale to its font size.
        patch.set_boxstyle("round", pad=0.0, rounding_size=em(frame.corner_radius_px))
    if guide.title is not None:
        legend.get_title().set_color(guide.title_rgba or guide.text_rgba)
    legend.set_zorder(5.0)
    if guide.anchor is not None:
        _require_legend_in_figure(legend, guide, pixel_to_point, panel_bounds)
    return legend


def _require_legend_in_figure(
    legend: Any, guide: LegendGuide, pixel_to_point: float, panel_bounds: _Bounds
) -> None:
    """Refuse an anchored legend that the canvas edge would cut."""
    figure = legend.axes.figure
    renderer = figure.canvas.get_renderer()
    box = legend.get_window_extent(renderer)
    frame = guide.frame
    to_px = renderer.points_to_pixels(pixel_to_point)
    edge = 0.5 * frame.edge_width_px * to_px if frame.visible else 0.0
    shadow = frame.shadow_offset_px * to_px
    left, bottom, right, top = panel_bounds
    overflow = max(
        left * figure.bbox.width + edge - box.x0,
        bottom * figure.bbox.height + edge + shadow - box.y0,
        box.x1 + edge + shadow - right * figure.bbox.width,
        box.y1 + edge - top * figure.bbox.height,
    )
    if overflow > _FIT_TOLERANCE_PX:
        raise ValueError(
            f"legend {guide.id!r} anchored at {guide.anchor} extends {overflow:.1f} px outside "
            "the figure; reserve a larger plot margin on that side"
        )


class _StrokeHandler:
    """Draw the extra sample strokes in the legend's local point coordinates."""

    def __init__(self, handle: LegendHandle, scale: float) -> None:
        self.handle = handle
        self.scale = scale

    def legend_artist(self, legend: Any, orig_handle: Any, fontsize: float, handlebox: Any) -> Any:
        from matplotlib.legend_handler import HandlerLine2D
        from matplotlib.lines import Line2D

        cx = handlebox.width / 2 - handlebox.xdescent
        cy = (handlebox.height - handlebox.ydescent) / 2
        for stroke in self.handle.strokes:
            handlebox.add_artist(
                Line2D(
                    [cx + p[0] * self.scale for p in (stroke.start, stroke.end)],
                    [cy + p[1] * self.scale for p in (stroke.start, stroke.end)],
                    linewidth=stroke.width_px * self.scale,
                    color=stroke.rgba,
                    solid_capstyle=_CAPSTYLES[stroke.cap],
                    marker="none",
                    linestyle="-",
                )
            )
        return HandlerLine2D().legend_artist(legend, orig_handle, fontsize, handlebox)


def _proxy(handle: LegendHandle, pixel_to_point: float) -> Any:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    if handle.kind is LegendHandleKind.PATCH:
        return Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            facecolor=handle.rgba,
            edgecolor=handle.edge_rgba,
            linewidth=handle.edge_width_px * pixel_to_point,
        )
    marker_kwargs = _marker_kwargs(handle.marker, pixel_to_point)
    if handle.kind is LegendHandleKind.MARKER:
        return Line2D([], [], linestyle="none", **marker_kwargs)
    linestyle: Any = "-" if handle.width_px > 0.0 else "none"
    if handle.dash is not None:
        # GSP-VIS-022: canvas-pixel dash; the legend copies the resolved pattern.
        linestyle = (
            handle.dash.offset * pixel_to_point,
            tuple(length * pixel_to_point for length in handle.dash.pattern),
        )
    with unscaled_dashes():
        return Line2D(
            [],
            [],
            color=handle.rgba,
            linewidth=handle.width_px * pixel_to_point,
            linestyle=linestyle,
            solid_capstyle=_CAPSTYLES[handle.cap],
            dash_capstyle=_CAPSTYLES[handle.cap],
            **marker_kwargs,
        )


def _marker_kwargs(marker: LegendMarker | None, pixel_to_point: float) -> dict[str, Any]:
    if marker is None:
        return {"marker": "none"}
    if marker.shape not in _MARKERS:
        raise ValueError(f"legend marker shape {marker.shape.value!r} is unsupported")
    # GSP-VIS-008: size is the outer painted extent; Matplotlib centres the stroke.
    inner = max(marker.size_px - marker.edge_width_px, 0.0)
    return {
        "marker": _MARKERS[marker.shape],
        "markersize": inner * pixel_to_point,
        "markerfacecolor": marker.face_rgba,
        "markeredgecolor": marker.edge_rgba,
        "markeredgewidth": marker.edge_width_px * pixel_to_point,
    }
