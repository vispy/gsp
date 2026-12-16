"""Matplotlib realization of semantic GSP guide objects."""

from __future__ import annotations

import math
from contextlib import contextmanager
from collections.abc import Iterator

from typing import Any, Literal

import matplotlib
import matplotlib.axes
from matplotlib.ticker import NullFormatter

from gsp_matplotlib._text_markup import text_kwargs
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisScale,
    AxisSide,
    GuideLabelPosition,
    PanelTextGuide,
    PanelTextRole,
    ResolvedCanvas,
    ResolvedTicks,
    StrokeDash,
    TickSpecKind,
    View2D,
    logical_px_to_points,
    resolve_ticks,
)


def matplotlib_dashes(
    axes: matplotlib.axes.Axes, dash: StrokeDash
) -> tuple[float, tuple[float, ...]]:
    """GSP-VIS-022 logical-pixel dash as a Matplotlib ``(offset, pattern)`` in points.

    Apply it inside ``unscaled_dashes()``: GSP lengths never follow the line width.
    """
    return _px_to_points(axes, dash.offset), tuple(
        _px_to_points(axes, length) for length in dash.pattern
    )


@contextmanager
def unscaled_dashes() -> Iterator[None]:
    """Keep Matplotlib from multiplying dash lengths by the line width while styling."""
    with matplotlib.rc_context({"lines.scale_dashes": False}):
        yield


def render_axis_guides(
    axes: matplotlib.axes.Axes, view: View2D, guides: tuple[AxisGuide, ...]
) -> None:
    """Realize semantic axis guides through Matplotlib native axis artists."""
    for guide in guides:
        if guide.style.tick_dash is not None:
            # Matplotlib tick marks are markers, which Agg never dashes.
            raise ValueError(
                "Matplotlib reference adapter cannot dash tick marks "
                "(GSP-SCENE-028 AxisGuideStyle.tick_dash)"
            )
    # ARCH-AXES-2 twin and secondary guides are drawn by ``render_extra_guides``.
    guides = tuple(guide for guide in guides if guide.domain_id is None and guide.converter is None)
    x_guides = tuple(guide for guide in guides if guide.dimension == AxisDimension.X)
    y_guides = tuple(guide for guide in guides if guide.dimension == AxisDimension.Y)
    _render_x_guide(axes, view, x_guides[0] if x_guides else None)
    _render_y_guide(axes, view, y_guides[0] if y_guides else None)
    # Attachments use semantic layers, including zero and negative orders. The
    # Matplotlib default axis zorder (1.5) would cover those DATA artists.
    # Keep grid guides below every attached visual without changing peer order.
    data_orders = [
        artist.get_zorder() for artist in axes.get_children() if artist.get_gid() is not None
    ]
    if data_orders and any(guide.grid_visible or guide.minor_grid_visible for guide in guides):
        axes.xaxis.set_zorder(min(data_orders) - 1)
        axes.yaxis.set_zorder(min(data_orders) - 1)
    # GSP-SCENE-037: a placed grid draws after every z_order <= grid_z_order. A
    # Matplotlib axis draws as a unit, so its ticks and labels move with it; GSP leaves
    # their placement outside the requirement. Equal values draw x before y.
    for placed, axis, offset in (
        (x_guides[0] if x_guides else None, axes.xaxis, 0.25),
        (y_guides[0] if y_guides else None, axes.yaxis, 0.5),
    ):
        if (
            placed is not None
            and (placed.grid_visible or placed.minor_grid_visible)
            and placed.grid_z_order is not None
        ):
            axis.set_zorder(placed.grid_z_order + offset)


def render_panel_text_guides(
    axes: matplotlib.axes.Axes, text_guides: tuple[PanelTextGuide, ...]
) -> None:
    """Realize semantic panel text guides through Matplotlib native artists."""
    for guide in text_guides:
        if guide.role == PanelTextRole.TITLE:
            kwargs: dict[str, Any] = {}
            if guide.style.title_font_size_px is not None:
                kwargs["fontsize"] = _px_to_points(axes, guide.style.title_font_size_px)
            if guide.style.title_rgba is not None:  # GSP-SCENE-036
                kwargs["color"] = guide.style.title_rgba
            if guide.style.guide_margin_px is not None:
                kwargs["pad"] = _px_to_points(axes, guide.style.guide_margin_px)
            axes.set_title(
                guide.text, loc=guide.alignment.value, **kwargs, **text_kwargs(guide.markup)
            )


def _render_x_guide(axes: matplotlib.axes.Axes, view: View2D, guide: AxisGuide | None) -> None:
    if guide is None:
        return
    if guide.side not in (AxisSide.BOTTOM, AxisSide.TOP):
        raise ValueError("GSP_GUIDE_SIDE_INVALID: x guides take the bottom or top side")
    side = guide.side.value
    axes.set_xlim(view.x_range)
    axes.xaxis.set_visible(guide.visible)
    # A primary guide owns one side. Remove the implicit opposite frame
    # line, which otherwise covers grid endpoints even with hidden spines.
    # Secondary/twin guides have their own axes and draw their own spines.
    axes.spines["bottom" if guide.side is AxisSide.TOP else "top"].set_visible(False)
    axes.spines[side].set_visible(guide.visible and guide.spine_visible)
    label_kwargs = _axis_label_kwargs(axes, guide)
    axes.set_xlabel(guide.label_text or "", **label_kwargs, **text_kwargs(guide.label_markup))
    _apply_tick_style(axes, "x", guide.style)
    # GSP-SCENE-020: hidden tick labels/marks keep the axis, spine and label.
    if guide.side is AxisSide.TOP:
        # ARCH-AXES-2 GSP-SCENE-053: the primary x axis on the top side.
        axes.xaxis.set_ticks_position("top")
        axes.xaxis.set_label_position("top")
        axes.tick_params(axis="x", bottom=False, labelbottom=False)
    axes.tick_params(
        axis="x", **{side: guide.tick_marks_visible, f"label{side}": guide.tick_labels_visible}
    )
    if guide.tick_label_rotation_rad:
        # GSP-SCENE-025: Matplotlib's own "xtick" rotation mode is the GSP contract;
        # its "default" mode centers the rotated box of a center-aligned tick label.
        axes.tick_params(
            axis="x",
            labelrotation=math.degrees(guide.tick_label_rotation_rad),
            rotation_mode="default" if guide.tick_label_rotation_centered else "xtick",
        )
    if guide.visible and guide.tick_spec.kind is TickSpecKind.CALENDAR_V1:
        from ._calendar import apply_calendar

        apply_calendar(axes.xaxis, guide)
    elif guide.visible:
        ticks = _resolve_guide_ticks(axes.xaxis, view.x_scale, guide, view.x_range)
        axes.set_xticks(ticks.values)
        axes.set_xticklabels(ticks.labels)
        # GSP-SCENE-030/034: the resolved (unlabelled) minor ticks replace the ones
        # Matplotlib's log and symlog scales add by default.
        axes.set_xticks(ticks.minor_values, minor=True)
        axes.xaxis.set_minor_formatter(NullFormatter())
    else:
        axes.set_xticks(())
        axes.set_xticklabels(())
    _render_grid(axes, "x", guide)
    _dash_spine(axes, side, guide.style.spine_dash)
    _style_spine(axes, side, guide.style)


def _render_y_guide(axes: matplotlib.axes.Axes, view: View2D, guide: AxisGuide | None) -> None:
    if guide is None:
        return
    if guide.side not in (AxisSide.LEFT, AxisSide.RIGHT):
        raise ValueError("GSP_GUIDE_SIDE_INVALID: y guides take the left or right side")
    side = guide.side.value
    axes.set_ylim(view.y_range)
    axes.yaxis.set_visible(guide.visible)
    axes.spines["left" if guide.side is AxisSide.RIGHT else "right"].set_visible(False)
    axes.spines[side].set_visible(guide.visible and guide.spine_visible)
    label_kwargs = _axis_label_kwargs(axes, guide)
    axes.set_ylabel(guide.label_text or "", **label_kwargs, **text_kwargs(guide.label_markup))
    _apply_tick_style(axes, "y", guide.style)
    if guide.side is AxisSide.RIGHT:
        # ARCH-AXES-2 GSP-SCENE-053: the primary y axis on the right side.
        axes.yaxis.set_ticks_position("right")
        axes.yaxis.set_label_position("right")
        axes.tick_params(axis="y", left=False, labelleft=False)
    axes.tick_params(
        axis="y", **{side: guide.tick_marks_visible, f"label{side}": guide.tick_labels_visible}
    )
    if guide.visible and guide.tick_spec.kind is TickSpecKind.CALENDAR_V1:
        from ._calendar import apply_calendar

        apply_calendar(axes.yaxis, guide)
    elif guide.visible:
        ticks = _resolve_guide_ticks(axes.yaxis, view.y_scale, guide, view.y_range)
        axes.set_yticks(ticks.values)
        axes.set_yticklabels(ticks.labels)
        # GSP-SCENE-030/034: the resolved (unlabelled) minor ticks replace the ones
        # Matplotlib's log and symlog scales add by default.
        axes.set_yticks(ticks.minor_values, minor=True)
        axes.yaxis.set_minor_formatter(NullFormatter())
    else:
        axes.set_yticks(())
        axes.set_yticklabels(())
    _render_grid(axes, "y", guide)
    _dash_spine(axes, side, guide.style.spine_dash)
    _style_spine(axes, side, guide.style)


def _resolve_guide_ticks(
    axis: Any, scale: AxisScale, guide: AxisGuide, data_range: tuple[float, float]
) -> ResolvedTicks:
    if guide.tick_spec.kind is not TickSpecKind.AUTO_LOG_V1:
        return resolve_ticks(guide.tick_spec, data_range, scale=scale)
    # GSP-SCENE-030: the tick count follows the axis length over the label size.
    return resolve_ticks(guide.tick_spec, data_range, scale=scale, tick_space=axis.get_tick_space())


def label_loc(position: GuideLabelPosition, *, horizontal: bool) -> str:
    """Map physical endpoints to Matplotlib's stock along-axis label locations."""
    if position is GuideLabelPosition.CENTER:
        return "center"
    if position is GuideLabelPosition.START:
        return "left" if horizontal else "bottom"
    return "right" if horizontal else "top"


def _axis_label_kwargs(axes: matplotlib.axes.Axes, guide: AxisGuide) -> dict[str, Any]:
    style = guide.style
    kwargs: dict[str, Any] = {
        "loc": label_loc(guide.label_position, horizontal=guide.dimension is AxisDimension.X)
    }
    if style.axis_label_font_size_px is not None:
        kwargs["fontsize"] = _px_to_points(axes, style.axis_label_font_size_px)
    if style.axis_label_padding_px is not None:
        kwargs["labelpad"] = _px_to_points(axes, style.axis_label_padding_px)
    if style.axis_label_rgba is not None:  # GSP-SCENE-036
        kwargs["color"] = style.axis_label_rgba
    return kwargs


def _apply_tick_style(
    axes: matplotlib.axes.Axes, axis: Literal["x", "y"], style: AxisGuideStyle
) -> None:
    kwargs: dict[str, Any] = {}
    if style.tick_length_px is not None:
        kwargs["length"] = _px_to_points(axes, style.tick_length_px)
    if style.tick_width_px is not None:
        kwargs["width"] = _px_to_points(axes, style.tick_width_px)
    if style.tick_label_padding_px is not None:
        kwargs["pad"] = _px_to_points(axes, style.tick_label_padding_px)
    if style.tick_label_font_size_px is not None:
        kwargs["labelsize"] = _px_to_points(axes, style.tick_label_font_size_px)
    if style.tick_rgba is not None:
        kwargs["color"] = style.tick_rgba
    if style.tick_label_rgba is not None:  # GSP-SCENE-036
        kwargs["labelcolor"] = style.tick_label_rgba
    if kwargs:
        axes.tick_params(axis=axis, **kwargs)
    # GSP-SCENE-035: minor tick sizes and colour.
    minor: dict[str, Any] = {}
    if style.minor_tick_length_px is not None:
        minor["length"] = _px_to_points(axes, style.minor_tick_length_px)
    if style.minor_tick_width_px is not None:
        minor["width"] = _px_to_points(axes, style.minor_tick_width_px)
    if style.minor_tick_rgba is not None:
        minor["color"] = style.minor_tick_rgba
    if minor:
        axes.tick_params(axis=axis, which="minor", **minor)
    # GSP-SCENE-032: one direction for major and minor ticks.
    axes.tick_params(axis=axis, which="both", direction=style.tick_direction.value)


def _grid_kwargs(axes: matplotlib.axes.Axes, style: AxisGuideStyle) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if style.grid_rgba is not None:  # GSP-SCENE-035
        kwargs["color"] = style.grid_rgba
    if style.grid_width_px is not None:
        kwargs["linewidth"] = _px_to_points(axes, style.grid_width_px)
    if style.grid_dash is not None:
        kwargs["linestyle"] = matplotlib_dashes(axes, style.grid_dash)
        kwargs["dash_capstyle"] = "butt"  # GSP-SCENE-028 guide dashes have butt ends.
    return kwargs


def _render_grid(axes: matplotlib.axes.Axes, axis: Literal["x", "y"], guide: AxisGuide) -> None:
    kwargs = _grid_kwargs(axes, guide.style) if guide.grid_visible else {}
    with unscaled_dashes():
        if "linestyle" in kwargs:
            # Ticks made later copy the first tick's resolved (unscaled) dash pattern.
            getattr(axes, f"{axis}axis").get_major_ticks()
        axes.grid(guide.grid_visible, axis=axis, **kwargs)
    # GSP-SCENE-036: grid lines at the minor ticks.
    minor = _minor_grid_kwargs(axes, guide.style) if guide.minor_grid_visible else {}
    with unscaled_dashes():
        if "linestyle" in minor:
            getattr(axes, f"{axis}axis").get_minor_ticks()
        axes.grid(guide.minor_grid_visible, which="minor", axis=axis, **minor)


def _minor_grid_kwargs(axes: matplotlib.axes.Axes, style: AxisGuideStyle) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if style.minor_grid_rgba is not None:
        kwargs["color"] = style.minor_grid_rgba
    if style.minor_grid_width_px is not None:
        kwargs["linewidth"] = _px_to_points(axes, style.minor_grid_width_px)
    if style.minor_grid_dash is not None:
        kwargs["linestyle"] = matplotlib_dashes(axes, style.minor_grid_dash)
        kwargs["dash_capstyle"] = "butt"
    return kwargs


def _style_spine(axes: matplotlib.axes.Axes, side: str, style: AxisGuideStyle) -> None:
    """GSP-SCENE-035 spine colour and width."""
    if style.spine_rgba is not None:
        axes.spines[side].set_edgecolor(style.spine_rgba)
    if style.spine_width_px is not None:
        axes.spines[side].set_linewidth(_px_to_points(axes, style.spine_width_px))


def _dash_spine(axes: matplotlib.axes.Axes, side: str, dash: StrokeDash | None) -> None:
    if dash is None:
        return
    spine = axes.spines[side]
    with unscaled_dashes():
        spine.set_linestyle(matplotlib_dashes(axes, dash))
    spine.set_capstyle("butt")  # Matplotlib spines project; guide dashes are butt.


def _px_to_points(axes: matplotlib.axes.Axes, logical_px: float) -> float:
    resolved = getattr(axes.figure, "_gsp_resolved_canvas", None)
    if isinstance(resolved, ResolvedCanvas):
        return resolved.canvas_px_to_points(logical_px)
    return logical_px_to_points(logical_px, float(axes.figure.dpi))
