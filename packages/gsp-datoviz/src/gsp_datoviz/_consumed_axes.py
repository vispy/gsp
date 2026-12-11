"""Bounded consumed X/Y axes using public native reserve and frame contracts."""

from __future__ import annotations

import math
from typing import Any

from gsp.protocol import AxisDimension, GuideQueryPolicy, PixelOrigin, TickSpecKind

from ._state import DatovizV04Unsupported
from ._axis_scales import shows_minor_ticks
from .guides import (
    _assign_axis_dashes,
    apply_guide_tick_colors,
    apply_minor_grid,
    apply_tick_direction,
)
from .native_api import _ctypes_pointer_arg, _require_datoviz_success


def validate_consumed_axes(guides: tuple[Any, ...]) -> None:
    if not guides:
        return
    if len(guides) != 2 or {g.dimension for g in guides} != {AxisDimension.X, AxisDimension.Y}:
        raise ValueError("consumed axes require exactly one X and one Y guide")
    if any(
        not g.visible or g.label_text or g.query_policy is not GuideQueryPolicy.NON_QUERYABLE
        for g in guides
    ):
        raise ValueError(
            "consumed axes support visible non-queryable X/Y guides with empty axis labels"
        )
    if any(g.tick_label_rotation_rad for g in guides):
        raise DatovizV04Unsupported("consumed Datoviz layouts refuse rotated tick labels")
    if any(not g.tick_marks_visible or not g.tick_labels_visible for g in guides):
        raise ValueError("consumed axes do not support hidden tick marks or tick labels")
    if len({g.grid_visible for g in guides}) != 1:
        raise ValueError("consumed axes require matching X/Y grid visibility")
    for guide in guides:
        if guide.tick_spec.kind is TickSpecKind.NONE:
            raise ValueError("consumed axes do not support tick kind none")
        style = guide.style
        if style.guide_margin_px is not None:
            raise ValueError("consumed axes do not support explicit guide_margin_px")
        for name in ("tick_label_font_size_px", "tick_label_padding_px", "tick_length_px"):
            value = getattr(style, name)
            if value is not None and value <= 0:
                raise ValueError(f"consumed native axes require positive {name}")


def consumed_bands(snapshot: Any) -> tuple[float, float, float, float]:
    """Return left/right/top/bottom in native top-left logical pixels."""
    panel = snapshot.only_panel()
    outer, plot = panel.panel_rect_px, panel.plot_rect_px
    left = plot.x - outer.x
    right = outer.x + outer.width - plot.x - plot.width
    low = plot.y - outer.y
    high = outer.y + outer.height - plot.y - plot.height
    top, bottom = (
        (low, high) if snapshot.render_target.pixel_origin is PixelOrigin.TOP_LEFT else (high, low)
    )
    if min(left, right, top, bottom) < 0:
        raise ValueError("consumed plot must be contained by its outer panel")
    return left, right, top, bottom


def require_consumed_axes_api(dvz: Any) -> None:
    names = (
        "DvzPanelReserve",
        "DvzPanelFrameInfo",
        "DvzGuideLayout",
        "dvz_panel_set_reserve",
        "dvz_panel_set_padding",
        "dvz_axis_style",
        "dvz_axis_set_style",
        "dvz_axis_set_plot_margins",
        "dvz_panel_resolve_frame",
        "dvz_panel_frame_info",
        "dvz_panel_frame_guide_count",
        "dvz_panel_frame_guide_layout",
        "dvz_panel_frame_unref",
    )
    missing = tuple(name for name in names if not callable(getattr(dvz, name, None)))
    if missing:
        raise DatovizV04Unsupported(
            "consumed axes require public native APIs: " + ", ".join(missing)
        )


def configure_consumed_axes(renderer: Any, guides: tuple[Any, ...]) -> None:
    validate_consumed_axes(guides)
    snapshot, dvz = renderer.consumed_layout_snapshot, renderer.dvz
    left, right, top, bottom = consumed_bands(snapshot)
    if min(left, bottom) <= 0:
        raise ValueError("consumed axes require positive left and bottom reserve bands")
    reserve = dvz.DvzPanelReserve
    _require_datoviz_success(
        dvz.dvz_panel_set_reserve(renderer.panel, reserve(0, 0, 0, 0)),
        "consumed base reserve reset failed",
    )
    _require_datoviz_success(
        dvz.dvz_panel_set_padding(renderer.panel, reserve(0, right, top, 0)),
        "consumed panel padding failed",
    )
    for guide in guides:
        is_x = guide.dimension is AxisDimension.X
        axis = renderer.view2d_axis_state.x_axis if is_x else renderer.view2d_axis_state.y_axis
        style = dvz.dvz_axis_style()
        style.reserve_px = bottom if is_x else left
        style.show_grid = guide.grid_visible
        style.show_spine = guide.spine_visible
        if hasattr(style, "show_minor_ticks"):
            # Minor ticks are drawn only when the GSP tick spec requests them.
            style.show_minor_ticks = shows_minor_ticks(guide.tick_spec)
        for name in (
            "plot_margin_left",
            "plot_margin_right",
            "plot_margin_bottom",
            "plot_margin_top",
        ):
            setattr(style, name, 0.0)
        for name in ("spine_color", "major_tick_color", "minor_tick_color"):
            getattr(style, name)[:] = (32, 32, 32, 255)
        style.grid_color[:] = (150, 150, 150, 190)
        for semantic, native in (
            ("tick_label_font_size_px", "tick_size_px"),
            ("tick_label_padding_px", "tick_gap_px"),
            ("tick_length_px", "major_tick_length"),
            ("tick_width_px", "major_tick_width"),
            ("grid_width_px", "grid_width"),
            ("minor_tick_length_px", "minor_tick_length"),
            ("minor_tick_width_px", "minor_tick_width"),
            ("spine_width_px", "spine_width"),
        ):
            value = getattr(guide.style, semantic)
            if value is not None:
                setattr(style, native, value)
        apply_guide_tick_colors(style, guide.style)
        _assign_axis_dashes(dvz, style, guide.style)
        apply_tick_direction(dvz, style, guide.style)
        apply_minor_grid(dvz, style, guide.style, guide.minor_grid_visible, 1.0)
        _require_datoviz_success(dvz.dvz_axis_set_style(axis, style), "consumed axis style failed")
        _require_datoviz_success(
            dvz.dvz_axis_set_plot_margins(axis, 0, 0, 0, 0), "consumed axis margins failed"
        )


def assert_consumed_axes_geometry(renderer: Any) -> None:
    """Inspect native frame geometry after a view has resolved its logical size."""
    if renderer.consumed_layout_snapshot is None or renderer.view2d_axis_state is None:
        return
    dvz, expected = renderer.dvz, renderer.consumed_layout_snapshot
    snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
    if not snapshot:
        raise DatovizV04Unsupported("consumed native frame readback failed")
    try:
        info = dvz.DvzPanelFrameInfo()
        if not dvz.dvz_panel_frame_info(snapshot, _ctypes_pointer_arg(info)):
            raise DatovizV04Unsupported("consumed native frame info unavailable")
        target = expected.render_target

        def native_rect(rect: Any) -> tuple[float, float, float, float]:
            y = (
                rect.y
                if target.pixel_origin is PixelOrigin.TOP_LEFT
                else target.logical_height_px - rect.y - rect.height
            )
            return rect.x, y, rect.width, rect.height

        for field in ("panel_rect_px", "plot_rect_px", "grid_clip_rect_px"):
            required = (
                expected.only_panel().panel_rect_px
                if field == "panel_rect_px"
                else expected.only_panel().plot_rect_px
            )
            actual = getattr(info, field)
            if not all(
                math.isclose(a, b, abs_tol=0.002, rel_tol=0)
                for a, b in zip(
                    (actual.x, actual.y, actual.width, actual.height),
                    native_rect(required),
                    strict=True,
                )
            ):
                raise DatovizV04Unsupported(
                    f"consumed native {field} differs from authoritative geometry"
                )
        outer = info.panel_rect_px
        for index in range(dvz.dvz_panel_frame_guide_count(snapshot)):
            guide = dvz.DvzGuideLayout()
            if not dvz.dvz_panel_frame_guide_layout(snapshot, index, _ctypes_pointer_arg(guide)):
                raise DatovizV04Unsupported("consumed native guide readback failed")
            box = guide.box_px
            if guide.has_box and (
                box.x < outer.x - 0.002
                or box.y < outer.y - 0.002
                or box.x + box.width > outer.x + outer.width + 0.002
                or box.y + box.height > outer.y + outer.height + 0.002
            ):
                raise DatovizV04Unsupported(
                    "consumed native axis guide does not fit authoritative outer panel"
                )
    finally:
        dvz.dvz_panel_frame_unref(snapshot)
