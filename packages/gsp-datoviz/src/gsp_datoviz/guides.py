"""Native axis and colorbar realization."""

from __future__ import annotations

from typing import Any

import numpy as np
from gsp.protocol import (
    AxisGuideStyle,
    ColorbarGuide,
    ColorbarOrientation,
    ColorbarPlacement,
    ColorMapId,
    StrokeCap,
    TickDirection,
)

from ._state import (
    _BUILTIN_COLORMAP_NAMES,
    DATOVIZ_REVIEW_PLOT_MARGINS,
    DVZ_COLORBAR_ORIENTATION_HORIZONTAL,
    DVZ_COLORBAR_ORIENTATION_VERTICAL,
    DVZ_COLORBAR_PLACEMENT_ATTACHED,
    DVZ_COLORBAR_PLACEMENT_DETACHED,
    DVZ_HORIZONTAL_ANCHOR_RIGHT,
    DVZ_PLACEMENT_SPACE_PANEL,
    DVZ_SCENE_ANCHOR_PANEL_BOTTOM,
    DVZ_SCENE_ANCHOR_PANEL_LEFT,
    DVZ_SCENE_ANCHOR_PANEL_RIGHT,
    DVZ_SCENE_ANCHOR_PANEL_TOP,
    DVZ_VERTICAL_ANCHOR_CENTER,
    DatovizV04Unsupported,
)
from .native_api import (
    _ctypes_pointer_arg,
    _enum_value,
    _require_datoviz_success,
    _stroke_cap_value,
    fill_stroke_dash,
)

# GSP-SCENE-028 semantic dash fields and the native DvzAxisStyle fields they set
# (engine contract.json). The engine draws guides with the same GPU path dashing
# as data paths; nothing here splits guide lines on the CPU.
AXIS_DASH_FIELDS: dict[str, tuple[str, ...]] = {
    "grid_dash": ("grid_dash",),
    "spine_dash": ("spine_dash",),
    "tick_dash": ("major_tick_dash", "minor_tick_dash"),
}


def axis_dash_ready(dvz: Any, semantic: str) -> bool:
    """Whether DvzAxisStyle carries the native dash fields for one GSP-SCENE-028 field."""
    style_type = getattr(dvz, "DvzAxisStyle", None) if dvz is not None else None
    fields = {field[0] for field in getattr(style_type, "_fields_", ())}
    return set(AXIS_DASH_FIELDS[semantic]) <= fields


def _assign_axis_dashes(dvz: Any, style: Any, guide_style: AxisGuideStyle | None) -> None:
    """Set native guide dashes (logical px, unscaled like guide widths) or refuse."""
    if guide_style is None:
        return
    butt = _stroke_cap_value(dvz, StrokeCap.BUTT)
    for semantic, native_fields in AXIS_DASH_FIELDS.items():
        dash = getattr(guide_style, semantic)
        if dash is None:
            continue  # Native guide styles default to solid.
        if not axis_dash_ready(dvz, semantic):
            raise DatovizV04Unsupported(
                f"Datoviz axis style cannot dash guides (GSP-SCENE-028 {semantic} needs "
                f"DvzAxisStyle.{'/'.join(native_fields)})"
            )
        for name in native_fields:
            # GSP-SCENE-028 guide dashes have butt ends.
            fill_stroke_dash(getattr(style, name), dash, 1.0, butt)


# Native theme tokens (C-UNITS). Sizes are defined in points and resolved once with
# ``native_theme_scale`` (reference_dpi / 72, then the canvas-to-host conversion every
# GSP _px value gets). Values are the former pixel tokens x 72/96, so a scene at the
# default 96 reference dpi renders exactly as before; imports follow the figure dpi.
NATIVE_THEME_VERSION = "native-theme.v2"
NATIVE_THEME_LEGACY_DPI = 96.0
_PT_PER_LEGACY_PX = 72.0 / NATIVE_THEME_LEGACY_DPI
NATIVE_THEME_AXIS_PT: dict[str, float] = {
    "spine_width": 1.75 * _PT_PER_LEGACY_PX,
    "major_tick_width": 1.5 * _PT_PER_LEGACY_PX,
    "minor_tick_width": 1.0 * _PT_PER_LEGACY_PX,
    "grid_width": 1.0 * _PT_PER_LEGACY_PX,
    "major_tick_length": 7.0 * _PT_PER_LEGACY_PX,
    "minor_tick_length": 4.0 * _PT_PER_LEGACY_PX,
    "tick_gap_px": 5.0 * _PT_PER_LEGACY_PX,
    "label_gap_px": 9.0 * _PT_PER_LEGACY_PX,
    "tick_size_px": 15.0 * _PT_PER_LEGACY_PX,
    "label_size_px": 17.0 * _PT_PER_LEGACY_PX,
}
NATIVE_THEME_TITLE_PT = 18.0 * _PT_PER_LEGACY_PX
NATIVE_THEME_MIN_TICK_SPACING_PT = 100.0 * _PT_PER_LEGACY_PX


def native_theme_scale(reference_dpi: float, canvas_to_host: float = 1.0) -> float:
    """Return Datoviz logical px per native-theme point for one canvas."""
    if not reference_dpi > 0 or not canvas_to_host > 0:
        raise ValueError("native theme scale needs a positive reference dpi and canvas scale")
    return float(reference_dpi) / 72.0 * float(canvas_to_host)


def renderer_native_theme_scale(renderer: Any) -> float:
    """Return a renderer's native-theme scale; renderers without a canvas keep legacy px."""
    method = getattr(renderer, "_native_theme_scale", None)
    return float(method()) if callable(method) else NATIVE_THEME_LEGACY_DPI / 72.0


def native_theme_px(points: float, theme_scale: float) -> float:
    """Resolve one native-theme size in points to Datoviz logical px."""
    return float(points) * float(theme_scale)


def tick_label_visibility_ready(dvz: Any) -> bool:
    """Whether the native axis style can hide tick labels (GSP-SCENE-020)."""
    style_type = getattr(dvz, "DvzAxisStyle", None) if dvz is not None else None
    fields = getattr(style_type, "_fields_", ())
    return any(field[0] == "show_tick_labels" for field in fields)


def tick_direction_ready(dvz: Any) -> bool:
    """Whether native axis styles take a tick direction (GSP-SCENE-032).

    ``datoviz-native-tick-policy`` contract: ``DvzAxisStyle.major_tick_direction`` and
    ``minor_tick_direction`` with ``DVZ_AXIS_TICK_DIRECTION_OUT/IN/INOUT``. Older
    runtimes draw every tick inward.
    """
    style_type = getattr(dvz, "DvzAxisStyle", None) if dvz is not None else None
    fields = {field[0] for field in getattr(style_type, "_fields_", ())}
    return (
        getattr(dvz, "DVZ_AXIS_TICK_DIRECTION_OUT", None) is not None
        and {"major_tick_direction", "minor_tick_direction"} <= fields
    )


TICK_DIRECTION_ADAPTATION = (
    "axis_tick_direction_adapted: this Datoviz runtime draws tick marks inside the plot "
    "whatever AxisGuideStyle.tick_direction requests (GSP-SCENE-032)"
)


def apply_tick_direction(dvz: Any, style: Any, guide_style: AxisGuideStyle | None) -> None:
    """Set both native tick directions from the guide style (outward by default)."""
    if not tick_direction_ready(dvz):
        return
    direction = TickDirection.OUT if guide_style is None else guide_style.tick_direction
    value = int(getattr(dvz, f"DVZ_AXIS_TICK_DIRECTION_{direction.name}"))
    style.major_tick_direction = value
    style.minor_tick_direction = value


def tick_label_rotation_ready(dvz: Any) -> bool:
    """Whether the native axis style can rotate x tick labels (GSP-SCENE-025)."""
    style_type = getattr(dvz, "DvzAxisStyle", None) if dvz is not None else None
    fields = {field[0] for field in getattr(style_type, "_fields_", ())}
    return {"tick_label_angle", "tick_label_anchor"} <= fields and hasattr(
        dvz, "DVZ_AXIS_TICK_LABEL_ANCHOR_CENTER"
    )


def _configure_axis_review_style(
    dvz: Any,
    axis: Any,
    *,
    show_spine: bool = True,
    show_tick_marks: bool = True,
    show_tick_labels: bool = True,
    tick_label_rotation_rad: float = 0.0,
    tick_label_rotation_centered: bool = False,
    tick_labels_on_top: bool = False,
    guide_style: AxisGuideStyle | None = None,
    theme_scale: float = NATIVE_THEME_LEGACY_DPI / 72.0,
    show_minor_ticks: bool = False,
    px_scale: float = 1.0,
    show_minor_grid: bool = False,
) -> None:
    """Apply the native review axis theme; ``theme_scale`` is Datoviz px per point.

    ``px_scale`` converts GSP canvas px (``AxisGuideStyle`` sizes) to Datoviz px.
    """
    style_factory = getattr(dvz, "dvz_axis_style", None)
    style_setter = getattr(dvz, "dvz_axis_set_style", None)
    if style_factory is None or style_setter is None:
        if guide_style is not None and any(
            getattr(guide_style, name) is not None for name in AXIS_DASH_FIELDS
        ):
            raise DatovizV04Unsupported("Datoviz axis style is unavailable for guide dashes")
        return
    style = style_factory()
    for name, points in NATIVE_THEME_AXIS_PT.items():
        if hasattr(style, name):
            setattr(style, name, native_theme_px(points, theme_scale))
    _apply_guide_style_sizes(style, guide_style, px_scale)
    if hasattr(style, "plot_margin_left"):
        style.plot_margin_left = DATOVIZ_REVIEW_PLOT_MARGINS[0]
    if hasattr(style, "plot_margin_right"):
        style.plot_margin_right = DATOVIZ_REVIEW_PLOT_MARGINS[1]
    if hasattr(style, "plot_margin_bottom"):
        style.plot_margin_bottom = DATOVIZ_REVIEW_PLOT_MARGINS[2]
    if hasattr(style, "plot_margin_top"):
        style.plot_margin_top = DATOVIZ_REVIEW_PLOT_MARGINS[3]
    if hasattr(style, "show_spine"):
        style.show_spine = show_spine
    elif not show_spine:
        raise DatovizV04Unsupported("Datoviz axis style cannot hide the spine")
    if hasattr(style, "show_major_ticks"):
        style.show_major_ticks = show_tick_marks
    elif not show_tick_marks:
        raise DatovizV04Unsupported("Datoviz axis style cannot hide tick marks")
    if hasattr(style, "show_minor_ticks"):
        # GSP draws minor ticks only on request (TickSpec.minor_visible); the native
        # theme's own minor ticks would add marks the source never asked for.
        style.show_minor_ticks = bool(show_minor_ticks and show_tick_marks)
    apply_tick_direction(dvz, style, guide_style)
    apply_minor_grid(dvz, style, guide_style, show_minor_grid, px_scale)
    if tick_label_visibility_ready(dvz):
        style.show_tick_labels = show_tick_labels
    elif not show_tick_labels:
        raise DatovizV04Unsupported(
            "Datoviz axis style cannot hide tick labels (needs DvzAxisStyle.show_tick_labels)"
        )
    if tick_label_rotation_rad:
        if not tick_label_rotation_ready(dvz):
            raise DatovizV04Unsupported(
                "Datoviz axis style cannot rotate tick labels "
                "(needs DvzAxisStyle.tick_label_angle/tick_label_anchor)"
            )
        from gsp.protocol import rotated_tick_label_anchor

        anchor = (
            "CENTER"
            if tick_label_rotation_centered
            else rotated_tick_label_anchor(tick_label_rotation_rad, top=tick_labels_on_top).upper()
        )
        style.tick_label_angle = float(tick_label_rotation_rad)
        style.tick_label_anchor = int(getattr(dvz, f"DVZ_AXIS_TICK_LABEL_ANCHOR_{anchor}"))
    _assign_style_color(style, "spine_color", (32, 32, 32, 255))
    _assign_style_color(style, "major_tick_color", (32, 32, 32, 255))
    _assign_style_color(style, "minor_tick_color", (90, 90, 90, 220))
    _assign_style_color(style, "grid_color", (150, 150, 150, 190))
    apply_guide_tick_colors(style, guide_style)
    _assign_axis_dashes(dvz, style, guide_style)
    _require_datoviz_success(
        style_setter(axis, style),
        "Datoviz axis style configuration failed",
    )


# AxisGuideStyle size hints and the native DvzAxisStyle fields that realize them.
AXIS_GUIDE_STYLE_NATIVE_SIZES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("axis_label_font_size_px", ("label_size_px",)),
    ("tick_label_font_size_px", ("tick_size_px",)),
    ("tick_length_px", ("major_tick_length",)),
    ("tick_width_px", ("major_tick_width",)),
    ("tick_label_padding_px", ("tick_gap_px",)),
    ("axis_label_padding_px", ("label_gap_px",)),
    ("grid_width_px", ("grid_width",)),
    # GSP-SCENE-035: minor tick mark sizes.
    ("minor_tick_length_px", ("minor_tick_length",)),
    ("minor_tick_width_px", ("minor_tick_width",)),
    ("spine_width_px", ("spine_width",)),
)


# Highest native grid alpha that Datoviz still draws (see apply_guide_tick_colors).
GRID_ALPHA_MAX = 254


def apply_guide_tick_colors(style: Any, guide_style: AxisGuideStyle | None) -> None:
    """GSP-SCENE-035 tick mark, grid and spine colours (straight RGBA) as native RGBA8."""
    if guide_style is None:
        return
    for gsp_name, native_name in (
        ("tick_rgba", "major_tick_color"),
        ("minor_tick_rgba", "minor_tick_color"),
        ("grid_rgba", "grid_color"),
        ("spine_rgba", "spine_color"),
        ("tick_label_rgba", "tick_label_color"),
        ("axis_label_rgba", "axis_label_color"),
        ("minor_grid_rgba", "minor_grid_color"),
    ):
        rgba = getattr(guide_style, gsp_name)
        if rgba is None:
            continue
        if not hasattr(style, native_name):
            raise DatovizV04Unsupported(
                f"GSP_AXIS_STYLE_UNSUPPORTED: Datoviz axis style cannot realize {gsp_name}"
            )
        rgba8 = tuple(round(255 * c) for c in rgba)
        if native_name in ("grid_color", "minor_grid_color"):
            # Datoviz draws no grid line at all with an opaque grid colour (alpha 255;
            # native defect R-GRID-OPAQUE). Alpha 254 blends within one 8-bit level of
            # the opaque colour, so the grid shows as the source draws it.
            rgba8 = (*rgba8[:3], min(rgba8[3], GRID_ALPHA_MAX))
        _assign_style_color(style, native_name, rgba8)
        flag = LABEL_COLOR_FLAGS.get(native_name)
        if flag is not None:
            if not hasattr(style, flag):
                raise DatovizV04Unsupported(
                    f"GSP_AXIS_STYLE_UNSUPPORTED: Datoviz axis style cannot realize {gsp_name}"
                )
            setattr(style, flag, True)


# GSP-SCENE-036 label colours need their native "has_*" switch.
LABEL_COLOR_FLAGS = {
    "tick_label_color": "has_tick_label_color",
    "axis_label_color": "has_axis_label_color",
}


def label_colors_ready(dvz: Any) -> bool:
    """Whether DvzAxisStyle carries tick and axis label colours (GSP-SCENE-036)."""
    fields = {f[0] for f in getattr(getattr(dvz, "DvzAxisStyle", None), "_fields_", ())}
    return {
        "tick_label_color",
        "has_tick_label_color",
        "axis_label_color",
        "has_axis_label_color",
    } <= fields


MINOR_GRID_FIELDS = ("show_minor_grid", "minor_grid_color", "minor_grid_width", "minor_grid_dash")


def minor_grid_ready(dvz: Any) -> bool:
    """Whether DvzAxisStyle carries the native minor grid (GSP-SCENE-036)."""
    fields = {f[0] for f in getattr(getattr(dvz, "DvzAxisStyle", None), "_fields_", ())}
    return set(MINOR_GRID_FIELDS) <= fields


def apply_minor_grid(
    dvz: Any, style: Any, guide_style: AxisGuideStyle | None, show: bool, px_scale: float
) -> None:
    """GSP-SCENE-036 minor grid: visibility, width (canvas to Datoviz px) and dash."""
    if not show:
        if hasattr(style, "show_minor_grid"):
            style.show_minor_grid = False
        return
    if not minor_grid_ready(dvz):
        raise DatovizV04Unsupported(
            "GSP_AXIS_STYLE_UNSUPPORTED: Datoviz axis style cannot draw minor grid lines "
            "(GSP-SCENE-036 needs "
            "DvzAxisStyle.show_minor_grid)"
        )
    style.show_minor_grid = True
    if guide_style is None:
        return
    if guide_style.minor_grid_width_px is not None:
        style.minor_grid_width = float(guide_style.minor_grid_width_px) * float(px_scale)
    if guide_style.minor_grid_dash is not None:
        fill_stroke_dash(
            style.minor_grid_dash,
            guide_style.minor_grid_dash,
            1.0,
            _stroke_cap_value(dvz, StrokeCap.BUTT),
        )


def _apply_guide_style_sizes(style: Any, guide_style: AxisGuideStyle | None, scale: float) -> None:
    """Realize explicit AxisGuideStyle sizes; refuse one the native style cannot hold."""
    if guide_style is None:
        return
    if guide_style.guide_margin_px is not None:
        raise DatovizV04Unsupported("Datoviz native axes do not realize guide_margin_px")
    for gsp_name, native_names in AXIS_GUIDE_STYLE_NATIVE_SIZES:
        value = getattr(guide_style, gsp_name)
        if value is None:
            continue
        if not all(hasattr(style, name) for name in native_names):
            raise DatovizV04Unsupported(
                f"GSP_AXIS_STYLE_UNSUPPORTED: Datoviz axis style cannot realize {gsp_name}"
            )
        for name in native_names:
            setattr(style, name, float(value) * float(scale))


def _configure_axis_review_plot_margins(dvz: Any, axis: Any) -> None:
    margin_setter = getattr(dvz, "dvz_axis_set_plot_margins", None)
    if margin_setter is None:
        return
    _require_datoviz_success(
        margin_setter(axis, *DATOVIZ_REVIEW_PLOT_MARGINS),
        "Datoviz axis plot margin configuration failed",
    )


def _assign_style_color(style: Any, field_name: str, color: tuple[int, int, int, int]) -> None:
    target = getattr(style, field_name, None)
    if target is None:
        return
    for index, channel in enumerate(color):
        target[index] = channel


def _builtin_colormap_value(dvz: Any, colormap_id: ColorMapId) -> int:
    name, fallback = _BUILTIN_COLORMAP_NAMES[colormap_id]
    return _enum_value(dvz, "DvzBuiltinColormap", name, fallback)


def _colorbar_orientation_value(dvz: Any, orientation: ColorbarOrientation) -> int:
    if orientation is ColorbarOrientation.VERTICAL:
        return _enum_value(
            dvz,
            "DvzColorbarOrientation",
            "DVZ_COLORBAR_ORIENTATION_VERTICAL",
            DVZ_COLORBAR_ORIENTATION_VERTICAL,
        )
    if orientation is ColorbarOrientation.HORIZONTAL:
        return _enum_value(
            dvz,
            "DvzColorbarOrientation",
            "DVZ_COLORBAR_ORIENTATION_HORIZONTAL",
            DVZ_COLORBAR_ORIENTATION_HORIZONTAL,
        )
    raise DatovizV04Unsupported(f"unsupported Datoviz colorbar orientation: {orientation.value}")


def _colorbar_anchor_value(dvz: Any, placement: ColorbarPlacement | None) -> int:
    if placement is ColorbarPlacement.RIGHT or placement is None:
        return _enum_value(
            dvz,
            "DvzSceneAnchor",
            "DVZ_SCENE_ANCHOR_PANEL_RIGHT",
            DVZ_SCENE_ANCHOR_PANEL_RIGHT,
        )
    if placement is ColorbarPlacement.LEFT:
        return _enum_value(
            dvz,
            "DvzSceneAnchor",
            "DVZ_SCENE_ANCHOR_PANEL_LEFT",
            DVZ_SCENE_ANCHOR_PANEL_LEFT,
        )
    if placement is ColorbarPlacement.BOTTOM:
        return _enum_value(
            dvz,
            "DvzSceneAnchor",
            "DVZ_SCENE_ANCHOR_PANEL_BOTTOM",
            DVZ_SCENE_ANCHOR_PANEL_BOTTOM,
        )
    if placement is ColorbarPlacement.TOP:
        return _enum_value(
            dvz,
            "DvzSceneAnchor",
            "DVZ_SCENE_ANCHOR_PANEL_TOP",
            DVZ_SCENE_ANCHOR_PANEL_TOP,
        )
    raise DatovizV04Unsupported(f"unsupported Datoviz colorbar placement: {placement.value}")


def _colorbar_axis_clearance_px(guide: ColorbarGuide, axis_state: Any, view: Any) -> float:
    """Leave room for native bottom/left axis adornments between plot and ramp.

    Use the same review font/tick sizes as the axis style above. Explicit tick labels
    determine the left lane; automatic ranges get a conservative formatted-width estimate.
    """
    if axis_state is None:
        return 0.0
    if guide.placement is ColorbarPlacement.BOTTOM:
        return 7.0 + 5.0 + 15.0 + 8.0 + (9.0 + 17.0 if axis_state.x_label else 0.0)
    if guide.placement is ColorbarPlacement.LEFT:
        labels = axis_state.y_tick_labels or tuple(f"{value:.3g}" for value in view.y_range)
        text_width = max(24.0, max((len(label) for label in labels), default=0) * 9.0)
        return 7.0 + 5.0 + text_width + 8.0 + (9.0 + 17.0 if axis_state.y_label else 0.0)
    return 0.0


def _configure_colorbar_layout(
    dvz: Any,
    desc: Any,
    guide: ColorbarGuide,
    width: int,
    height: int,
    *,
    canvas_px_scale: float,
    attached: bool = True,
) -> None:
    """Reserve a native outside-plot guide strip unless consuming an exact layout.

    Attached guides use native content-aware reserves, including explicit tick labels,
    and follow the plot edge on resize. Consumed layouts retain their exact plot extent
    and the existing detached guide adaptation.
    """
    ramp_width_px = float(guide.style.ramp_width_px * canvas_px_scale)
    tick_length_px = float(guide.style.tick_length_px * canvas_px_scale)
    label_gap_px = float(guide.style.label_gap_px * canvas_px_scale)
    min_length_px = float(guide.style.min_length_px * canvas_px_scale)
    if hasattr(desc, "orientation"):
        desc.orientation = _colorbar_orientation_value(dvz, guide.orientation)
    if hasattr(desc, "placement_mode"):
        mode_name = (
            "DVZ_COLORBAR_PLACEMENT_ATTACHED" if attached else ("DVZ_COLORBAR_PLACEMENT_DETACHED")
        )
        desc.placement_mode = _enum_value(
            dvz,
            "DvzColorbarPlacementMode",
            mode_name,
            DVZ_COLORBAR_PLACEMENT_ATTACHED if attached else DVZ_COLORBAR_PLACEMENT_DETACHED,
        )
    if hasattr(desc, "ramp_width_px"):
        desc.ramp_width_px = ramp_width_px
    if hasattr(desc, "tick_length_px"):
        desc.tick_length_px = tick_length_px
    if hasattr(desc, "label_gap_px"):
        desc.label_gap_px = label_gap_px
    if attached:
        return
    placement = getattr(desc, "placement", None)
    if placement is None:
        return
    if hasattr(placement, "space"):
        placement.space = _enum_value(
            dvz,
            "DvzPlacementSpace",
            "DVZ_PLACEMENT_SPACE_PANEL",
            DVZ_PLACEMENT_SPACE_PANEL,
        )
    if hasattr(placement, "horizontal_anchor"):
        placement.horizontal_anchor = _enum_value(
            dvz,
            "DvzHorizontalAnchor",
            "DVZ_HORIZONTAL_ANCHOR_RIGHT",
            DVZ_HORIZONTAL_ANCHOR_RIGHT,
        )
    if hasattr(placement, "vertical_anchor"):
        placement.vertical_anchor = _enum_value(
            dvz,
            "DvzVerticalAnchor",
            "DVZ_VERTICAL_ANCHOR_CENTER",
            DVZ_VERTICAL_ANCHOR_CENTER,
        )
    if hasattr(placement, "offset_x_px"):
        placement.offset_x_px = -max(48.0, float(width) * 0.060)
    if hasattr(placement, "offset_y_px"):
        placement.offset_y_px = 0.0
    if hasattr(placement, "width_px"):
        placement.width_px = ramp_width_px
    if hasattr(placement, "height_px"):
        placement.height_px = max(min_length_px, float(height) * guide.style.length_fraction)


def _configure_colorbar_format(dvz: Any, colorbar: Any) -> None:
    if not hasattr(dvz, "dvz_format_desc") or not hasattr(dvz, "dvz_colorbar_set_format"):
        return
    fmt = dvz.dvz_format_desc()
    if hasattr(fmt, "precision"):
        fmt.precision = 2
    if hasattr(fmt, "trim_trailing_zeros"):
        fmt.trim_trailing_zeros = True
    dvz.dvz_colorbar_set_format(colorbar, _ctypes_pointer_arg(fmt))


def _configure_colorbar_ticks(dvz: Any, colorbar: Any, guide: ColorbarGuide) -> None:
    if not guide.ticks:
        return
    setter = getattr(dvz, "dvz_colorbar_set_ticks", None)
    if setter is None:
        raise DatovizV04Unsupported(
            "Datoviz colorbar explicit ticks are unavailable: missing dvz_colorbar_set_ticks"
        )

    values = np.asarray(guide.ticks, dtype=np.float64)
    labels = list(guide.tick_labels) if guide.tick_labels else None
    _require_datoviz_success(
        setter(colorbar, values, labels),
        "Datoviz colorbar explicit tick configuration failed",
    )
