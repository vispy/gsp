"""Checked lowering of immutable indexed guides to a copied Datoviz plan."""

from __future__ import annotations

import ctypes as ct
import numpy as np
from typing import Any

from gsp.protocol import (
    ColorbarGuide,
    ColorScale,
    ContourBands,
)
from gsp.protocol.color_mapping import guide_plan, requires_color_plan

from ._state import DatovizV04Unsupported


def color_plan_ready(dvz: Any) -> bool:
    """Check all ABI fields used by plan lowering and measured queries."""
    if not all(
        callable(getattr(dvz, name, None))
        for name in (
            "dvz_colorbar_plan",
            "DvzColorbarPlan",
            "DvzColor",
            "dvz_colorbar_set_plan",
            "dvz_colorbar_body_rect_px",
            "DvzRect",
        )
    ):
        return False
    try:
        plan = dvz.dvz_colorbar_plan()
        return (
            isinstance(plan, dvz.DvzColorbarPlan)
            and plan.struct_size == ct.sizeof(plan)
            and plan.flags == 0
            and all(
                hasattr(plan, name)
                for name in (
                    "length_fraction",
                    "anchor_fraction",
                    "min_length_px",
                    "tick_is_minor",
                    "minor_tick_label_size_px",
                    "minor_tick_width_px",
                    "minor_tick_length_px",
                )
            )
        )
    except (AttributeError, TypeError, ValueError, ct.ArgumentError):
        return False


def needs_plan(dvz: Any, scale: ColorScale, guide: ColorbarGuide) -> bool:
    from gsp.protocol.color_mapping import guide_requires_color_plan
    from gsp.protocol import ColorbarGuideStyle

    return (
        requires_color_plan(scale)
        or guide_requires_color_plan(guide)
        or (guide.style != ColorbarGuideStyle() and color_plan_ready(dvz))
    )


def check_color_plan(
    dvz: Any, guide: ColorbarGuide, scale: ColorScale, bands: ContourBands | None = None
) -> None:
    """Reject missing runtime support or unrepresentable plans before allocation."""
    if not needs_plan(dvz, scale, guide):
        return
    if not color_plan_ready(dvz):
        raise DatovizV04Unsupported(
            "color_plan_unsupported: missing dvz_colorbar_set_plan API or incompatible DvzColorbarPlan ABI"
        )
    resolved = guide_plan(scale, guide, bands=bands)
    labeled_minor = sum(bool(label) for label in resolved.minor_labels)
    if (
        len(resolved.ticks) + labeled_minor > 16
        or len(resolved.colors) > 65536
        or len(resolved.minor_positions) - labeled_minor > 256
    ):
        raise DatovizV04Unsupported("color_plan_unsupported: native row or tick capacity")
    for label in (*resolved.labels, *resolved.minor_labels):
        if "\x00" in label or len(label.encode("utf-8")) >= 128:
            raise DatovizV04Unsupported("color_plan_unsupported: invalid native tick label")


def set_color_plan(
    dvz: Any,
    bar: Any,
    guide: ColorbarGuide,
    scale: ColorScale,
    bands: ContourBands | None = None,
    *,
    canvas_px_scale: float = 1,
) -> None:
    """The C setter takes an owned copy, including all strings, before returning."""
    from .native_api import _require_datoviz_success

    source = guide_plan(scale, guide, bands=bands)
    plan = dvz.dvz_colorbar_plan()
    plan.count = len(source.colors)
    plan.edges = source.edges.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.colors = source.colors.ctypes.data_as(ct.POINTER(dvz.DvzColor))
    # Labeled minor ticks share the measured text lane, with their own stroke and font.
    minor_mask = np.asarray([bool(label) for label in source.minor_labels], dtype=bool)
    labels = (*source.labels, *(label for label in source.minor_labels if label))
    ticks = np.concatenate((source.ticks, source.minor_ticks[minor_mask]))
    positions = np.concatenate((source.positions, source.minor_positions[minor_mask]))
    markup = np.concatenate((source.markup, source.minor_markup[minor_mask]))
    flags = (np.arange(len(labels)) >= len(source.ticks)).astype(np.uint8)
    unlabeled = source.minor_positions[~minor_mask]
    plan.tick_count = len(labels)
    plan.tick_values = ticks.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.tick_positions = positions.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.tick_labels = (ct.c_char_p * plan.tick_count)(*(s.encode("utf-8") for s in labels))
    plan.tick_markup = markup.ctypes.data_as(ct.POINTER(ct.c_uint8))
    plan.tick_is_minor = flags.ctypes.data_as(ct.POINTER(ct.c_uint8))
    plan.minor_count = len(unlabeled)
    plan.minor_positions = unlabeled.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.minor_tick_width_px = guide.style.minor_tick_width_px * canvas_px_scale
    plan.minor_tick_length_px = guide.style.minor_tick_length_px * canvas_px_scale
    plan.minor_tick_label_size_px = guide.style.minor_tick_label_size_px * canvas_px_scale
    plan.low_fraction = source.low_fraction
    plan.high_fraction = source.high_fraction
    plan.low_color = dvz.DvzColor(*source.low_color)
    plan.high_color = dvz.DvzColor(*source.high_color)
    plan.rectangular = source.rectangular
    plan.inverted = source.inverted
    plan.length_fraction = guide.style.length_fraction
    plan.min_length_px = guide.style.min_length_px * canvas_px_scale
    plan.anchor_fraction = guide.anchor_fraction
    _require_datoviz_success(
        dvz.dvz_colorbar_set_plan(bar, ct.byref(plan)), "Datoviz colorbar plan rejected"
    )
