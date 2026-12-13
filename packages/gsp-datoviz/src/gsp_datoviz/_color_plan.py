"""Checked lowering of immutable indexed guides to a copied Datoviz plan."""

from __future__ import annotations

import ctypes as ct
from typing import Any

from gsp.protocol import (
    ColorbarGuide,
    ColorScale,
    ContourBands,
)
from gsp.protocol.color_mapping import guide_plan, requires_color_plan

from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success


def needs_plan(scale: ColorScale, guide: ColorbarGuide) -> bool:
    from gsp.protocol.color_mapping import guide_requires_color_plan
    from gsp.protocol import ColorbarGuideStyle

    return (
        requires_color_plan(scale)
        or guide_requires_color_plan(guide)
        or guide.style != ColorbarGuideStyle()
    )


def check_color_plan(
    dvz: Any, guide: ColorbarGuide, scale: ColorScale, bands: ContourBands | None = None
) -> None:
    """Reject missing runtime support or unrepresentable plans before allocation."""
    if not needs_plan(scale, guide):
        return
    if not all(
        callable(getattr(dvz, name, None))
        for name in ("dvz_colorbar_plan", "dvz_colorbar_set_plan", "DvzColorbarPlan", "DvzColor")
    ):
        raise DatovizV04Unsupported("color_plan_unsupported: missing dvz_colorbar_set_plan API")
    plan = dvz.dvz_colorbar_plan()
    if (
        not isinstance(plan, dvz.DvzColorbarPlan)
        or plan.struct_size != ct.sizeof(plan)
        or not hasattr(plan, "length_fraction")
    ):
        raise DatovizV04Unsupported("color_plan_unsupported: incompatible DvzColorbarPlan ABI")
    resolved = guide_plan(scale, guide, bands=bands)
    if (
        len(resolved.ticks) > 16
        or len(resolved.colors) > 65536
        or len(resolved.minor_positions) > 256
    ):
        raise DatovizV04Unsupported("color_plan_unsupported: native row or tick capacity")
    for label in resolved.labels:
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
    source = guide_plan(scale, guide, bands=bands)
    plan = dvz.dvz_colorbar_plan()
    plan.count = len(source.colors)
    plan.edges = source.edges.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.colors = source.colors.ctypes.data_as(ct.POINTER(dvz.DvzColor))
    plan.tick_count = len(source.ticks)
    plan.tick_values = source.ticks.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.tick_positions = source.positions.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.tick_labels = (ct.c_char_p * plan.tick_count)(*(s.encode("utf-8") for s in source.labels))
    plan.tick_markup = source.markup.ctypes.data_as(ct.POINTER(ct.c_uint8))
    plan.minor_count = len(source.minor_positions)
    plan.minor_positions = source.minor_positions.ctypes.data_as(ct.POINTER(ct.c_double))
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
