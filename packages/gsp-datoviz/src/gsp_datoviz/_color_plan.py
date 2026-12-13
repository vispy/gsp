"""Checked lowering of immutable indexed guides to a copied Datoviz plan."""

from __future__ import annotations

import ctypes as ct
from typing import Any

import numpy as np
from gsp.protocol import ColorbarGuide, ColorScale
from gsp.protocol.color_mapping import palette_lut, requires_color_plan

from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success


def check_color_plan(dvz: Any, guide: ColorbarGuide, scale: ColorScale) -> None:
    """Reject missing runtime support or unrepresentable plans before allocation."""
    if not requires_color_plan(scale):
        return
    if not all(
        callable(getattr(dvz, name, None))
        for name in ("dvz_colorbar_plan", "dvz_colorbar_set_plan", "DvzColorbarPlan", "DvzColor")
    ):
        raise DatovizV04Unsupported("color_plan_unsupported: missing dvz_colorbar_set_plan API")
    plan = dvz.dvz_colorbar_plan()
    if not isinstance(plan, dvz.DvzColorbarPlan) or plan.struct_size != ct.sizeof(plan):
        raise DatovizV04Unsupported("color_plan_unsupported: incompatible DvzColorbarPlan ABI")
    if len(guide.ticks) > 16 or len(palette_lut(scale)) > 65536:
        raise DatovizV04Unsupported("color_plan_unsupported: native row or tick capacity")
    for label in guide.tick_labels or ():
        if "\x00" in label or len(label.encode("utf-8")) >= 128:
            raise DatovizV04Unsupported("color_plan_unsupported: invalid native tick label")
    lo, hi = scale.normalize.vmin, scale.normalize.vmax
    if not np.isfinite(hi - lo) or any(t < lo or t > hi for t in guide.ticks):
        raise DatovizV04Unsupported("color_plan_unsupported: invalid tick domain")


def set_color_plan(dvz: Any, bar: Any, guide: ColorbarGuide, scale: ColorScale) -> None:
    """The C setter takes an owned copy, including all strings, before returning."""
    plan = dvz.dvz_colorbar_plan()
    rows = np.ascontiguousarray(palette_lut(scale))
    plan.count = len(rows)
    edges = np.linspace(0, 1, len(rows) + 1, dtype=np.float64)
    plan.edges = edges.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.colors = rows.ctypes.data_as(ct.POINTER(dvz.DvzColor))
    lo, hi = scale.normalize.vmin, scale.normalize.vmax
    ticks = np.asarray(guide.ticks or np.linspace(lo, hi, 5), dtype=np.float64)
    positions = (ticks - lo) / (hi - lo)
    plan.tick_count = len(ticks)
    plan.tick_values = ticks.ctypes.data_as(ct.POINTER(ct.c_double))
    plan.tick_positions = positions.ctypes.data_as(ct.POINTER(ct.c_double))
    if guide.tick_labels:
        plan.tick_labels = (ct.c_char_p * len(ticks))(
            *(s.encode("utf-8") for s in guide.tick_labels)
        )
    _require_datoviz_success(
        dvz.dvz_colorbar_set_plan(bar, ct.byref(plan)), "Datoviz colorbar plan rejected"
    )
