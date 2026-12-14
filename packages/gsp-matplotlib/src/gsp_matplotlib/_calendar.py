"""Portable UTC readings on the live Matplotlib primary axis."""

from __future__ import annotations
from typing import Any
from matplotlib.ticker import Locator, Formatter, NullLocator, NullFormatter
import numpy as np
from gsp.protocol import (
    CalendarResolverInputV1,
    resolve_calendar_ticks,
    calendar_missing_capabilities,
)


class _CalendarLocator(Locator):
    """Regenerate from a live source range without mutating the data limits."""

    def __init__(self, descriptor, provider):
        super().__init__()
        self.descriptor = descriptor
        self.provider = provider
        self._key = None
        self._readings = None
        self._revision = 0

    def readings(self):
        ax = self.axis.axes
        limits = tuple(map(float, self.axis.get_view_interval()))
        data = tuple(map(float, self.axis.get_data_interval()))
        if not np.isfinite(data).all() or data[0] == data[1]:
            data = limits
        pixels = ax.bbox.width if self.axis.axis_name == "x" else ax.bbox.height
        key = (limits, data, float(pixels), float(ax.figure.dpi))
        if self._key != key:
            req = CalendarResolverInputV1(*key, self._revision + 1)
            missing = calendar_missing_capabilities(self.descriptor, self.provider, request=req)
            if missing:
                raise ValueError(f"calendar unsupported: {missing}")
            resolved = resolve_calendar_ticks(self.descriptor, req)
            self._readings = resolved
            self._key = key
            self._revision = req.revision
        return self._readings

    def __call__(self):
        return np.asarray(self.readings().values, dtype=np.float64)


class _CalendarFormatter(Formatter):
    def __init__(self, locator):
        super().__init__()
        self._calendar = locator

    def __call__(self, x, pos=None):
        reading = self._calendar.readings()
        if pos is not None and 0 <= pos < len(reading.values) and reading.values[pos] == x:
            return reading.labels[pos]
        return dict(zip(reading.values, reading.labels)).get(x, "")

    def get_offset(self):
        return self._calendar.readings().offset_text


def apply_calendar(axis: Any, guide: Any):
    from .capabilities import matplotlib_axis_provider_capability

    if axis.get_scale() != "linear" or guide.converter is not None or guide.domain_id is not None:
        raise ValueError("calendar requires primary linear axes")
    locator = _CalendarLocator(guide.tick_spec.calendar, matplotlib_axis_provider_capability())
    axis.set_major_locator(locator)
    axis.set_major_formatter(_CalendarFormatter(locator))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())
    axis.offsetText.set_visible(guide.tick_labels_visible)
    locator.readings()


def preflight_calendar(scene, layout_snapshot, output_dpi):
    """Refuse invalid calendar views before allocating the reference figure."""
    from gsp.protocol import TickSpecKind
    from .capabilities import matplotlib_axis_provider_capability

    for guide in scene.axis_guides:
        if guide.tick_spec.kind is not TickSpecKind.CALENDAR_V1:
            continue
        view = next(v for v in scene.views2d if v.id == guide.view_id)
        i = int(guide.dimension.value == "y")
        if (
            layout_snapshot is not None
            or guide.domain_id is not None
            or guide.converter is not None
            or view.constrains_plot_box
            or (view.x_scale, view.y_scale)[i].kind.value != "linear"
        ):
            raise ValueError("calendar requires live primary linear Cartesian axes")
        limits = tuple(map(float, (view.x_range, view.y_range)[i]))
        canvas = scene.canvas_size
        dpi = float(
            output_dpi if output_dpi is not None else canvas.reference_dpi if canvas else 96.0
        )
        pixels = (float(canvas.width), float(canvas.height))[i] if canvas else (640.0, 480.0)[i]
        request = CalendarResolverInputV1(limits, limits, pixels, dpi, 0)
        descriptor = guide.tick_spec.calendar
        missing = calendar_missing_capabilities(
            descriptor, matplotlib_axis_provider_capability(), request
        )
        if missing:
            raise ValueError(f"calendar unsupported: {missing}")
        resolve_calendar_ticks(descriptor, request)
