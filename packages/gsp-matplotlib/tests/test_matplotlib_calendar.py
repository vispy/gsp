"""Portable UTC reading regeneration, offsets and bounded semantic queries."""

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import dates
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CalendarTickSpecV1,
    CalendarFormatterV1,
    QueryRequest,
    QueryStatus,
    TickSpec,
    View2D,
)
from gsp_matplotlib.guides import render_axis_guides
from gsp_matplotlib.guide_query import query_axis_guides, QueryGuideEntry


@pytest.mark.parametrize("dimension", ["x", "y"])
@pytest.mark.parametrize("kind", ["date-format", "concise-date", "auto-date"])
def test_regenerates_current_source_readings_and_offsets(dimension, kind):
    ref, actual = Figure(dpi=96), Figure(dpi=96)
    FigureCanvasAgg(ref)
    FigureCanvasAgg(actual)
    source, target = ref.subplots(), actual.subplots()
    axis = getattr(source, dimension + "axis")
    dest = getattr(target, dimension + "axis")
    loc = dates.AutoDateLocator()
    fmt = (
        dates.AutoDateFormatter(loc)
        if kind == "auto-date"
        else dates.ConciseDateFormatter(loc)
        if kind == "concise-date"
        else dates.DateFormatter("%Y-%m-%d")
    )
    axis.set_major_locator(loc)
    axis.set_major_formatter(fmt)
    descriptor = CalendarTickSpecV1(
        formatter=CalendarFormatterV1(
            kind=kind, scaled=tuple(fmt.scaled.items()) if kind == "auto-date" else ()
        )
    )
    view = View2D("view", "panel", x_range=(19723.0, 19724.0), y_range=(19723.0, 19724.0))
    guide = AxisGuide(
        "guide",
        "view",
        AxisDimension(dimension),
        AxisSide.BOTTOM if dimension == "x" else AxisSide.LEFT,
        tick_spec=TickSpec.calendar_spec(descriptor),
    )
    render_axis_guides(target, view, (guide,))
    for lo, hi in ((19723.0, 19724.0), (19723.5, 19723.49), (18263.0, 22286.0)):
        for ax in (source, target):
            getattr(ax, "set_" + dimension + "lim")(lo, hi)
        actual.set_size_inches(7.0, 5.0)
        actual.canvas.draw()
        values = axis.get_majorticklocs()
        np.testing.assert_array_equal(dest.get_majorticklocs(), values)
        assert tuple(dest.get_major_formatter().format_ticks(values)) == tuple(
            fmt.format_ticks(values)
        )
        assert dest.get_offset_text().get_text() == fmt.get_offset()


@pytest.mark.parametrize("side", list(AxisSide))
def test_semantic_calendar_query_uses_drawn_side_and_clips_years(side):
    view = View2D("view", "panel", x_range=(18263.0, 22286.0), y_range=(18263.0, 22286.0))
    horizontal = side in (AxisSide.TOP, AxisSide.BOTTOM)
    guide = AxisGuide(
        "guide",
        "view",
        AxisDimension.X if horizontal else AxisDimension.Y,
        side,
        tick_spec=TickSpec.calendar_spec(CalendarTickSpecV1()),
    )

    def query(value):
        cross = 22286.0 if side in (AxisSide.RIGHT, AxisSide.TOP) else 18263.0
        req = QueryRequest("q", "panel", (value, cross) if horizontal else (cross, value))
        return query_axis_guides(req, view, (QueryGuideEntry(guide),))

    assert query(18262.0).status is QueryStatus.MISS
    result = query(18993.0)
    assert result.hit and result.extension_payload.tick_value == 18993.0
    assert result.extension_payload.text_value == "2022-01-01"
