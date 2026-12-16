"""Calendar axis authority, compact geometry and source-epoch query positions."""

from dataclasses import replace
import ctypes
import os

import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisGuide,
    AxisDimension,
    AxisSide,
    CalendarFormatterV1,
    CalendarTickSpecV1,
    CalendarResolverInputV1,
    resolve_calendar_ticks,
    TickSpec,
    CanvasSize,
    PathVisual,
    TextVisual,
    CoordinateSpace,
    QueryRequest,
    QueryPayload,
    QueryStatus,
    View2D,
)
from gsp_datoviz._calendar import calendar_capabilities
from gsp_datoviz.session import DatovizSession


def test_calendar_absent_on_generic_runtime():
    class Wrapper:
        def __getattr__(self, _name):
            return lambda *_args: None

    assert calendar_capabilities(Wrapper()) == {}
    assert calendar_capabilities(object()) == {}


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
@pytest.mark.parametrize("dimension", ["x", "y"])
@pytest.mark.parametrize("kind", ["date-format", "concise-date", "auto-date"])
def test_native_calendar_rebased_readings_and_revisioned_queries(dimension, kind):
    import datoviz as dvz

    if not calendar_capabilities(dvz):
        pytest.skip("native calendar ABI absent")
    if kind == "auto-date":
        if kind not in calendar_capabilities(dvz)["calendar_formatter_kinds"]:
            pytest.skip("native automatic calendar ABI absent")
        descriptor = CalendarTickSpecV1(
            formatter=CalendarFormatterV1(
                kind=kind, scaled=((1.0, "D%d"), (1 / 24, "H%H"), (1 / 1440, "M%M"))
            )
        )
    else:
        descriptor = CalendarTickSpecV1(formatter=CalendarFormatterV1(kind=kind, format="%H:%M"))
    index = int(dimension == "y")
    times = 19723.5 + np.arange(11) * 0.02
    positions = np.column_stack((times, np.arange(11)))
    path = PathVisual(
        "line:utc",
        positions[:, ::-1].copy() if index else positions,
        (11,),
        np.array([[20, 30, 200, 255]], np.uint8),
        6.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    limits = (19723.49, 19723.71)
    ordinary = (-1.0, 11.0)
    view = View2D(
        "view:utc",
        "panel:main",
        x_range=ordinary if index else limits,
        y_range=limits if index else ordinary,
    )
    guide = AxisGuide(
        "guide:utc",
        view.id,
        AxisDimension(dimension),
        AxisSide.LEFT if index else AxisSide.BOTTOM,
        tick_spec=TickSpec.calendar_spec(descriptor),
    )
    other = AxisGuide(
        "guide:ordinary",
        view.id,
        AxisDimension.X if index else AxisDimension.Y,
        AxisSide.BOTTOM if index else AxisSide.LEFT,
    )
    # Date-anchored text shares the path origin, while its display offset stays in pixels.
    anchor = np.array([[19723.55, 8.0]])
    label = TextVisual(
        "label:utc",
        ("UTC",),
        anchor[:, ::-1] if index else anchor,
        CoordinateSpace.DATA,
        offset_px=np.array([[3.0, -4.0]]),
    )
    scene = single_panel_scene(
        id="scene:utc",
        view2d=view,
        visuals=(path, label),
        axis_guides=(guide, other),
        canvas_size=CanvasSize.pixel_exact(640, 480),
    )
    with DatovizSession(request=SessionRequest()) as sess:
        renderer = sess.render(scene)
        pair = (19723.6, 5.0)
        request = QueryRequest(
            "query:utc",
            "panel:main",
            pair[::-1] if index else pair,
            requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE),
        )
        prior = None
        for ranges in (limits, (19723.75, 19723.45)):
            if prior is not None:
                changed = replace(view, **{dimension + "_range": ranges})
                renderer.apply_retained_view2d_navigation(changed)
            assert renderer.capture_png_bytes()
            axis = getattr(renderer.view2d_axis_state, dimension + "_axis")
            current = dvz.DvzCalendarReadings()
            assert dvz.dvz_axis_calendar_readings(axis, ctypes.byref(current)) == 0
            expected = resolve_calendar_ticks(
                descriptor, CalendarResolverInputV1(ranges, limits, 400.0, 96.0, 0)
            )
            assert tuple(current.positions[: current.count]) == expected.values
            assert (
                tuple(current.labels[i].value.decode() for i in range(current.count))
                == expected.labels
            )
            assert current.offset.decode() == expected.offset_text
            if prior is not None:
                assert (
                    sess.query(replace(request, view_snapshot_id=prior.view_snapshot_id)).status
                    is QueryStatus.STALE
                )
            hit = sess.query(request)
            assert hit.hit and hit.hits[0].data_coordinate == hit.data_coordinate
            assert hit.data_coordinate[index] == pytest.approx(pair[0], abs=0.001)
            assert hit.data_coordinate[1 - index] == pytest.approx(pair[1], abs=0.05)
            prior = hit
        committed = renderer.view
        unsupported = replace(committed, **{dimension + "_range": (19723.6, 19723.60000001)})
        with pytest.raises(ValueError):
            renderer.apply_retained_view2d_navigation(unsupported)
        assert renderer.view is committed
        assert sess.query(request).hit


def test_calendar_observer_requires_matching_runtime_and_abi():
    dvz = pytest.importorskip("datoviz")
    if not calendar_capabilities(dvz):
        pytest.skip("native calendar ABI absent")

    seen = []

    class Observer:
        def __init__(self, symbol):
            self.__wrapped__ = symbol
            self.argtypes = symbol.argtypes
            self.restype = symbol.restype

        def __call__(self, *args):
            seen.append(self.__wrapped__)
            return self.__wrapped__(*args)

    class Facade:
        def __getattr__(self, name):
            return getattr(dvz, name)

    proxy = Facade()
    proxy.dvz_calendar_resolve = Observer(dvz.dvz_calendar_resolve)
    assert calendar_capabilities(proxy) == calendar_capabilities(dvz)
    proxy.dvz_calendar_resolve.argtypes = []
    assert calendar_capabilities(proxy) == {}
    proxy.dvz_calendar_resolve = Observer(dvz.dvz_axis_set_calendar)
    assert calendar_capabilities(proxy) == {}
    proxy.dvz_calendar_resolve = Observer(dvz.dvz_calendar_resolve)
    proxy.gsp_probe_runtime = dvz
    assert calendar_capabilities(proxy) == {}
    assert not seen


def test_auto_date_requires_both_probe_regimes(monkeypatch):
    from gsp_datoviz._calendar import _probe_auto_date

    d = pytest.importorskip("datoviz")
    if not hasattr(d, "DVZ_CALENDAR_AUTO_DATE"):
        pytest.skip("native automatic calendar ABI absent")
    assert _probe_auto_date(d)
    original = d.dvz_calendar_resolve
    calls = []

    def corrupt_hour(*args):
        calls.append(True)
        rc = original(*args)
        if len(calls) == 2:
            args[-1]._obj.labels[0].value = b"D"
        return rc

    monkeypatch.setattr(d, "dvz_calendar_resolve", corrupt_hour)
    assert not _probe_auto_date(d)
    assert len(calls) == 2


def test_native_auto_date_literal_budget_and_unselected_entry():
    from gsp_datoviz._calendar import encode
    from gsp_datoviz._state import DatovizV04Unsupported

    d = pytest.importorskip("datoviz")
    if "auto-date" not in calendar_capabilities(d).get("calendar_formatter_kinds", ()):
        pytest.skip("native automatic calendar ABI absent")
    req = CalendarResolverInputV1((0.0, 10.0), (0.0, 10.0), 640.0, 96.0, 0)
    fmt = CalendarFormatterV1(kind="auto-date", scaled=((1e-10, "é" * 63 + "x"), (365.0, "ok")))
    desc = CalendarTickSpecV1(formatter=fmt)
    spec, _ = encode(d, desc, req, 0.0)
    assert all(v.value == b"ok" for v in spec.formats)
    assert not spec.format and not spec.show_offset
    for changed in (
        replace(fmt, default_format="z" * 128),
        replace(fmt, scaled=((1e-10, "é" * 64), (365.0, "ok"))),
    ):
        with pytest.raises(DatovizV04Unsupported, match="127"):
            encode(d, replace(desc, formatter=changed), req, 0.0)
