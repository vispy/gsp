"""Infinite lines (Matplotlib AxLine): spec validation, the reference resolver and scene checks."""

import math

import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.protocol import (
    CoordinateSpace,
    InfiniteLineCase,
    InfiniteLineSpace,
    InfiniteLineSpec,
    PathVisual,
    View2D,
    infinite_line_segment,
)
from gsp.protocol.infinite_lines import segment_matches, segment_tolerance
from gsp.protocol.scales import AxisScale, AxisScaleKind


def _path(spec, positions, **kwargs):
    return PathVisual(
        "line:inf",
        np.asarray(positions, np.float64),
        (2,),
        np.array([[0, 0, 0, 255]], np.uint8),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
        infinite_line=spec,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"anchor": (0, 0)}, "exactly one"),
        ({"anchor": (0, 0), "through": (1, 1), "slope": 1.0}, "exactly one"),
        ({"anchor": (0, 0), "through": (0, 0)}, "identical"),
        ({"anchor": (math.nan, 0), "slope": 1.0}, "finite"),
        ({"anchor": (0, 0), "through": (math.inf, 1)}, "finite"),
        ({"anchor": (0, 0), "slope": math.nan}, "NaN"),
    ],
)
def test_spec_refusals(kwargs, message):
    with pytest.raises(ValueError, match=message):
        InfiniteLineSpec(**kwargs)


def test_cases_follow_matplotlib_rule():
    view = ((-10.0, 10.0), (-0.05, 1.05))
    case, start, stop = infinite_line_segment(InfiniteLineSpec((0.0, 0.5), slope=0.0), *view)
    assert case is InfiniteLineCase.HORIZONTAL and start == (-10.0, 0.5) and stop == (10.0, 0.5)
    case, start, stop = infinite_line_segment(InfiniteLineSpec((2.0, 0.5), slope=-math.inf), *view)
    assert case is InfiniteLineCase.VERTICAL and start == (2.0, -0.05) and stop == (2.0, 1.05)
    case, start, stop = infinite_line_segment(InfiniteLineSpec((0.0, 0.5), slope=0.25), *view)
    assert case is InfiniteLineCase.GENERAL
    assert start == (-2.2, -0.05) and stop == (2.2, 1.05)
    # A tiny slope: the outer intersections are infinite, the middle two are finite (A3).
    _, start, stop = infinite_line_segment(InfiniteLineSpec((0.0, 0.5), slope=1e-320), *view)
    assert start[0] == -10.0 and stop[0] == 10.0
    # A line that misses the view is a normal segment outside it.
    _, start, stop = infinite_line_segment(InfiniteLineSpec((0.0, 50.0), slope=1.0), *view)
    assert all(map(math.isfinite, (*start, *stop)))


def test_plot_fraction_through_and_reversed_view():
    spec = InfiniteLineSpec((0.0, 0.0), InfiniteLineSpace.PLOT_FRACTION, through=(1.0, 1.0))
    case, start, stop = infinite_line_segment(spec, (10.0, -10.0), (0.0, 1.0))
    assert case is InfiniteLineCase.GENERAL
    assert {start, stop} == {(10.0, 0.0), (-10.0, 1.0)}


def test_nonfinite_endpoints_refuse():
    with pytest.raises(ValueError, match="not finite"):
        infinite_line_segment(InfiniteLineSpec((0.0, 0.0), slope=0.0), (0.0, math.inf), (0.0, 1.0))


def test_tolerance_and_match():
    data = InfiniteLineSpec((0.0, 0.5), slope=0.25)
    assert segment_tolerance(data, (0, 1), (0, 1), (0, 0.5), (1, 0.75)) == (0.0, 0.0)
    witness = ((-2.2, -0.05), (2.2, 1.05))
    assert segment_matches(data, (-10, 10), (-0.05, 1.05), witness, witness) == (True, 0.0)
    off = ((-2.2 + 1e-15, -0.05), (2.2, 1.05))
    assert not segment_matches(data, (-10, 10), (-0.05, 1.05), witness, off)[0]
    fraction = InfiniteLineSpec((0.123, 0.0), InfiniteLineSpace.PLOT_FRACTION, slope=0.5)
    case, start, stop = infinite_line_segment(fraction, (-3.3, 0.7), (123.456, 789.012))
    vx, vy = (-3.3, 0.7), (123.456, 789.012)
    limits = (vx, vy)
    pts = [list(start), list(stop)]
    e, k = next((e, k) for e in range(2) for k in range(2) if pts[e][k] not in limits[k])
    nudged = [list(p) for p in pts]
    nudged[e][k] = math.nextafter(pts[e][k], math.inf)
    ok, worst = segment_matches(fraction, vx, vy, (start, stop), tuple(map(tuple, nudged)))
    assert ok and 0 < worst <= 1
    # A1(b): a coordinate on a view limit must stay bit-equal.
    e, k = next((e, k) for e in range(2) for k in range(2) if pts[e][k] in limits[k])
    nudged = [list(p) for p in pts]
    nudged[e][k] = math.nextafter(pts[e][k], math.inf)
    assert not segment_matches(fraction, vx, vy, (start, stop), tuple(map(tuple, nudged)))[0]


def test_path_visual_profile():
    spec = InfiniteLineSpec((0.0, 0.5), slope=0.25)
    _path(spec, [[-2.2, -0.05], [2.2, 1.05]])
    with pytest.raises(ValueError, match="two-point DATA"):
        PathVisual(
            "line:inf",
            np.zeros((3, 2)),
            (3,),
            np.array([[0, 0, 0, 255]], np.uint8),
            2.0,
            coordinate_space=CoordinateSpace.DATA,
            infinite_line=spec,
        )
    with pytest.raises(ValueError, match="finite"):
        _path(spec, [[-2.2, math.inf], [2.2, 1.05]])
    with pytest.raises(TypeError):
        _path("spec", [[0, 0], [1, 1]])


def _scene(view, path):
    return single_panel_scene(id="scene:inf", view2d=view, visuals=(path,))


def test_scene_checks_witness_against_view():
    spec = InfiniteLineSpec((0.0, 0.5), slope=0.25)
    view = View2D("view:ref", "panel:main", x_range=(-10.0, 10.0), y_range=(-0.05, 1.05))
    _scene(view, _path(spec, [[-2.2, -0.05], [2.2, 1.05]]))
    with pytest.raises(ValueError, match="does not match its view"):
        _scene(view, _path(spec, [[-2.0, -0.05], [2.2, 1.05]]))


def test_scene_refuses_log_scale():
    spec = InfiniteLineSpec((1.0, 0.5), slope=0.25)
    view = View2D(
        "view:ref",
        "panel:main",
        x_range=(1.0, 10.0),
        y_range=(0.0, 1.0),
        x_scale=AxisScale(AxisScaleKind.LOG),
    )
    with pytest.raises(ValueError, match="linear"):
        _scene(view, _path(spec, [[1.0, 0.5], [3.0, 1.0]]))
