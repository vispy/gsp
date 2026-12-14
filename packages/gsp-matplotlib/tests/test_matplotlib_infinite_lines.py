"""Infinite lines: the GSP resolver against Matplotlib's own AxLine, and the axline lowering."""

import itertools
import math

import matplotlib
import numpy as np
import pytest
from matplotlib import transforms as mt
from matplotlib.figure import Figure

from gsp.protocol import (
    CoordinateSpace,
    InfiniteLineSpace,
    InfiniteLineSpec,
    PathVisual,
    StrokeDash,
    infinite_line_segment,
)
from gsp.protocol.infinite_lines import segment_matches
from gsp_matplotlib.protocol_renderer import render_path_visual


def _witness(line):
    t = line.get_transform()
    assert type(t) is mt.CompositeGenericTransform and type(t._a) is mt.CompositeGenericTransform
    inner = t._a._a
    assert type(inner) is mt.BboxTransformTo
    (x0, y0), (x1, y1) = inner._boxout.get_points()
    return (float(x0), float(y0)), (float(x1), float(y1))


VIEWS = [
    ((0.0, 1.0), (0.0, 1.0)),
    ((-10.0, 10.0), (-0.05, 1.05)),
    ((10.0, -10.0), (0.0, 1.0)),
    ((0.0, 1.0), (1.0, 0.0)),
    ((1e6, 1e6 + 3.0), (-2.5, 7.25)),
    ((-3.3, 0.7), (123.456, 789.012)),
    ((-1e-3, 2e-3), (5e4, 5e4 + 1.0)),
    ((2.0, 5.0), (-1.0, -0.5)),
]
SLOPES = (0.0, -0.0, 0.25, -0.25, 0.5, 1e-300, 1e300, math.inf, -math.inf, 3.0, -7.5, 1 / 3)
ANCHORS = ((0.0, 0.5), (0.3, -0.2), (1e6 + 1.0, 0.0), (-2.0, 700.0))
FRACTIONS = ((0.0, 0.0), (0.123, 0.0), (-1.0, 0.5), (0.5, 2.0), (1 / 3, 2 / 3))


def _cases():
    for view, slope, anchor in itertools.product(VIEWS, SLOPES, ANCHORS):
        yield view, InfiniteLineSpec(anchor, slope=slope)
    for view, slope, anchor in itertools.product(VIEWS, SLOPES, FRACTIONS):
        yield view, InfiniteLineSpec(anchor, InfiniteLineSpace.PLOT_FRACTION, slope=slope)
    for view, (a, b) in itertools.product(VIEWS, itertools.permutations(ANCHORS, 2)):
        yield view, InfiniteLineSpec(a, through=b)
    for view, (a, b) in itertools.product(VIEWS, itertools.permutations(FRACTIONS, 2)):
        yield view, InfiniteLineSpec(a, InfiniteLineSpace.PLOT_FRACTION, through=b)


def _ill_conditioned(spec):
    """A PLOT_FRACTION anchor on a view edge with a near-degenerate slope (see segment_matches)."""
    slope = spec.slope if spec.slope is not None else math.nan
    return (
        spec.space is InfiniteLineSpace.PLOT_FRACTION
        and any(v in (0.0, 1.0) for v in spec.anchor)
        and (abs(slope) < 1e-200 or 1e200 < abs(slope) < math.inf)
    )


def test_resolver_matches_matplotlib_axline():
    """Over 1000 finite Matplotlib segments: DATA bit-equal, PLOT_FRACTION within A1 or refused."""
    figure = Figure()
    ax = figure.subplots()
    checked = worst = 0
    refused = []
    for (vx, vy), spec in _cases():
        ax.set_xlim(*vx)
        ax.set_ylim(*vy)
        kwargs = (
            {"transform": ax.transAxes} if spec.space is InfiniteLineSpace.PLOT_FRACTION else {}
        )
        line = ax.axline(spec.anchor, spec.through, slope=spec.slope, **kwargs)
        try:
            witness = _witness(line)
        finally:
            line.remove()
        if not all(map(math.isfinite, (*witness[0], *witness[1]))):
            with pytest.raises(ValueError):
                infinite_line_segment(spec, vx, vy)
            continue
        checked += 1
        _, start, stop = infinite_line_segment(spec, vx, vy)
        if spec.space is InfiniteLineSpace.DATA:
            assert (start, stop) == witness, (vx, vy, spec)
        ok, ratio = segment_matches(spec, vx, vy, witness, (start, stop))
        if not ok:
            # Fails closed (no drawing); only the ill-conditioned edge anchors may.
            assert _ill_conditioned(spec), (vx, vy, spec, witness, start, stop, ratio)
            refused.append(spec)
            continue
        worst = max(worst, ratio)
    assert checked > 1000
    assert worst <= 1
    assert len(refused) <= 4


@pytest.mark.parametrize("space", list(InfiniteLineSpace))
def test_lowering_draws_matplotlib_axline(space):
    figure = Figure(dpi=100)
    ax = figure.subplots()
    ax.set_xlim(-10, 10)
    ax.set_ylim(-0.05, 1.05)
    spec = (
        InfiniteLineSpec((0.0, 0.5), slope=0.25)
        if space is InfiniteLineSpace.DATA
        else InfiniteLineSpec((0.1, 0.0), space, through=(0.9, 1.0))
    )
    _, start, stop = infinite_line_segment(spec, (-10.0, 10.0), (-0.05, 1.05))
    visual = PathVisual(
        "line:inf",
        np.array([start, stop], np.float64),
        (2,),
        np.array([[10, 20, 30, 255]], np.uint8),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
        dash=StrokeDash((6.0, 4.0)),
        infinite_line=spec,
    )
    (line,) = render_path_visual(ax, visual)
    assert type(line) is matplotlib.lines.AxLine
    assert line.get_gid() == "line:inf"
    assert line.get_xy1() == spec.anchor
    assert (line.get_xy2(), line.get_slope()) == (spec.through, spec.slope)
    assert (
        (line.get_transform() is not None)
        and _witness(line) == (start, stop)
        or (
            space is InfiniteLineSpace.PLOT_FRACTION
            and segment_matches(spec, (-10.0, 10.0), (-0.05, 1.05), (start, stop), _witness(line))[
                0
            ]
        )
    )
    assert line.get_linestyle() == "--"
