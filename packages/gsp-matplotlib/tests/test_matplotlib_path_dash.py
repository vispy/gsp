"""GSP-VIS-022 / GSP-SCENE-028 realized with Matplotlib's native line styles."""

from __future__ import annotations

import dataclasses

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from conformance.path_dash_support import (
    dashed_guides_scene,
    expected_runs,
    horizontal_dash_scene,
    locate_solid_line,
    on_runs,
    red_ink,
)
from gsp.backends import SessionRequest
from gsp.protocol import PATH_VISUAL_DASH_CAPABILITY, StrokeCap, StrokeDash
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def _ink(scene):
    session = MatplotlibSession(request=SessionRequest())
    try:
        result = session.render(scene)
        result.figure.canvas.draw()
        rgba = np.asarray(result.figure.canvas.buffer_rgba()).astype(float)
        plt.close(result.figure)
    finally:
        session.close()
    return red_ink(rgba)


SOLID = locate_solid_line(_ink(horizontal_dash_scene(None)))


def _assert_matches_reference(row, dash, start=SOLID[1], length=SOLID[2]):
    actual, expected = on_runs(row), expected_runs(dash, start, length, len(row))
    assert len(actual) == len(expected), (actual, expected)
    for (a0, a1), (e0, e1) in zip(actual, expected):
        assert abs(a0 - e0) <= 1 and abs(a1 - e1) <= 1, (actual, expected)


def test_capabilities_cover_paths_grid_and_spines_not_ticks() -> None:
    caps = capability_snapshot()
    assert PATH_VISUAL_DASH_CAPABILITY in caps.view3d_capabilities
    (axis,) = caps.axis_providers
    assert axis.supports_grid_dash and axis.supports_spine_dash
    assert not axis.supports_tick_dash


def test_solid_default_is_one_run() -> None:
    row, start, length = SOLID
    assert len(on_runs(_ink(horizontal_dash_scene(None))[row])) == 1
    assert length > 150  # The viewless NDC line spans most of the subplot box.


@pytest.mark.parametrize(
    "dash",
    [
        StrokeDash((10.0, 5.0)),
        StrokeDash((10.0, 5.0), 12.0),
        StrokeDash((10.0, 5.0), -3.0),
        StrokeDash((7.0, 3.0, 2.0)),
        StrokeDash((3.0, 3.0)),
    ],
)
def test_dash_positions_follow_the_reference_in_logical_pixels(dash: StrokeDash) -> None:
    _assert_matches_reference(_ink(horizontal_dash_scene(dash))[SOLID[0]], dash)


def test_lengths_do_not_follow_the_stroke_width() -> None:
    dash = StrokeDash((10.0, 5.0))
    for width in (3.0, 9.0):
        _assert_matches_reference(_ink(horizontal_dash_scene(dash, width_px=width))[SOLID[0]], dash)


def test_every_subpath_restarts_the_pattern() -> None:
    dash = StrokeDash((10.0, 5.0), 4.0)
    ink = _ink(horizontal_dash_scene(dash, subpaths=2))
    rows = [r for r in range(ink.shape[0]) if ink[r].max() > 0.99]
    first, second = rows[0], rows[-1]
    assert second - first > 6
    assert on_runs(ink[first]) == on_runs(ink[second])
    _assert_matches_reference(ink[first], dash)


def test_round_caps_extend_each_dash_by_half_the_width() -> None:
    dash = StrokeDash((10.0, 10.0))
    butt = on_runs(_ink(horizontal_dash_scene(dash, width_px=4.0))[SOLID[0]])
    round_ = on_runs(_ink(horizontal_dash_scene(dash, width_px=4.0, cap=StrokeCap.ROUND))[SOLID[0]])
    inner = list(zip(butt, round_))[1:-1]
    assert inner and all(r0 <= b0 - 1 and r1 >= b1 + 1 for (b0, b1), (r0, r1) in inner)


def test_guides_take_unscaled_grid_and_spine_dashes() -> None:
    grid, spine = StrokeDash((4.0, 2.0), 1.0), StrokeDash((8.0, 4.0))
    scene = dashed_guides_scene(path_dash=StrokeDash((6.0, 3.0)), grid_dash=grid, spine_dash=spine)
    session = MatplotlibSession(request=SessionRequest())
    try:
        result = session.render(scene)
        axes = result.axes_for_panel("panel:main")
        with matplotlib.rc_context({"lines.scale_dashes": True}):
            result.figure.canvas.draw()
        pt = 72.0 / result.figure.dpi
        for axis in (axes.xaxis, axes.yaxis):
            lines = [tick.gridline for tick in axis.get_major_ticks()]
            assert lines and all(line.get_visible() for line in lines)
            for line in lines:
                offset, pattern = line._dash_pattern  # noqa: SLF001 - resolved pattern
                assert offset == pytest.approx(1.0 * pt)
                assert pattern == pytest.approx([4.0 * pt, 2.0 * pt])
                assert line.get_dash_capstyle() == "butt"
        for side in ("bottom", "left"):
            offset, pattern = axes.spines[side]._dash_pattern  # noqa: SLF001
            assert offset == 0 and pattern == pytest.approx([8.0 * pt, 4.0 * pt])
            assert axes.spines[side].get_capstyle() == "butt"
        (patch,) = [p for p in axes.patches if p.get_gid() == "visual:sine"]
        assert patch._dash_pattern[1] == pytest.approx([6.0 * pt, 3.0 * pt])  # noqa: SLF001
        plt.close(result.figure)
    finally:
        session.close()


def test_solid_guides_stay_solid() -> None:
    session = MatplotlibSession(request=SessionRequest())
    try:
        result = session.render(dashed_guides_scene())
        axes = result.axes_for_panel("panel:main")
        result.figure.canvas.draw()
        assert all(t.gridline.get_linestyle() == "-" for t in axes.xaxis.get_major_ticks())
        assert axes.spines["bottom"].get_linestyle() == "solid"
        plt.close(result.figure)
    finally:
        session.close()


def test_tick_dashes_are_refused_not_drawn_solid() -> None:
    scene = dashed_guides_scene(tick_dash=StrokeDash((2.0, 2.0)))
    session = MatplotlibSession(request=SessionRequest())
    try:
        with pytest.raises(Exception, match="tick_dash"):
            session.render(scene)
    finally:
        plt.close("all")
        session.close()


def test_dash_scene_records_are_unchanged_by_rendering() -> None:
    scene = horizontal_dash_scene(StrokeDash((5.0, 1.0), 2.0))
    before = dataclasses.replace(scene)
    _ink(scene)
    assert scene.visuals[0].dash == before.visuals[0].dash == StrokeDash((5.0, 1.0), 2.0)


def test_legend_line_handles_draw_the_unscaled_dash() -> None:
    from conformance.legend_support import legend_scene
    from gsp.protocol import LegendLocation

    scene = legend_scene(LegendLocation.UPPER_RIGHT)
    (guide,) = scene.legend_guides
    first = guide.entries[0]
    dashed = dataclasses.replace(
        first, handle=dataclasses.replace(first.handle, dash=StrokeDash((6.0, 2.0), 1.0))
    )
    guide = dataclasses.replace(guide, entries=(dashed, *guide.entries[1:]))
    session = MatplotlibSession(request=SessionRequest())
    try:
        result = session.render(dataclasses.replace(scene, legend_guides=(guide,)))
        with matplotlib.rc_context({"lines.scale_dashes": True}):
            result.figure.canvas.draw()
        line = result.axes.get_legend().legend_handles[0]
        pt = 72.0 / result.figure.dpi
        offset, pattern = line._dash_pattern  # noqa: SLF001 - resolved pattern
        assert offset == pytest.approx(1.0 * pt)
        assert pattern == pytest.approx([6.0 * pt, 2.0 * pt])
        assert line.get_dash_capstyle() == "projecting"  # LegendHandle default cap: square.
        plt.close(result.figure)
    finally:
        session.close()
