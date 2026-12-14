"""Stock Agg controls, without claiming native analytical AA equivalence."""

from dataclasses import replace

import numpy as np
import pytest
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    PathCoverage,
    PathPaintOperation,
    PathVisual,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.path import Path
from gsp_matplotlib._path_rectangle import render_path_rectangles


SQUARE = np.array([[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0], [20.0, 20.0]])


def rectangle(count=1, **changes):
    fields = dict(
        id="bars",
        positions=np.tile(SQUARE, (count, 1)),
        path_lengths=(5,) * count,
        colors=np.tile(np.array([[0, 0, 255, 128]], np.uint8), (count, 1)),
        widths=10.0,
        coordinate_space=CoordinateSpace.DATA,
        coverage=PathCoverage.SINGLE_PAINT_RECTANGLE,
        paint_operations=tuple(PathPaintOperation(i, 1, 900 + i) for i in range(count)),
    )
    fields.update(changes)
    return PathVisual(**fields)


def axes(dpi=100):
    fig = Figure(figsize=(1.0, 1.0), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_axis_off()
    return ax


def pixels(ax):
    ax.figure.canvas.draw()
    return np.asarray(ax.figure.canvas.buffer_rgba()).copy()


def test_half_blue_once_and_independent_twice_no_corner_darkening():
    one = axes()
    patches = render_path_rectangles(one, rectangle())
    image = pixels(one)
    assert tuple(image[50, 20]) == (127, 127, 255, 255)
    assert tuple(image[20, 20]) == (127, 127, 255, 255)
    assert tuple(image[50, 50]) == (255, 255, 255, 255)
    assert image[:, :, 0].min() == 127
    assert patches[0].get_facecolor()[3] == 0
    assert patches[0].get_path().codes.tolist() == [Path.MOVETO, 2, 2, 2, Path.CLOSEPOLY]
    two = axes()
    result = render_path_rectangles(two, rectangle(2))
    image = pixels(two)
    assert tuple(image[50, 20]) == (63, 63, 255, 255)
    assert tuple(image[20, 20]) == (63, 63, 255, 255)
    assert tuple(two.patches) == result


@pytest.mark.parametrize("dpi", [100, 200])
def test_width_uses_canvas_conversion_once(dpi):
    ax = axes(dpi)
    (patch,) = render_path_rectangles(ax, rectangle(widths=8.0))
    assert patch.get_linewidth() == pytest.approx(8.0 * 72 / dpi)
    # Width stays eight physical pixels when there is no resolved canvas.
    image = pixels(ax)
    column = round(0.2 * dpi)
    row = dpi // 2
    assert np.count_nonzero(image[row, column - 10 : column + 10, 0] == 127) == 8


def test_resolved_canvas_scale_array_widths_and_alpha():
    ax = axes(200)
    resolved = CanvasSize.host_logical_px(100, 100).resolve(output_dpi=200, device_scale=2)
    ax.figure._gsp_resolved_canvas = resolved
    visual = rectangle(
        2,
        widths=np.array([2.0, 4.0]),
        colors=np.array([[255, 0, 0, 0], [0, 0, 255, 128]], np.uint8),
    )
    patches = render_path_rectangles(ax, visual)
    assert [patch.get_linewidth() for patch in patches] == pytest.approx(
        [resolved.canvas_px_to_points(2.0), resolved.canvas_px_to_points(4.0)]
    )
    assert patches[0].get_edgecolor()[3] == 0
    assert patches[1].get_edgecolor()[3] == pytest.approx(128 / 255)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("start", range(4))
def test_signed_mirrored_narrow_corner_controls(reverse, start):
    corners = np.array([[45.25, 20.25], [47.25, 20.25], [47.25, 80.25], [45.25, 80.25]])
    corners = np.roll(corners[::-1] if reverse else corners, start, axis=0)
    positions = np.vstack([corners, corners[0]])
    ax = axes()
    render_path_rectangles(ax, rectangle(positions=positions, widths=6.0))
    image = pixels(ax)
    assert tuple(image[50, 46]) == (127, 127, 255, 255)  # collapsed inner hole
    assert image[:, :, 0].min() == 127  # all corners remain one paint
    mirror = axes()
    mirror.set_xlim(100, 0)
    render_path_rectangles(mirror, rectangle(positions=positions, widths=6.0))
    reflected = pixels(mirror)
    assert tuple(reflected[50, 54]) == (127, 127, 255, 255)
    assert reflected[:, :, 0].min() == 127


def test_paint_order_and_separate_preceding_face():
    from matplotlib.patches import Rectangle

    ax = axes()
    face = Rectangle((20.0, 20.0), 60.0, 60.0, facecolor=(1.0, 0.0, 0.0, 0.5), edgecolor="none")
    ax.add_patch(face)
    visual = rectangle(2, colors=np.array([[0, 0, 255, 128], [0, 255, 0, 128]], np.uint8))
    patches = render_path_rectangles(ax, visual)
    assert tuple(ax.patches) == (face, *patches)
    image = pixels(ax)
    assert tuple(image[50, 20])[:3] == (63, 159, 95)
    assert tuple(image[50, 50])[:3] == (255, 127, 127)


def test_cleanup_preserves_prior_artists_even_when_add_raises_after_insertion(monkeypatch):
    ax = axes()
    (prior,) = render_path_rectangles(ax, rectangle())
    original = ax.add_patch
    calls = []

    def fail(patch):
        original(patch)
        calls.append(patch)
        if len(calls) == 2:
            raise RuntimeError("failed candidate")

    monkeypatch.setattr(ax, "add_patch", fail)
    with pytest.raises(RuntimeError, match="candidate"):
        render_path_rectangles(ax, rectangle(3))
    assert tuple(ax.patches) == (prior,)
    assert all(patch.axes is None for patch in calls)


@pytest.mark.parametrize(
    "field,value",
    [("coordinate_mapping", object()), ("widths", True), ("positions", SQUARE * [0.0, 1.0])],
)
def test_invalid_profile_has_no_artist_publication(field, value):
    ax = axes()
    visual = rectangle()
    object.__setattr__(visual, field, value)
    with pytest.raises((ValueError, TypeError)):
        render_path_rectangles(ax, visual)
    assert not ax.patches


def test_legacy_is_not_implicitly_upgraded():
    ax = axes()
    legacy = replace(rectangle(), coverage=PathCoverage.LEGACY, paint_operations=())
    with pytest.raises(ValueError, match="explicit"):
        render_path_rectangles(ax, legacy)
    assert not ax.patches


def test_nonlinear_axes_refused_before_artist_creation():
    ax = axes()
    ax.set_xscale("log")
    with pytest.raises(ValueError, match="linear Cartesian"):
        render_path_rectangles(ax, rectangle())
    assert not ax.patches
