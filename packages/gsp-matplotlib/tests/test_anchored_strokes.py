"""Matplotlib pixels of data-anchored screen-space strokes."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from gsp.protocol import CoordinateSpace, SegmentVisual, StrokeCap
from gsp_matplotlib._anchored_strokes import render_anchored_strokes
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _axes() -> tuple[FigureCanvasAgg, Axes]:
    figure = Figure(figsize=(2, 2), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    return FigureCanvasAgg(figure), ax


def _visual(start: Any, end: Any, width: float, cap: StrokeCap = StrokeCap.BUTT) -> SegmentVisual:
    anchor = np.array([[0.5, 0.5]])
    return SegmentVisual(
        "stroke",
        anchor,
        anchor,
        np.array([[0, 0, 0, 255]], dtype=np.uint8),
        width,
        cap=cap,
        coordinate_space=CoordinateSpace.DATA,
        start_offsets_px=np.array([start], dtype=np.float64),
        end_offsets_px=np.array([end], dtype=np.float64),
    )


def _ink(canvas: FigureCanvasAgg) -> npt.NDArray[np.float64]:
    canvas.draw()
    return 1.0 - np.asarray(canvas.buffer_rgba(), dtype=np.float64)[..., 0] / 255.0


@pytest.mark.parametrize(
    ("start", "end", "cap", "box"),
    [
        ((-10, 0), (10, 0), StrokeCap.BUTT, (90, 110, 98, 102)),
        ((0, -10), (0, 10), StrokeCap.BUTT, (98, 102, 90, 110)),
        ((-10, 0), (10, 0), StrokeCap.SQUARE, (88, 112, 98, 102)),
        ((0, 0), (0, 10), StrokeCap.BUTT, (98, 102, 90, 100)),  # One-sided, +y up.
    ],
)
def test_stroke_pixels_and_zoom(
    start: Any, end: Any, cap: StrokeCap, box: tuple[int, int, int, int]
) -> None:
    canvas, ax = _axes()
    visual = _visual(start, end, 4.0, cap)
    render_anchored_strokes(ax, visual, np.asarray(visual.start_positions), ax.transData)
    x0, x1, y0, y1 = box
    expected = np.zeros((200, 200))
    expected[y0:y1, x0:x1] = 1.0
    np.testing.assert_allclose(_ink(canvas), expected, atol=1e-2)
    # Zooming moves the anchor, never the stroke.
    ax.set(xlim=(0.25, 0.75), ylim=(0.4, 0.6))
    np.testing.assert_allclose(_ink(canvas), expected, atol=1e-2)
    ax.set(xlim=(0, 2), ylim=(0, 2))
    np.testing.assert_allclose(_ink(canvas), np.roll(expected, (50, -50), (0, 1)), atol=1e-2)


def test_diagonal_stroke_covers_its_length_times_width() -> None:
    canvas, ax = _axes()
    visual = _visual((-12, -12), (12, 12), 3.0)
    render_anchored_strokes(ax, visual, np.asarray(visual.start_positions), ax.transData)
    ink = _ink(canvas)
    assert ink.sum() == pytest.approx(24 * np.sqrt(2) * 3, rel=0.02)
    assert ink[92:96, 104:108].sum() > 0 and ink[104:108, 104:108].sum() == 0  # Rises to the right.


def test_ordinary_segment_is_not_an_anchored_stroke() -> None:
    _, ax = _axes()
    positions = np.zeros((1, 2))
    visual = SegmentVisual(
        "s", positions, positions, np.array([[0, 0, 0, 255]], dtype=np.uint8), 1.0
    )
    with pytest.raises(ValueError, match="start_offsets_px"):
        render_anchored_strokes(ax, visual, positions, ax.transData)
