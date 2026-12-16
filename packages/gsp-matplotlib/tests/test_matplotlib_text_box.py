"""Reference drawing of text boxes compared with Matplotlib's own bbox patches."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, TextVisual
from gsp.protocol.text_box import TextBox
from gsp_matplotlib._text_box import render_text_decoration
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

SIZE = 14.0


def _axes() -> tuple[FigureCanvasAgg, Any]:
    figure = Figure(figsize=(4, 3), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    axes.set(xlim=(0, 10), ylim=(0, 10))
    return canvas, axes


def _pixels(canvas: FigureCanvasAgg) -> np.ndarray:
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].astype(int)


@pytest.mark.parametrize("space", [CoordinateSpace.DATA, CoordinateSpace.AXES])
def test_round_box_matches_matplotlib_and_tracks_its_anchor(space: CoordinateSpace) -> None:
    anchor = np.array([[4.0, 5.0]]) / (1 if space is CoordinateSpace.DATA else 10)
    px = SIZE * 72 / 100
    reference, axes = _axes()
    axes.text(
        *anchor[0],
        "lpeak",
        fontsize=px,
        color="none",
        transform=axes.transData if space is CoordinateSpace.DATA else axes.transAxes,
        bbox=dict(boxstyle="round", facecolor="wheat", edgecolor="none"),
    )
    visual = TextVisual(
        "t",
        ("lpeak",),
        anchor,
        space,
        font_size_px=SIZE,
        box=TextBox((245, 222, 179, 255), pad_px=0.3 * SIZE, radius_px=0.3 * SIZE),
    )
    canvas, axes = _axes()
    render_text_decoration(
        axes,
        visual,
        visual.positions,
        axes.transData if space is CoordinateSpace.DATA else axes.transAxes,
    )
    ours, theirs = _pixels(canvas), _pixels(reference)
    covered = (theirs < 250).any(axis=2)
    assert covered.sum() > 500
    # Only the boundary pixels may differ.
    assert (abs(ours - theirs).max(axis=2) > 40).sum() < 0.12 * covered.sum()

    axes.set_xlim(-1, 9)  # Pan by 40 pixels.
    shift = 40 if space is CoordinateSpace.DATA else 0
    np.testing.assert_allclose(_pixels(canvas), np.roll(ours, shift, axis=1), atol=2)
