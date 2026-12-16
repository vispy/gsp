"""Vector marker positions, paint and orientation via Agg."""

import numpy as np
import pytest
from gsp.protocol import MarkerSymbol, MarkerVisual, CoordinateSpace, View2D
from gsp_matplotlib.protocol_renderer import render_marker_visual
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def draw(symbol, angle=0.0, width=0.0):
    figure = Figure(figsize=(2, 2), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    axes.set(xlim=(0, 1), ylim=(0, 1))
    visual = MarkerVisual(
        "symbol",
        np.array([[0.5, 0.5]]),
        symbol,
        np.array([[255, 0, 0, 255]], np.uint8),
        sizes=60.0,
        angle=angle,
        stroke_width=width,
        stroke_color=np.array([0, 0, 0, 255], np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    render_marker_visual(axes, visual, view=View2D("view", "panel", (0.0, 1.0), (0.0, 1.0)))
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


@pytest.mark.parametrize(
    "angle,red,blue", [(0.0, (100, 80), (100, 120)), (np.pi / 2, (120, 100), (80, 100))]
)
def test_rotated_split(angle, red, blue):
    rgba = draw(MarkerSymbol("disc", split="left", alternate_rgba=(0, 0, 255, 255)), angle)
    assert tuple(rgba[red]) == (255, 0, 0, 255)
    assert tuple(rgba[blue]) == (0, 0, 255, 255)
    assert tuple(rgba[100, 135]) == (255, 255, 255, 255)


def test_path_hole():
    outer = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.0, 0.0))
    inner = tuple((y * 0.4, x * 0.4) for x, y in outer)
    rgba = draw(MarkerSymbol("path", outer + inner, (1, 2, 2, 2, 79) * 2))
    assert tuple(rgba[100, 100]) == (255, 255, 255, 255)
    assert tuple(rgba[100, 120]) == (255, 0, 0, 255)


def test_split_diameter_and_open_stroke():
    rgba = draw(MarkerSymbol("disc", split="left", alternate_rgba=(0, 0, 255, 255)), width=5.0)
    assert tuple(rgba[100, 100]) == (0, 0, 0, 255)
    vertices = ((-0.5, 0.5), (0.0, -0.5), (0.5, 0.5))
    line = draw(MarkerSymbol("polyline", vertices, edge_matches_face=True), width=5.0)
    assert tuple(line[100, 100]) == (255, 255, 255, 255)
    area = draw(MarkerSymbol("open_polygon", vertices, edge_matches_face=True), width=5.0)
    assert tuple(area[100, 100]) == (255, 0, 0, 255)
