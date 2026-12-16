"""Matplotlib Agg pixels of data-anchored screen-space triangles."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from gsp.protocol import PrimitiveTopology, PrimitiveVisual, View2D
from gsp_matplotlib.protocol_renderer import render_primitive_visual
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

VIEW = View2D("view", "panel", (0.0, 1.0), (0.0, 1.0))


def _axes() -> tuple[FigureCanvasAgg, Axes]:
    figure = Figure(figsize=(2, 2), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    return FigureCanvasAgg(figure), ax


def _square(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]


def _draw(ax: Axes, *markers: tuple[Any, Any, Any]) -> None:
    """Draw ``(anchor, offsets, color)`` markers as one visual."""
    visual = PrimitiveVisual(
        "markers",
        PrimitiveTopology.TRIANGLE_LIST,
        np.concatenate([np.tile(np.array([a], float), (len(o), 1)) for a, o, _ in markers]),
        np.concatenate([np.tile(np.array([c], float), (len(o), 1)) for _, o, c in markers]),
        offsets_px=np.concatenate([np.array(o, float) for _, o, _ in markers]),
    )
    (artist,) = render_primitive_visual(ax, visual, view=VIEW)
    assert artist.get_gid() == "markers"


def _pixels(canvas: FigureCanvasAgg) -> npt.NDArray[np.float64]:
    canvas.draw()
    return np.asarray(canvas.buffer_rgba(), dtype=np.float64)[..., :3] / 255.0


def _box(x0: int, x1: int, y0: int, y1: int, size: int = 200) -> npt.NDArray[np.float64]:
    ink = np.zeros((size, size))
    ink[y0:y1, x0:x1] = 1.0
    return ink


@pytest.mark.parametrize("alpha", [1.0, 0.5])  # Translucent shared edges must not blend twice.
def test_pixels_zoom_and_dpi(alpha: float) -> None:
    canvas, ax = _axes()
    _draw(ax, ((0.5, 0.5), _square(-10, 5, 20, 15), (0.0, 0.0, 0.0, alpha)))
    expected = _box(90, 120, 85, 95) * alpha  # +x right, +y up.
    np.testing.assert_allclose(1 - _pixels(canvas)[..., 0], expected, atol=1e-2)
    ax.set(xlim=(0.25, 0.75), ylim=(0.4, 0.6))
    np.testing.assert_allclose(1 - _pixels(canvas)[..., 0], expected, atol=1e-2)
    ax.set(xlim=(0, 2), ylim=(0, 2))
    moved = np.roll(expected, (50, -50), (0, 1))
    np.testing.assert_allclose(1 - _pixels(canvas)[..., 0], moved, atol=1e-2)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    canvas.figure.set_dpi(200)
    doubled = _box(180, 240, 170, 190, 400) * alpha
    np.testing.assert_allclose(1 - _pixels(canvas)[..., 0], doubled, atol=1e-2)


def test_triangles_paint_in_source_order_at_their_own_anchor() -> None:
    canvas, ax = _axes()
    red, blue = (1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)
    square = _square(-5, -5, 5, 5)
    _draw(ax, ((0.5, 0.5), square, red), ((0.5, 0.5), square, blue), ((0.25, 0.75), square, red))
    pixels = _pixels(canvas)
    np.testing.assert_allclose(pixels[100, 100], blue[:3])
    np.testing.assert_allclose(pixels[50, 50], red[:3])


def test_overlapping_translucent_markers_still_blend() -> None:
    canvas, ax = _axes()
    gray = (0.0, 0.0, 0.0, 0.5)
    square = _square(-10, -10, 10, 10)
    _draw(ax, ((0.5, 0.5), square, gray), ((0.55, 0.5), square, gray))
    ink = 1 - _pixels(canvas)[100, :, 0]
    np.testing.assert_allclose(ink[[95, 105, 115]], [0.5, 0.75, 0.5], atol=1e-2)


def test_arbitrary_triangle_covers_its_area_and_not_the_data_limits() -> None:
    canvas, ax = _axes()
    limits = ax.dataLim.frozen().get_points()
    _draw(ax, ((0.5, 0.5), [(-30, -20), (40, -10), (5, 35)], (0.0, 0.0, 0.0, 1.0)))
    ink = 1 - _pixels(canvas)[..., 0]
    # Compare against a literal triangle with the same Agg edge inclusion rule.
    from matplotlib.patches import Polygon
    from matplotlib.transforms import IdentityTransform

    reference, axes = _axes()
    axes.add_patch(
        Polygon(
            [(70, 80), (140, 90), (105, 135)],
            transform=IdentityTransform(),
            facecolor="black",
            edgecolor="none",
            antialiased=False,
        )
    )
    np.testing.assert_array_equal(ink, 1 - _pixels(reference)[..., 0])
    np.testing.assert_array_equal(ax.dataLim.get_points(), limits)
