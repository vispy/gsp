"""Anchored legends in the Matplotlib adapter."""

from dataclasses import replace

import matplotlib.pyplot as plt
import pytest
from conformance.legend_support import legend_scene
from gsp.backends import SessionRequest
from gsp.protocol import LegendLocation
from gsp_matplotlib.legends import add_legend_guide
from gsp_matplotlib.session import MatplotlibSession


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("dpi", [100, 200])
def test_external_anchor_keeps_the_plot_and_its_padding(dpi) -> None:
    figure, axes = plt.subplots(figsize=(6.4, 4.8), dpi=dpi)
    figure.subplots_adjust(right=0.7)
    before = axes.get_position().bounds
    guide = replace(legend_scene(LegendLocation.UPPER_LEFT).legend_guides[0], anchor=(1.0, 0.0))
    legend = add_legend_guide(axes, guide, 0.72)
    figure.canvas.draw()
    box = legend.get_window_extent()
    pad = guide.layout.border_axes_pad_px * dpi / 100
    assert axes.get_position().bounds == before
    assert box.x0 == pytest.approx(axes.bbox.x1 + pad, abs=0.5)
    assert box.y1 == pytest.approx(axes.bbox.y1 - pad, abs=0.5)
    assert box.x1 <= figure.bbox.width


def test_anchor_y_runs_from_the_top() -> None:
    _, axes = plt.subplots()
    guide = replace(legend_scene(LegendLocation.CENTER).legend_guides[0], anchor=(0.5, 0.25))
    box = add_legend_guide(axes, guide, 0.72).get_window_extent()
    plot = axes.bbox
    assert (box.x0 + box.x1) / 2 == pytest.approx(plot.x0 + plot.width / 2, abs=0.5)
    assert (box.y0 + box.y1) / 2 == pytest.approx(plot.y0 + 0.75 * plot.height, abs=0.5)


def test_external_legend_without_room_is_refused() -> None:
    scene = legend_scene(LegendLocation.UPPER_LEFT)
    guide = replace(scene.legend_guides[0], anchor=(1.0, 0.0))
    with MatplotlibSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="outside the figure"):
            session.render(replace(scene, legend_guides=(guide,)))
