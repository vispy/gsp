"""GSP-SCENE-032 in the Matplotlib reference: tick_params(direction=...) on both roles."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from gsp.protocol import AxisGuideStyle, TickDirection
from gsp_matplotlib.capabilities import matplotlib_axis_provider_capability
from gsp_matplotlib.guides import _apply_tick_style


@pytest.mark.parametrize("direction", list(TickDirection))
def test_reference_ticks_follow_the_style_direction(direction):
    figure, axes = plt.subplots()
    try:
        axes.minorticks_on()
        _apply_tick_style(axes, "x", AxisGuideStyle(tick_direction=direction))
        assert axes.xaxis.get_major_ticks()[0].get_tickdir() == direction.value
        assert axes.xaxis.get_minor_ticks()[0].get_tickdir() == direction.value
    finally:
        plt.close(figure)


def test_reference_advertises_tick_direction():
    assert matplotlib_axis_provider_capability().supports_tick_direction
