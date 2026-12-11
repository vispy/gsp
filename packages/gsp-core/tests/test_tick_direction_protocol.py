"""GSP-SCENE-032: AxisGuideStyle.tick_direction."""

import pytest
from gsp.protocol import AxisGuideStyle, TickDirection


def test_ticks_point_outward_by_default():
    assert AxisGuideStyle().tick_direction is TickDirection.OUT


@pytest.mark.parametrize("direction", list(TickDirection))
def test_every_direction_is_a_style_value(direction):
    assert AxisGuideStyle(tick_direction=direction).tick_direction is direction


def test_plain_strings_are_refused():
    with pytest.raises(TypeError, match="TickDirection"):
        AxisGuideStyle(tick_direction="in")
