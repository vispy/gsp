"""GSP-SCENE-025 rotated x tick labels: validation and the xtick anchor rule."""

from dataclasses import replace
import math
from typing import Any

import pytest
from gsp.protocol import AxisDimension, AxisGuide, AxisSide, rotated_tick_label_anchor


def test_x_guides_accept_a_finite_rotation() -> None:
    guide = AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, tick_label_rotation_rad=1)
    assert guide.tick_label_rotation_rad == 1.0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_rotation_must_be_finite(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, tick_label_rotation_rad=value)


def test_y_guides_refuse_rotation() -> None:
    with pytest.raises(ValueError, match="x guides only"):
        AxisGuide("g", "v", AxisDimension.Y, AxisSide.LEFT, tick_label_rotation_rad=0.5)


def test_centering_is_optional_and_needs_rotation() -> None:
    guide = AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, tick_label_rotation_rad=0.5)
    assert not guide.tick_label_rotation_centered
    assert replace(guide, tick_label_rotation_centered=True).tick_label_rotation_centered
    with pytest.raises(ValueError, match="needs rotated"):
        replace(guide, tick_label_rotation_rad=0.0, tick_label_rotation_centered=True)
    invalid: Any = 1
    with pytest.raises(TypeError, match="must be a bool"):
        replace(guide, tick_label_rotation_centered=invalid)


@pytest.mark.parametrize(
    ("degrees", "anchor"),
    [(0, "center"), (45, "right"), (90, "center"), (-30, "left"), (135, "left"), (200, "right")],
)
def test_anchor_follows_matplotlib_xtick_rule(degrees: float, anchor: str) -> None:
    assert rotated_tick_label_anchor(math.radians(degrees)) == anchor


@pytest.mark.parametrize("threshold", [10, 85, 95, 170, 190, 265, 275, 350])
@pytest.mark.parametrize("delta", [-0.01, 0, 0.01])
def test_top_xtick_anchor_mirrors_at_thresholds(threshold: int, delta: float) -> None:
    angle = threshold + delta
    centered = (
        angle <= 10
        or angle >= 350
        or 85 <= angle <= 95
        or 170 <= angle <= 190
        or 265 <= angle <= 275
    )
    expected = (
        "center" if centered else ("left" if 10 < angle < 85 or 190 < angle < 265 else "right")
    )
    assert rotated_tick_label_anchor(math.radians(angle), top=True) == expected
