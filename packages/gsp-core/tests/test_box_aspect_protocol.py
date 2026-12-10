"""GSP-SCENE-024 View2D.box_aspect validation and plot-box resolution."""

import pytest
from gsp.protocol import (
    AspectAdjustable,
    AspectPolicy,
    LayoutCapability,
    LogicalPixelRect,
    View2D,
    fixed_aspect_plot_rect,
    fixed_aspect_view_limits,
    plot_box_ratio,
)


def test_box_aspect_fixes_the_plot_ratio_independently_of_limits() -> None:
    view = View2D("v", "p", x_range=(300.0, 400.0), y_range=(0.0, 1.0), box_aspect=1.0)
    assert view.constrains_plot_box and not view.fixed_aspect
    assert plot_box_ratio(view) == 1.0
    plot = fixed_aspect_plot_rect(view, LogicalPixelRect(10.0, 20.0, 400.0, 200.0))
    assert plot == LogicalPixelRect(110.0, 20.0, 200.0, 200.0)
    assert LayoutCapability().view2d_box_aspect == "unsupported"


def test_box_aspect_uses_the_anchor_and_combines_with_datalim() -> None:
    view = View2D(
        "v",
        "p",
        x_range=(0.0, 10.0),
        y_range=(0.0, 6.0),
        aspect_policy=AspectPolicy.EQUAL,
        aspect_adjustable=AspectAdjustable.DATALIM,
        box_aspect=0.5,
    )
    plot = fixed_aspect_plot_rect(view, LogicalPixelRect(0.0, 0.0, 400.0, 400.0))
    assert (plot.width, plot.height) == (400.0, 200.0)
    shown = fixed_aspect_view_limits(view, plot)
    # Equal data units per pixel on both axes, never shrinking either requested range.
    x0, x1 = shown.x_range
    y0, y1 = shown.y_range
    assert (x1 - x0) / plot.width == pytest.approx((y1 - y0) / plot.height)
    assert x1 - x0 >= 10.0 and y1 - y0 >= 6.0
    anchored = View2D("w", "p", box_aspect=1.0, aspect_anchor=(0.0, 1.0))
    plot = fixed_aspect_plot_rect(anchored, LogicalPixelRect(0.0, 0.0, 300.0, 100.0))
    assert plot == LogicalPixelRect(0.0, 0.0, 100.0, 100.0)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_box_aspect_must_be_finite_and_positive(value: float) -> None:
    with pytest.raises(ValueError, match="box_aspect"):
        View2D("v", "p", box_aspect=value)


def test_box_aspect_refuses_a_box_adjustable_data_aspect() -> None:
    with pytest.raises(ValueError, match="DATALIM"):
        View2D("v", "p", aspect_policy=AspectPolicy.EQUAL, box_aspect=1.0)
    with pytest.raises(TypeError):
        View2D("v", "p", box_aspect=True)  # type: ignore[arg-type]
