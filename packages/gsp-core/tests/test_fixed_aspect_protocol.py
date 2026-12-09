"""GSP-SCENE-019 fixed data aspect: View2D validation and the shared resolvers."""

from __future__ import annotations

import math

import pytest

from gsp.protocol import (
    AspectAdjustable,
    AspectPolicy,
    LogicalPixelRect,
    View2D,
    fixed_aspect_box_ratio,
    fixed_aspect_plot_rect,
    fixed_aspect_view_limits,
    zoom_view2d_about,
)

AVAILABLE = LogicalPixelRect(10.0, 20.0, 400.0, 200.0)


def _view(**kwargs: object) -> View2D:
    values: dict[str, object] = {
        "id": "view:a",
        "panel_id": "panel:a",
        "x_range": (0.0, 4.0),
        "y_range": (0.0, 4.0),
        "aspect_policy": AspectPolicy.EQUAL,
    }
    values.update(kwargs)
    return View2D(**values)  # type: ignore[arg-type]


def test_view2d_fixed_aspect_fields_validate_and_coerce() -> None:
    view = _view(aspect_policy="equal", aspect_adjustable="datalim", data_aspect=2)
    assert view.aspect_policy is AspectPolicy.EQUAL
    assert view.aspect_adjustable is AspectAdjustable.DATALIM
    assert view.data_aspect == 2.0 and isinstance(view.data_aspect, float)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="GSP_VIEW2D_ASPECT_UNSUPPORTED"):
            _view(data_aspect=bad)
    with pytest.raises(TypeError):
        _view(data_aspect=True)
    with pytest.raises(ValueError, match="aspect_anchor"):
        _view(aspect_anchor=(1.5, 0.5))
    with pytest.raises(ValueError, match="unknown aspect_adjustable"):
        _view(aspect_adjustable="shrink")
    # AUTO views must not carry fixed-aspect parameters.
    with pytest.raises(ValueError, match="require aspect_policy=EQUAL"):
        View2D("view:b", "panel:a", aspect_adjustable=AspectAdjustable.DATALIM)
    with pytest.raises(ValueError, match="require aspect_policy=EQUAL"):
        View2D("view:b", "panel:a", aspect_anchor=(0.0, 0.5))


def test_box_shrinks_one_dimension_about_the_anchor() -> None:
    view = _view(x_range=(0.0, 4.0), y_range=(4.0, 0.0))  # reversed y keeps |dy|
    assert fixed_aspect_box_ratio(view) == 1.0
    rect = fixed_aspect_plot_rect(view, AVAILABLE)
    assert rect == LogicalPixelRect(110.0, 20.0, 200.0, 200.0)
    left = fixed_aspect_plot_rect(_view(aspect_anchor=(0.0, 0.5)), AVAILABLE)
    assert (left.x, left.width) == (10.0, 200.0)
    tall = fixed_aspect_plot_rect(_view(data_aspect=0.25), AVAILABLE)
    assert tall == LogicalPixelRect(10.0, 70.0, 400.0, 100.0)
    bottom = fixed_aspect_plot_rect(_view(data_aspect=0.25, aspect_anchor=(0.5, 1.0)), AVAILABLE)
    assert bottom.y + bottom.height == AVAILABLE.y + AVAILABLE.height
    # Datalim and auto views keep the available rectangle.
    assert fixed_aspect_plot_rect(_view(aspect_adjustable="datalim"), AVAILABLE) == AVAILABLE
    assert fixed_aspect_plot_rect(View2D("view:c", "panel:a"), AVAILABLE) == AVAILABLE
    with pytest.raises(ValueError):
        fixed_aspect_box_ratio(View2D("view:c", "panel:a"))


def test_datalim_expands_one_axis_about_its_centre_and_keeps_orientation() -> None:
    wide = fixed_aspect_view_limits(_view(aspect_adjustable="datalim"), AVAILABLE)
    assert wide.y_range == (0.0, 4.0)
    assert wide.x_range == pytest.approx((-2.0, 6.0))
    flipped = _view(aspect_adjustable="datalim", x_range=(4.0, 0.0))
    assert fixed_aspect_view_limits(flipped, AVAILABLE).x_range == pytest.approx((6.0, -2.0))
    tall = fixed_aspect_view_limits(
        _view(aspect_adjustable="datalim", x_range=(0.0, 16.0), y_range=(2.0, 0.0)), AVAILABLE
    )
    assert tall.x_range == (0.0, 16.0)
    assert tall.y_range == pytest.approx((5.0, -3.0))
    # A ratio of 2 makes each y unit twice as long as an x unit on screen.
    two = fixed_aspect_view_limits(_view(aspect_adjustable="datalim", data_aspect=2.0), AVAILABLE)
    x_px = AVAILABLE.width / abs(two.x_range[1] - two.x_range[0])
    y_px = AVAILABLE.height / abs(two.y_range[1] - two.y_range[0])
    assert y_px == pytest.approx(2.0 * x_px)
    box = _view()
    assert fixed_aspect_view_limits(box, AVAILABLE) is box


def test_fixed_aspect_zoom_is_uniform_and_pan_keeps_fields() -> None:
    view = _view(aspect_adjustable="datalim", data_aspect=0.5)
    zoomed = zoom_view2d_about(view, AVAILABLE, (210.0, 120.0), 4.0, 1.0)
    assert zoomed.data_aspect == 0.5 and zoomed.aspect_adjustable is AspectAdjustable.DATALIM
    span_x = zoomed.x_range[1] - zoomed.x_range[0]
    span_y = zoomed.y_range[1] - zoomed.y_range[0]
    assert span_x == pytest.approx(2.0) and span_y == pytest.approx(2.0)
    auto = zoom_view2d_about(View2D("view:c", "panel:a"), AVAILABLE, (210.0, 120.0), 4.0, 1.0)
    assert auto.x_range[1] - auto.x_range[0] == pytest.approx(0.5)
