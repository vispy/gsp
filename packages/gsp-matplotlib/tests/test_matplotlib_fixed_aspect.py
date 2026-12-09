"""GSP-SCENE-019 fixed data aspect realized by Matplotlib's aspect machinery."""

import matplotlib.pyplot as plt
import pytest
from conformance.fixed_aspect_support import fixed_aspect_scene
from gsp.backends import SessionRequest
from gsp.protocol import AspectAdjustable
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def _render(scene):
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    result.figure.canvas.draw()
    return session, result


def _scale(result):
    """Screen pixels per data unit along x and y."""
    axes = result.axes
    (x0, x1), (y0, y1) = axes.get_xlim(), axes.get_ylim()
    return axes.bbox.width / abs(x1 - x0), axes.bbox.height / abs(y1 - y0)


def test_capability_is_native() -> None:
    assert capability_snapshot().layout_capability.view2d_fixed_aspect == "native"


@pytest.mark.parametrize("data_aspect", [1.0, 2.0])
def test_box_shrinks_and_centres_the_plot_rect(data_aspect: float) -> None:
    session, result = _render(fixed_aspect_scene(data_aspect=data_aspect))
    try:
        axes = result.axes
        sx, sy = _scale(result)
        assert sy == pytest.approx(data_aspect * sx, rel=1e-3)
        assert axes.get_xlim() == (-3.0, 3.0) and axes.get_ylim() == (-3.0, 3.0)
        original, active = axes.get_position(original=True), axes.get_position()
        assert active.width < original.width - 1e-3 or active.height < original.height - 1e-3
        assert (active.x0 + active.x1) / 2 == pytest.approx((original.x0 + original.x1) / 2)
        assert (active.y0 + active.y1) / 2 == pytest.approx((original.y0 + original.y1) / 2)
        plot = result.layout_snapshot.only_panel().plot_rect_px
        assert plot.width == pytest.approx(plot.height / data_aspect, abs=1.0)
    finally:
        plt.close("all")
        session.close()


def test_box_anchor_places_the_shrunk_plot() -> None:
    session, result = _render(fixed_aspect_scene(anchor=(0.0, 0.5)))
    try:
        original, active = result.axes.get_position(original=True), result.axes.get_position()
        assert active.x0 == pytest.approx(original.x0)
        assert active.x1 < original.x1 - 1e-3
    finally:
        plt.close("all")
        session.close()


def test_datalim_expands_limits_and_keeps_the_box() -> None:
    session, result = _render(fixed_aspect_scene(AspectAdjustable.DATALIM))
    try:
        axes = result.axes
        sx, sy = _scale(result)
        assert sy == pytest.approx(sx, rel=1e-3)
        (x0, x1), (y0, y1) = axes.get_xlim(), axes.get_ylim()
        assert (y0, y1) == (-3.0, 3.0) and x0 < -3.0 and x1 > 3.0
        assert x0 == pytest.approx(-x1)
        assert axes.get_position(original=True).bounds == pytest.approx(axes.get_position().bounds)
        # Live state starts from the effective limits, not the requested ones.
        binding = session._view2d_bindings[axes]
        assert binding.view.x_range == pytest.approx((x0, x1))
    finally:
        plt.close("all")
        session.close()
