"""GSP-SCENE-029 View2D axis scales realized with Matplotlib's own scales."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from conformance.view_scale_support import DECADES, log_x_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    VIEW2D_SCALE_LOG_CAPABILITY,
    VIEW2D_SCALE_SYMLOG_CAPABILITY,
    TickSpec,
)
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def test_matplotlib_advertises_log_and_symlog_scales() -> None:
    scales = capability_snapshot().layout_capability.view2d_scales
    assert VIEW2D_SCALE_LOG_CAPABILITY in scales
    assert VIEW2D_SCALE_SYMLOG_CAPABILITY in scales


@pytest.mark.parametrize("base", [10.0, 2.0])
def test_log_x_axis_places_decades_evenly_and_keeps_explicit_ticks(base: float) -> None:
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(log_x_scene(base=base))
    try:
        result.figure.canvas.draw()
        axes = result.axes_for_panel("panel:log")
        assert axes.get_xscale() == "log"
        assert axes.xaxis.get_transform().base == base
        assert tuple(axes.get_xticks()) == pytest.approx(DECADES)
        px = axes.transData.transform(np.stack([DECADES, np.zeros(5)], axis=1))[:, 0]
        assert np.diff(px) == pytest.approx(np.full(4, np.diff(px)[0]), abs=1e-6)
        (panel,) = result.layout_snapshot.panels
        assert panel.x_scale.base == base and panel.y_scale.is_linear
        # The snapshot affine maps scaled x: equal pixels per decade.
        per_decade = panel.data_to_screen_transform[0] * panel.x_scale.forward(10.0)
        assert per_decade == pytest.approx(np.diff(px)[0], rel=1e-6)
    finally:
        plt.close(result.figure)
        session.close()


def _render_log_axes(**kwargs):
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(log_x_scene(**kwargs))
    result.figure.canvas.draw()
    return session, result, result.axes_for_panel("panel:log")


def test_explicit_ticks_on_a_log_axis_draw_no_minor_ticks() -> None:
    # GSP-SCENE-030: only auto-log-v1 defines minor ticks.
    session, result, axes = _render_log_axes()
    try:
        assert len(axes.xaxis.get_minorticklocs()) == 0
    finally:
        plt.close(result.figure)
        session.close()


def test_auto_log_ticks_draw_decades_and_unlabelled_minor_ticks() -> None:
    # GSP-SCENE-030: Matplotlib's own LogLocator result for this axis, labelled 10ⁿ.
    session, result, axes = _render_log_axes(tick_spec=TickSpec.auto_log())
    try:
        assert tuple(axes.get_xticks()) == pytest.approx(DECADES)
        labels = [label.get_text() for label in axes.get_xticklabels()]
        assert labels == ["10⁻²", "10⁻¹", "10⁰", "10¹", "10²"]
        minor = axes.xaxis.get_minorticklocs()
        expected = [s * 10.0**d for d in range(-2, 2) for s in range(2, 10)]
        assert tuple(minor) == pytest.approx(expected)
        assert not any(label.get_text() for label in axes.xaxis.get_minorticklabels())
        assert all(p.supports_auto_log_ticks for p in capability_snapshot().axis_providers)
    finally:
        plt.close(result.figure)
        session.close()
