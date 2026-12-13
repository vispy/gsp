"""GSP-SCENE-025 rotated x tick labels realized with Matplotlib's xtick rotation mode."""

import dataclasses
import math

import matplotlib.pyplot as plt
import pytest
from gsp.protocol import AxisSide
from conformance.view_links_support import shared_x_scene
from gsp.backends import SessionRequest
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


@pytest.mark.parametrize("side", [AxisSide.BOTTOM, AxisSide.TOP])
def test_rotated_x_tick_labels_use_the_xtick_mode(side: AxisSide) -> None:
    assert capability_snapshot().axis_providers[0].supports_tick_label_rotation
    assert capability_snapshot().axis_providers[0].supports_top_tick_label_rotation
    base = shared_x_scene(hide_top_labels=False, linked=False)
    guides = tuple(
        dataclasses.replace(g, side=side, tick_label_rotation_rad=math.radians(45))
        if g.id == "guide:panel:bottom:x"
        else g
        for g in base.axis_guides
    )
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(dataclasses.replace(base, axis_guides=guides))
    try:
        result.figure.canvas.draw()
        labels = [
            t for t in result.axes_for_panel("panel:bottom").get_xticklabels() if t.get_text()
        ]
        assert labels and all(t.get_rotation() == 45.0 for t in labels)
        assert all(t.get_rotation_mode() == "xtick" for t in labels)
        assert all(
            t.get_verticalalignment() == ("bottom" if side is AxisSide.TOP else "top")
            for t in labels
        )
        top = [t for t in result.axes_for_panel("panel:top").get_xticklabels() if t.get_text()]
        assert all(t.get_rotation() == 0.0 for t in top)
    finally:
        plt.close(result.figure)
        session.close()
