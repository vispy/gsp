"""GSP-SCENE-024 box aspect realized with Matplotlib set_box_aspect."""

from dataclasses import replace

import matplotlib.pyplot as plt
import pytest
from conformance.view_links_support import shared_x_scene
from gsp.backends import SessionRequest
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def test_box_aspect_squares_the_plot_box_and_keeps_links() -> None:
    assert capability_snapshot().layout_capability.view2d_box_aspect == "native"
    base = shared_x_scene()
    scene = replace(base, views2d=tuple(replace(v, box_aspect=1.0) for v in base.views2d))
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    try:
        result.figure.canvas.draw()
        for panel in ("panel:top", "panel:bottom"):
            axes = result.axes_for_panel(panel)
            box = axes.get_window_extent()
            assert box.height == pytest.approx(box.width, abs=1.0)
            assert axes.get_box_aspect() == 1.0
        top, bottom = (result.axes_for_panel(p) for p in ("panel:top", "panel:bottom"))
        top.set_xlim(2.0, 3.0)
        assert bottom.get_xlim() == pytest.approx((2.0, 3.0))
    finally:
        plt.close(result.figure)
        session.close()
