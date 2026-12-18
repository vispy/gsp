"""Press-anchored camera gestures through actual Matplotlib callbacks."""

from types import SimpleNamespace
import numpy as np
import pytest
import gsp
from matplotlib.backend_bases import ResizeEvent
from test_direct_mouse_navigation import scene3d, event

PATHS = [
    [(200, 150), (270, 100)],
    [(200, 150), (250, 160), (270, 100)],
    [(200, 150), (120, 80), (300, 230), (270, 100)],
]


def camera_array(c):
    return np.array([c.eye, c.target, c.up])


@pytest.mark.parametrize("moves", PATHS)
@pytest.mark.parametrize("release_only", [False, True])
def test_mpl_coalesced_endpoint(moves, release_only):
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene3d())
        binding = session._view3d_bindings[result.axes]
        box = result.axes.bbox
        origin = np.array([box.x0 + box.width / 2, box.y0 + box.height / 2])
        points = [origin + np.array(p) - np.array(moves[0]) for p in moves]
        event(result, "button_press_event", points[0], button=1)
        for p in points[1:-1] if release_only else points[1:]:
            event(result, "motion_notify_event", p, button=1)
        event(result, "button_release_event", points[-1], button=1)
        actual = binding.view.camera
        event(result, "button_press_event", points[0], button=1, dblclick=True)
        event(result, "button_press_event", points[0], button=1)
        event(result, "motion_notify_event", points[-1], button=1)
        event(result, "button_release_event", points[-1], button=1)
        np.testing.assert_allclose(
            camera_array(actual), camera_array(binding.view.camera), atol=1e-12
        )
        assert binding._orbit_anchor is None


@pytest.mark.parametrize("stop", ["reset", "wheel", "resize"])
def test_mpl_interrupt_cancels_drag(stop):
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene3d())
        binding = session._view3d_bindings[result.axes]
        center = result.axes.bbox.get_points().mean(axis=0)
        event(result, "button_press_event", center, button=1)
        event(result, "motion_notify_event", center + (20, 10), button=1)
        if stop == "reset":
            event(result, "button_press_event", center, button=1, dblclick=True)
        elif stop == "wheel":
            event(result, "scroll_event", center, button="up", step=1)
        else:
            result.figure.set_size_inches(result.figure.get_size_inches() * 1.1)
            result.figure.canvas.callbacks.process(
                "resize_event", ResizeEvent("resize_event", result.figure.canvas)
            )
        assert binding._drag is None and binding._orbit_anchor is None
        before = binding.view
        event(result, "motion_notify_event", center + (40, 20), button=1)
        assert binding.view == before


def test_mpl_release_without_coordinates_cancels_drag():
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene3d())
        binding = session._view3d_bindings[result.axes]
        center = result.axes.bbox.get_points().mean(axis=0)
        event(result, "button_press_event", center, button=1)
        binding._release(SimpleNamespace(x=None, y=None))
        assert binding._drag is None and binding._orbit_anchor is None
