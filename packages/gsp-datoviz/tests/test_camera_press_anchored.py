"""Real callback/session regression tests using repository scene fixtures."""

from types import SimpleNamespace
import numpy as np
import pytest
from test_scene_only_view3d import _scene, _view, _assert_native_camera
from test_scene_only_view3d import _open
from test_scene_only_session import _emit, _pointer


@pytest.fixture
def dvz_session():
    with _open() as opened:
        yield opened


PATHS = [
    [(200, 150), (270, 100)],
    [(200, 150), (250, 160), (270, 100)],
    [(200, 150), (120, 80), (300, 230), (270, 100)],
]


def camera_array(c):
    return np.array([c.eye, c.target, c.up])


@pytest.mark.parametrize("moves", PATHS)
@pytest.mark.parametrize("release_only", [False, True])
def test_datoviz_coalesced_endpoint(dvz_session, moves, release_only):
    session = dvz_session
    home = _view()
    renderer = session.render(_scene(home))
    _emit(session.scene_figure(interactive=True))
    session.dispatch_scene_pointer(_pointer("PRESS", *moves[0]))
    for p in moves[1:-1] if release_only else moves[1:]:
        session.dispatch_scene_pointer(_pointer("DRAG", *p))
    session.dispatch_scene_pointer(_pointer("DRAG_STOP", *moves[-1]))
    session.dispatch_scene_pointer(_pointer("RELEASE", *moves[-1]))
    actual = renderer.view3d
    _assert_native_camera(renderer, actual)
    session.dispatch_scene_pointer(None)
    session.dispatch_scene_pointer(_pointer("PRESS", *moves[0]))
    session.dispatch_scene_pointer(_pointer("DRAG", *moves[-1]))
    session.dispatch_scene_pointer(_pointer("RELEASE", *moves[-1]))
    np.testing.assert_allclose(
        camera_array(actual.camera), camera_array(renderer.view3d.camera), atol=1e-12
    )
    assert actual.camera.target == home.camera.target


@pytest.mark.parametrize("stop", ["reset", "wheel", "resize"])
def test_datoviz_interrupt_cancels_drag(dvz_session, stop):
    session = dvz_session
    renderer = session.render(_scene(_view()))
    _emit(session.scene_figure(interactive=True))
    session.dispatch_scene_pointer(_pointer("PRESS", 200, 150))
    session.dispatch_scene_pointer(_pointer("DRAG", 250, 180))
    binding = next(iter(renderer.live_view3d_navigations.values()))
    if stop == "reset":
        session.dispatch_scene_pointer(None)
    elif stop == "wheel":
        session.dispatch_scene_pointer(_pointer("WHEEL", 200, 150, wheel=1))
    else:
        binding.handle_resize_event(SimpleNamespace(window_width=410, window_height=310))
    assert binding._orbit_anchor is None and binding._drag_last_px is None
    before = binding.view3d
    session.dispatch_scene_pointer(_pointer("DRAG", 280, 100))
    assert binding.view3d == before
