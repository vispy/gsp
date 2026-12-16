"""Scene-only View3D navigation: host pointer events drive the retained native camera.

The scenes, cameras and emitted frames are native and run on the CPU, without an app or view.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from conformance.axes3d_support import axes3d_scene, orbit_view3d
from gsp import Scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY,
    CanvasSize,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    OrthographicProjection3D,
    Panel,
    PanelPlacement,
    View2D,
    View3D,
)
from gsp_datoviz._state import DatovizV04Unavailable
from gsp_datoviz.session import DatovizSession
from test_scene_only_session import SideModule, _emit, _pointer

OPT_IN = "GSP_DATOVIZ_ENABLE_EXPERIMENTAL_VIEW3D_NAV"
LIMITS = ((-3.0, 3.0), (-2.0, 2.0), (-1.0, 1.5))


def _open() -> DatovizSession:
    return DatovizSession.for_scene_only(request=SessionRequest(), dvz_facade=SideModule())


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Iterator[DatovizSession]:
    monkeypatch.setenv(OPT_IN, "1")
    with _open() as opened:
        yield opened


def _view(**kwargs: Any) -> View3D:
    return orbit_view3d(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4, **kwargs)


def _scene(view: View3D, scale: float = 1.0) -> Scene:
    canvas = CanvasSize.reference_px(400, 300).with_requested_device_scale(scale)
    scene: Scene = axes3d_scene(view, canvas_size=canvas)
    return scene


def _drag(session: DatovizSession, start: tuple[float, float], stop: tuple[float, float]) -> None:
    for kind, point in (
        ("PRESS", start),
        ("DRAG_START", start),
        ("DRAG", stop),
        ("DRAG_STOP", stop),
        ("RELEASE", stop),
    ):
        session.dispatch_scene_pointer(_pointer(kind, *point))


def _assert_native_camera(renderer: Any, view: View3D) -> None:
    state = renderer.resolve_retained_view3d_state_snapshot()
    assert state["camera_eye"] == pytest.approx(view.camera.eye, abs=1e-5)
    assert state["camera_up"] == pytest.approx(view.camera.up, abs=1e-5)


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("perspective", [True, False])
def test_arcball_zoom_and_reset_drive_the_retained_camera(
    session: DatovizSession, perspective: bool, scale: float
) -> None:
    assert session.capabilities.supports_view3d_capability(
        VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY
    )
    home = _view(perspective=perspective)
    renderer = session.render(_scene(home, scale))
    figure = session.scene_figure(interactive=True)
    _emit(figure, scale=scale)

    _drag(session, (200.0, 150.0), (260.0, 120.0))
    turned = renderer.view3d
    assert turned is not None and turned.camera.eye != pytest.approx(home.camera.eye)
    assert turned.camera.target == home.camera.target and turned.projection == home.projection
    radius = math.dist(home.camera.eye, home.camera.target)
    assert math.dist(turned.camera.eye, turned.camera.target) == pytest.approx(radius)
    _assert_native_camera(renderer, turned)

    session.dispatch_scene_pointer(_pointer("WHEEL", 200.0, 150.0, wheel=2.0))
    zoomed = renderer.view3d
    assert zoomed is not None
    if perspective:
        distance = math.dist(zoomed.camera.eye, zoomed.camera.target)
        assert distance == pytest.approx(radius / 1.1**2)
    else:
        assert isinstance(home.projection, OrthographicProjection3D)
        assert isinstance(zoomed.projection, OrthographicProjection3D)
        assert zoomed.projection.xlim[1] == pytest.approx(home.projection.xlim[1] / 1.1**2)
    _assert_native_camera(renderer, zoomed)
    assert session.scene_figure(interactive=True) is figure
    assert _emit(figure, scale=scale)["FRAME"] > 0

    session.dispatch_scene_pointer(None)
    reset = renderer.view3d
    assert reset is not None
    assert (reset.camera, reset.projection) == (home.camera, home.projection)
    _assert_native_camera(renderer, home)
    assert (renderer.app, renderer.live_view, renderer.offscreen_view) == (None, None, None)
    session.close()
    assert not renderer.live_view3d_navigations


def test_events_outside_the_plot_leave_the_camera(session: DatovizSession) -> None:
    renderer = session.render(_scene(_view()))
    _emit(session.scene_figure(interactive=True))
    _drag(session, (-20.0, 150.0), (200.0, 150.0))
    session.dispatch_scene_pointer(_pointer("WHEEL", 450.0, 150.0, wheel=1.0))
    assert renderer.view3d == _view()


def test_each_panel_of_a_mixed_figure_navigates_alone(session: DatovizSession) -> None:
    base = _scene(_view(panel_id="panel:left"))
    flat = View2D("view:flat", "panel:right", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
    scene = replace(
        base,
        panels=(Panel("panel:left"), Panel("panel:right")),
        views2d=(flat,),
        panel_layout=ExplicitPanelLayoutV1(
            tuple(
                PanelPlacement(panel, NormalizedRenderTargetRect(x, 0.0, 0.5, 1.0))
                for panel, x in (("panel:left", 0.0), ("panel:right", 0.5))
            )
        ),
    )
    renderer = session.render(scene)
    _emit(session.scene_figure(interactive=True))
    (solid,) = renderer.live_view3d_navigations.values()
    (plane,) = renderer.live_navigations.values()
    home = solid.view3d

    _drag(session, (300.0, 150.0), (280.0, 150.0))
    assert solid.view3d == home and plane.view.x_range[0] > 0.0
    panned = plane.view
    _drag(session, (100.0, 150.0), (130.0, 130.0))
    assert solid.view3d.camera != home.camera and plane.view == panned

    session.dispatch_scene_pointer(None)
    assert solid.view3d.camera == home.camera
    assert plane.view.x_range == pytest.approx(flat.x_range)
    assert _emit(session.scene_figure())["FRAME"] > 0


@pytest.mark.parametrize("value", [None, "0"])
def test_without_the_opt_in_view3d_stays_static(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """The experimental View3D navigation guard applies to scene-only hosts too."""
    if value is None:
        monkeypatch.delenv(OPT_IN, raising=False)
    else:
        monkeypatch.setenv(OPT_IN, value)
    with _open() as session:
        assert not session.capabilities.supports_view3d_capability(
            VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY
        )
        assert OPT_IN in str(session.capabilities.metadata["datoviz_view3d_navigation_diagnostics"])
        renderer = session.render(_scene(_view()))
        assert _emit(session.scene_figure(interactive=True))["FRAME"] > 0
        _drag(session, (200.0, 150.0), (260.0, 120.0))
        session.dispatch_scene_pointer(None)
        assert renderer.view3d == _view() and not renderer.live_view3d_navigations
        with pytest.raises(DatovizV04Unavailable, match=OPT_IN):
            renderer.enable_gsp_view3d_navigation()
