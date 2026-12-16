"""Scene-only sessions: retained scenes for an external frame emitter, without an app or view.

These tests build real native scenes and emit real DRP2 frames on the CPU. ``SideModule``
stands for a WASM side module: the scene C API without any desktop symbol.
"""

from __future__ import annotations

import ctypes
import re
from collections.abc import Iterator
from dataclasses import replace
from threading import Thread
from typing import Any

import numpy as np
import pytest
from conformance.fixed_aspect_support import fixed_aspect_scene
from conformance.legend_support import legend_scene
from conformance.p038_support import resolved_single_panel_fixture, single_panel_scene
from conformance.view_links_support import shared_x_scene
from gsp import Scene
from gsp.backends import SessionRequest
from gsp.color_updates import COLOR_SCENE_UPDATE_CAPABILITY
from gsp.protocol import (
    PANEL_MSAA_CAPABILITY,
    SURFACE_QUAD_CAPABILITY,
    AspectAdjustable,
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    LogicalPixelRect,
    NormalizedRenderTargetRect,
    PanelPlacement,
    PixelOrigin,
    PointVisual,
    QueryCoordinateSpace,
    QueryRequest,
    QueryStatus,
    RenderTarget,
    View2D,
)
from gsp_datoviz._state import DatovizV04Unavailable, DatovizV04Unsupported
from gsp_datoviz.native_api import SceneOnlyFacade
from gsp_datoviz.session import DatovizSession
from test_datoviz_aligned_grid import _grid, _scene as aligned_scene

datoviz = pytest.importorskip("datoviz")

_DESKTOP = re.compile(r"dvz_(app|view|canvas|gui|window)(_|$)")


class SideModule:
    """The real native scene API with every desktop symbol absent."""

    def __init__(self, *missing: str) -> None:
        self.missing = missing

    def __getattr__(self, name: str) -> Any:
        if _DESKTOP.match(name) or name in self.missing:
            raise AttributeError(name)
        return getattr(datoviz, name)

    def __dir__(self) -> list[str]:
        return [n for n in dir(datoviz) if not _DESKTOP.match(n) and n not in self.missing]


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Iterator[DatovizSession]:
    def refuse() -> None:
        raise AssertionError("a scene-only session must not import the desktop runtime")

    for module in ("session", "protocol_renderer", "native_api"):
        monkeypatch.setattr(f"gsp_datoviz.{module}.import_datoviz_v04", refuse)
    with DatovizSession.for_scene_only(request=SessionRequest(), dvz_facade=SideModule()) as opened:
        yield opened


def _points(scale: float = 1.0) -> Scene:
    view = View2D("view:p", "panel:main", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
    return single_panel_scene(
        id="scene:points",
        view2d=view,
        canvas_size=CanvasSize.reference_px(400, 300).with_requested_device_scale(scale),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ),
        visuals=(
            PointVisual(
                "visual:p",
                np.array([[2.0, 0.5], [8.0, 0.25]], np.float32),
                np.array([[255, 0, 0, 255], [0, 0, 255, 255]], np.uint8),
                np.array([8.0, 8.0], np.float32),
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
    )


def _figure_size(figure: Any) -> tuple[int, int]:
    width, height = ctypes.c_uint32(), ctypes.c_uint32()
    datoviz.dvz_figure_size(figure, ctypes.byref(width), ctypes.byref(height))
    return width.value, height.value


def _emit(figure: Any, *, scale: float = 1.0) -> dict[str, int]:
    """Emit one frame as an external host does; return the byte size of each packet."""
    width, height = _figure_size(figure)
    caps = datoviz.dvz_capability_snapshot()
    caps.supports_color_blending = True
    config = datoviz.dvz_frame_plan_emit_config()
    config.target_width, config.target_height = round(width * scale), round(height * scale)
    config.device_scale_x = config.device_scale_y = scale
    artifact = datoviz.dvz_figure_emit_frame(figure, ctypes.byref(caps), None, ctypes.byref(config))
    assert artifact, "native frame emission failed"
    try:
        sizes = {}
        for kind in ("SETUP", "UPDATE", "FRAME"):
            packet, arena = ctypes.c_void_p(), ctypes.c_void_p()
            size, arena_size = ctypes.c_uint64(), ctypes.c_uint64()
            assert datoviz.dvz_scene_frame_artifact_get_packet(
                artifact,
                getattr(datoviz, f"DVZ_DRP2_PACKET_{kind}"),
                ctypes.byref(packet),
                ctypes.byref(size),
                ctypes.byref(arena),
                ctypes.byref(arena_size),
            )
            sizes[kind] = size.value + arena_size.value
        return sizes
    finally:
        datoviz.dvz_scene_frame_artifact_destroy(artifact)


def _pointer(
    kind: str, x: float, y: float, *, size: tuple[int, int] = (400, 300), wheel: float = 0.0
) -> Any:
    event = datoviz.DvzPointerEvent()
    event.type = int(getattr(datoviz, f"DVZ_POINTER_EVENT_{kind}"))
    event.pos[0], event.pos[1] = x, y
    event.window_size[0], event.window_size[1] = size
    event.button = int(datoviz.DVZ_POINTER_BUTTON_LEFT)
    if kind == "WHEEL":
        event.content.w.dir[1] = wheel
    return event


def _drag(
    navigation: Any, start: tuple[float, float], stop: tuple[float, float], **kw: Any
) -> None:
    for kind, point in (
        ("PRESS", start),
        ("DRAG_START", start),
        ("DRAG", stop),
        ("DRAG_STOP", stop),
        ("RELEASE", stop),
    ):
        navigation.handle_pointer_event(None, _pointer(kind, *point, **kw), None)


def test_render_emits_external_frames_without_an_app(session: DatovizSession) -> None:
    with pytest.raises(RuntimeError, match="requires a rendered scene"):
        session.scene_figure()
    renderer = session.render(_points())
    figure = session.scene_figure()
    assert figure is renderer.figure
    assert session.scene_figure(scene_id="scene:points") is figure
    first = _emit(figure)
    assert first["SETUP"] > 0 and first["FRAME"] > 0
    assert (renderer.app, renderer.live_view, renderer.offscreen_view) == (None, None, None)


def test_first_host_frame_owns_all_uploads(session: DatovizSession) -> None:
    """The adapter emits no hidden frame: that would take uploads the host never receives."""
    session.render(_points())
    first, second = (_emit(session.scene_figure()) for _ in range(2))
    assert first["SETUP"] + first["UPDATE"] > second["SETUP"] + second["UPDATE"]


def test_latest_render_is_the_active_figure(session: DatovizSession) -> None:
    scene = _points()
    session.render(scene)
    old = session.scene_figure()
    other = session.render(replace(scene, id="scene:other"))
    assert session.scene_figure() is other.figure
    assert session.scene_figure(scene_id=scene.id) is old
    again = session.render(scene)
    assert session.scene_figure() is again.figure is not old


def test_close_releases_the_figure(session: DatovizSession) -> None:
    renderer = session.render(_points())
    session.close()
    session.close()
    assert renderer._closed
    with pytest.raises(RuntimeError, match="session is closed"):
        session.scene_figure()


def test_scene_figure_requires_the_owner_thread(session: DatovizSession) -> None:
    session.render(_points())
    errors: list[str] = []

    def work() -> None:
        try:
            session.scene_figure()
        except RuntimeError as error:
            errors.append(str(error))

    thread = Thread(target=work)
    thread.start()
    thread.join()
    assert len(errors) == 1 and "owner thread" in errors[0]


def test_retained_update_keeps_the_figure(session: DatovizSession) -> None:
    scene = _points()
    session.render(scene)
    figure = session.scene_figure()
    _emit(figure)
    idle = _emit(figure)
    (point,) = scene.visuals
    assert isinstance(point, PointVisual)
    moved = replace(point, positions=point.positions + np.float32(0.1))
    session.update_scene_2d(replace(scene, visuals=(moved,)), expected_revision=0)
    assert session.scene_figure() is figure
    assert _emit(figure)["UPDATE"] > idle["UPDATE"]


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_figure_is_logical_and_legends_need_no_hidden_frame(
    session: DatovizSession, scale: float
) -> None:
    canvas = CanvasSize.reference_px(640, 480).with_requested_device_scale(scale)
    renderer = session.render(replace(legend_scene(), canvas_size=canvas))
    assert _figure_size(session.scene_figure()) == (640, 480)
    assert (renderer.width, renderer.height) == (round(640 * scale), round(480 * scale))
    assert set(renderer.legend_handles) == {"guide:legend"}
    assert _emit(session.scene_figure(), scale=scale)["FRAME"] > 0


def test_aligned_grid_renders_but_its_legends_stay_refused(session: DatovizSession) -> None:
    session.render(aligned_scene(_grid()))
    assert _emit(session.scene_figure())["FRAME"] > 0
    with pytest.raises(
        DatovizV04Unsupported, match="legends in aligned grids require offscreen layout"
    ):
        session.render(replace(aligned_scene(_grid(), legend=True), id="scene:legend"))
    assert session.scene_figure() is session._scene_renderers["scene:aligned"][1].figure


def test_navigation_pans_and_zooms_from_host_events(session: DatovizSession) -> None:
    renderer = session.render(_points(scale=2.0))
    _emit(session.scene_figure(interactive=True), scale=2.0)
    (navigation,) = renderer.live_navigations.values()
    _drag(navigation, (200.0, 150.0), (150.0, 150.0))
    (panned,) = session.view2d_snapshot()
    assert panned.x_range[0] > 0.5 and panned.y_range == pytest.approx((0.0, 1.0))
    assert panned.x_range[1] - panned.x_range[0] == pytest.approx(10.0)
    session.dispatch_scene_pointer(_pointer("WHEEL", 200.0, 150.0, wheel=1.0))
    (zoomed,) = session.view2d_snapshot()
    assert zoomed.x_range[1] - zoomed.x_range[0] < 10.0
    session.dispatch_scene_pointer(None)
    assert session.view2d_snapshot()[0].x_range == pytest.approx((0.0, 10.0))
    assert _emit(session.scene_figure(), scale=2.0)["FRAME"] > 0
    assert renderer.app is None and renderer.live_view is None
    session.close()
    assert not renderer.live_navigations


def test_navigation_follows_a_host_resize(session: DatovizSession) -> None:
    renderer = session.render(_points())
    navigation = renderer.enable_gsp_view2d_navigation()
    _emit(session.scene_figure())
    before = navigation.panel_rect
    datoviz.dvz_figure_resize(session.scene_figure(), 800, 300)
    assert _figure_size(session.scene_figure()) == (800, 300)
    resize = datoviz.DvzInputResizeEvent()
    resize.window_width, resize.window_height = 800, 300
    resize.framebuffer_width, resize.framebuffer_height = 800, 300
    navigation.handle_resize_event(resize)
    _emit(session.scene_figure())
    assert navigation.panel_rect.width == pytest.approx(before.width + 400.0, abs=40.0)
    _drag(navigation, (400.0, 150.0), (300.0, 150.0), size=(800, 300))
    assert session.view2d_snapshot()[0].x_range[0] > 0.5


def test_navigation_moves_linked_views(session: DatovizSession) -> None:
    scene = shared_x_scene()
    renderer = session.render(scene)
    navigations = [renderer.enable_gsp_view2d_navigation(view) for view in scene.views2d]
    _emit(session.scene_figure())
    rect = navigations[0].panel_rect
    width, height = _figure_size(session.scene_figure())
    x, y = rect.x + rect.width / 2, height - (rect.y + rect.height / 2)
    _drag(navigations[0], (x, y), (x - 40.0, y), size=(width, height))
    top, bottom = session.view2d_snapshot()
    assert top.x_range != scene.views2d[0].x_range
    assert bottom.x_range == pytest.approx(top.x_range)
    assert navigations[1].view == bottom


def test_navigation_starts_from_the_drawn_fixed_aspect_view(session: DatovizSession) -> None:
    scene = fixed_aspect_scene(AspectAdjustable.DATALIM)
    (view,) = scene.views2d
    renderer = session.render(scene)
    navigation = renderer.enable_gsp_view2d_navigation(view)
    assert navigation.view == renderer.fixed_aspect_views[view.id] != view


@pytest.mark.parametrize("operation", ["capture", "show", "process_events", "run"])
def test_desktop_session_operations_are_refused(session: DatovizSession, operation: str) -> None:
    session.render(_points())
    with pytest.raises(DatovizV04Unsupported, match=rf"datoviz_scene_only: {operation}\(\)"):
        getattr(session, operation)()
    assert _emit(session.scene_figure())["FRAME"] > 0  # the scene is untouched


def test_desktop_render_targets_are_refused_before_building(
    session: DatovizSession, tmp_path: Any
) -> None:
    with pytest.raises(DatovizV04Unsupported, match=r"render\(target=...\)"):
        session.render(_points(), target=tmp_path / "frame.png")
    with pytest.raises(DatovizV04Unsupported, match=r"display\(\)"):
        session.display(_points())
    assert not session._renderers and not list(tmp_path.iterdir())


def test_desktop_renderer_operations_are_refused(
    session: DatovizSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GSP_TEST", "True")  # show() must not silently succeed in test mode
    renderer = session.render(_points())
    for name in (
        "show",
        "capture_png_bytes",
        "enable_native_panzoom",
        "enable_native_view3d_arcball",
        "enable_gsp_view3d_navigation",
        "_ensure_live_view",
        "_ensure_offscreen_view",
    ):
        with pytest.raises(DatovizV04Unsupported, match="datoviz_scene_only"):
            getattr(renderer, name)()


def test_item_queries_report_unsupported(session: DatovizSession) -> None:
    session.render(_points())
    result = session.query(
        QueryRequest(
            "query:p",
            "panel:main",
            coordinate=(200.0, 150.0),
            coordinate_space=QueryCoordinateSpace.PANEL,
        )
    )
    assert result.status is QueryStatus.UNSUPPORTED
    assert "datoviz_scene_only" in (result.diagnostic or "")


def test_capabilities_omit_view_backed_features_only(session: DatovizSession) -> None:
    desktop = DatovizSession.for_scene_only(request=SessionRequest(), dvz_facade=datoviz)
    # Hiding desktop symbols of a full facade gives the same answer as lacking them.
    assert desktop.capabilities.extensions == session.capabilities.extensions
    extensions = set(session.capabilities.extensions)
    assert not extensions & {
        PANEL_MSAA_CAPABILITY,
        SURFACE_QUAD_CAPABILITY,
        COLOR_SCENE_UPDATE_CAPABILITY,
    }
    assert "panel-query" not in session.capabilities.query_modes
    desktop.close()


@pytest.mark.parametrize("scale", [1.0, 1.25])
def test_consumed_layout_geometry_is_checked_without_a_view(
    session: DatovizSession, scale: float
) -> None:
    target = RenderTarget(480, 360, scale, pixel_origin=PixelOrigin.TOP_LEFT)
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:axes",
        render_target=target,
        panel_rect_px=LogicalPixelRect(0, 0, 480, 360),
        plot_rect_px=LogicalPixelRect(60, 30, 390, 280),
        view_id="view:p",
    )
    scene = replace(
        _points(),
        canvas_size=None,
        panel_layout=ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0, 0, 1, 1)),)
        ),
    )
    renderer = session.render(scene, layout_snapshot=layout)
    assert renderer.authoritative_layout_snapshot() is not None
    assert _emit(session.scene_figure(), scale=scale)["FRAME"] > 0


def test_incomplete_scene_facade_is_refused() -> None:
    with pytest.raises(DatovizV04Unavailable, match="dvz_panel_set_domain"):
        DatovizSession.for_scene_only(
            request=SessionRequest(), dvz_facade=SideModule("dvz_panel_set_domain")
        )


def test_facade_hides_desktop_symbols_only() -> None:
    facade = SceneOnlyFacade(datoviz)
    for name in ("dvz_app", "dvz_view_window", "dvz_canvas_capture_rgba_into", "dvz_gui_begin"):
        assert not hasattr(facade, name) and name not in dir(facade)
    assert facade.dvz_guide_line is datoviz.dvz_guide_line
    assert facade.dvz_figure_emit_frame is datoviz.dvz_figure_emit_frame
    with pytest.raises(AttributeError, match="scene-only"):
        facade.dvz_app


def test_ordinary_sessions_keep_the_desktop_contract() -> None:
    with DatovizSession(request=SessionRequest(), dvz_facade=datoviz) as ordinary:
        renderer = ordinary.render(_points(scale=2.0))
        assert ordinary._dvz is datoviz
        assert _figure_size(renderer.figure) == (800, 600)
        with pytest.raises(DatovizV04Unsupported, match="for_scene_only"):
            ordinary.scene_figure()
