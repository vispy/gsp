"""Live stock markers: view admission, atomic rollback, window growth and surfaced failures."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import gsp.protocol as gp
from gsp import Scene
from gsp_datoviz import _stock_live as live
from gsp_datoviz import _stock_markers as stock
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
from gsp_datoviz.session import DatovizSession

from test_datoviz_v04_protocol_renderer import (
    FakeDatovizV04WithInteractive,
    _emit_fake_datoviz_pointer,
    _emit_fake_datoviz_resize,
)

WHEEL = FakeDatovizV04WithInteractive.DvzPointerEventType.DVZ_POINTER_EVENT_WHEEL


def _batch(positions):
    n = len(positions)
    return gp.StockMarkerBatchV1(
        "dots",
        np.array(positions, np.float64),
        np.arange(n, dtype=np.uint32),
        np.full(n, 6.0),
        gp.StockMarkerStyleV1(gp.StockMarkerProfile.DISC),
        n,
        face_rgba8=np.full((n, 4), 255, np.uint8),
        edge_rgba8=None,
    )


def _scene(visual=None, view=None):
    view = view or View
    visual = visual or _batch([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    return Scene(
        "scene",
        (gp.Panel("main"),),
        gp.full_target_panel_layout("main"),
        visuals=(visual,),
        attachments=(gp.VisualAttachment(visual.id, "main", view.id),),
        views2d=(view,),
    )


View = gp.View2D("view", "main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))


class LiveFake(FakeDatovizV04WithInteractive):
    def __init__(self):
        super().__init__()
        self.size = SimpleNamespace(
            framebuffer_width=800, framebuffer_height=600, device_scale_x=1.0, device_scale_y=1.0
        )
        self.serial = 0
        self.exit = False

    def dvz_view_resolved_size(self, view):
        return self.size

    def dvz_view_render_serial(self, view):
        return self.serial

    def dvz_app_run(self, app, count):
        self.serial += count

    def dvz_app_should_exit(self, app):
        return self.exit


@pytest.fixture
def shown(monkeypatch):
    """A rendered stock scene exposed through the public session.show()."""
    fake = LiveFake()
    monkeypatch.setattr(live, "_live", lambda dvz: dvz)
    monkeypatch.setattr(live, "_capacity", lambda renderer, need: (200, 200))
    renderer = DatovizV04ProtocolRenderer(dvz=fake, view=View, panel_id="main")
    renderer.stock_scene = True
    session = object.__new__(DatovizSession)
    scene = _scene()
    from threading import get_ident

    session._host_owner = get_ident()
    session._closed = False
    session._frame_coordinators = {}
    session._renderers = [renderer]
    session._scene_renderers = {scene.id: (scene, renderer)}
    session._latest_scene_id = scene.id
    session._interactive_view2d_renderers = set()
    session._interactive_view3d_renderers = set()
    return session, renderer, fake


def _wheel(fake, steps=1.0):
    _emit_fake_datoviz_pointer(fake, WHEEL, 400, 300, wheel_y=steps)


def test_show_navigates_until_the_native_precision_limit_then_keeps_the_view(shown):
    session, renderer, fake = shown
    assert session.show() is renderer
    nav = renderer.live_navigation
    assert type(nav) is live.StockNavigation
    _wheel(fake)
    assert nav.view.x_range[1] - nav.view.x_range[0] < 1.0
    for _ in range(200):
        _wheel(fake)
    limited, revision, calls = nav.view, nav.controller.current_view2d_revision, len(fake.calls)
    assert renderer.stock_live.excess(limited) <= 1.0
    _wheel(fake)
    assert nav.view is limited and renderer.view == limited
    assert nav.controller.current_view2d_revision == nav.adapter.view2d_revision == revision
    assert len(fake.calls) == calls  # Refused before any native call.
    assert live.LIMIT_DIAGNOSTIC in renderer.live_layout_diagnostics
    _wheel(fake, -1.0)
    assert nav.view != limited
    assert session.process_events() is True


def test_window_growth_widens_about_the_center_before_the_next_frame(shown):
    session, renderer, fake = shown
    session.show()
    for _ in range(200):
        _wheel(fake)
    nav = renderer.live_navigation
    before = nav.view
    _emit_fake_datoviz_resize(fake, window_width=1600, window_height=1200)
    assert renderer.stock_live.excess(nav.view) <= 1.0
    assert sum(nav.view.x_range) == pytest.approx(sum(before.x_range))
    assert nav.view.x_range[0] < before.x_range[0]
    assert live.WIDENED_DIAGNOSTIC in renderer.live_layout_diagnostics
    # The same growth without a callback is found after the frame.
    fake.size.framebuffer_width, fake.size.framebuffer_height = 4000, 3000
    assert session.process_events() is True
    assert renderer.stock_live.extent == (4000.0, 3000.0)
    assert renderer.stock_live.excess(nav.view) <= 1.0


def test_native_failure_restores_the_view_and_is_raised_by_the_pump(shown, monkeypatch):
    session, renderer, fake = shown
    session.show()
    nav = renderer.live_navigation
    before = nav.view
    set_view, attempts = fake.dvz_panel_set_view2d, []

    def fail_once(*args):
        attempts.append(args)
        return -1 if len(attempts) == 1 else set_view(*args)

    monkeypatch.setattr(fake, "dvz_panel_set_view2d", fail_once)
    _wheel(fake)
    assert len(attempts) == 2  # The candidate, then the accepted view again.
    assert nav.view is before and renderer.view == before
    for _ in range(2):
        with pytest.raises(DatovizV04Unsupported, match="live stock marker scene failed"):
            session.process_events()


def test_anisotropic_device_scale_stops_the_live_scene(shown):
    session, _, fake = shown
    session.show()
    fake.size.device_scale_x = 2.0
    with pytest.raises(DatovizV04Unsupported, match="isotropic"):
        session.process_events()


def test_failed_window_creation_leaves_the_scene_offscreen(shown, monkeypatch):
    session, renderer, fake = shown
    monkeypatch.setattr(fake, "dvz_view_window", lambda *args: None)
    with pytest.raises(RuntimeError, match="window view creation failed"):
        session.show()
    assert renderer.stock_live is None and renderer.live_view is None
    assert not renderer.live_navigations
    with pytest.raises(DatovizV04Unsupported, match="fresh offscreen scene"):
        renderer._ensure_live_view()


def test_admitted_scenes_still_refuse_other_mutations_and_data_queries(shown):
    session, renderer, _ = shown
    session.show()
    for operation in (
        renderer.configure_view2d_axes,
        renderer._reupload_retained_view2d_positions,
        renderer.apply_adapted_view2d_navigation_cpu_remap,
        lambda view: renderer.enable_native_panzoom(),
        lambda view: renderer.set_authoritative_scene_layout_snapshot(None),
    ):
        with pytest.raises(DatovizV04Unsupported, match="stock marker"):
            operation(View)
    before = renderer.view
    with pytest.raises(live.StockViewRefused):
        renderer.apply_retained_view2d_navigation(replace(View, x_range=(0.5, 0.5 + 1e-6)))
    assert renderer.view is before
    request = gp.QueryRequest(id="q", panel_id="main", coordinate=(1.0, 1.0))
    result = session.query(request)
    assert result.status is gp.QueryStatus.UNSUPPORTED
    assert "stock_marker_query_unsupported" in result.diagnostic


def test_consumed_layout_display_is_refused_before_render(shown):
    session, _, _ = shown
    with pytest.raises(DatovizV04Unsupported, match="adapter-resolved"):
        session.display(_scene(), layout_provider=lambda scene: None)


def test_linked_panel_limits_gate_the_source_view():
    other = gp.View2D("other", "right", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    links = (gp.View2DLink("link", ("view", "other"), gp.AxisDimension.X),)
    renderer = SimpleNamespace(
        _panel_states={p: SimpleNamespace(view=v) for p, v in (("main", View), ("right", other))},
        live_navigations={},
        view2d_links=links,
    )
    # Only the linked panel holds markers, and their reach is far larger.
    state = live.StockLive(renderer, {"right": (((0.0, 1.0), (0.0, 1e9)),)}, (800.0, 600.0))
    assert state.excess(View) == 0.0
    assert state.excess(replace(View, y_range=(0.0, 1e-9))) == 0.0
    assert state.excess(replace(View, x_range=(0.0, 0.5))) <= 1.0
    assert state.excess(replace(View, x_range=(0.0, 1e-4))) > 1.0


@pytest.mark.parametrize("offset", [0.0, 1e6, 1e12])
@pytest.mark.parametrize("size", [(640, 480), (1920, 1080), (3840, 2160)])
def test_every_admitted_view_passes_the_native_check(offset, size):
    """CPU oracle: attaching a batch runs the same native check as every frame."""
    datoviz = pytest.importorskip("datoviz")
    if not stock.stock_marker_capabilities(datoviz):
        pytest.skip("installed Datoviz has no stock markers")
    rng = np.random.default_rng(int(size[0] + offset % 97))
    positions = rng.random((20, 2)) + offset
    start = replace(View, x_range=(offset, offset + 1), y_range=(offset, offset + 1))
    with DatovizV04ProtocolRenderer(
        width=size[0], height=size[1], view=start, panel_id="main"
    ) as renderer:
        renderer.stock_scene = True
        state = live._admit(renderer, _scene(_batch(positions), start))
        renderer.stock_scene = False
        outcomes = []
        for index in range(60):
            zoom = 2.0 ** rng.uniform(-3, 8)
            corner = offset + rng.random(2) * (1 - 1 / zoom)
            view = replace(
                start,
                x_range=(float(corner[0]), float(corner[0] + 1 / zoom)),
                y_range=(float(corner[1] + 1 / zoom), float(corner[1])),
            )
            admitted = state.excess(view) <= 1.0
            renderer.apply_datoviz_data_view2d(view)
            try:
                stock.add_stock_marker_visual(
                    renderer, replace(_batch(positions), id=f"probe:{index}")
                )
                native = True
            except Exception:
                native = False
            assert native or not admitted
            outcomes.append((admitted, native))
        assert (True, True) in outcomes and (False, False) in outcomes
        # The bound is tight enough to be useful: few natively valid views are refused.
        assert outcomes.count((False, True)) <= 0.2 * len(outcomes)
