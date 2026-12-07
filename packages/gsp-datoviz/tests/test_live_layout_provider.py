"""Live layout transactions across retained native panels, without a GPU."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from gsp import Scene
from gsp.protocol import (
    VIEW3D_QUERY_PAYLOAD_KIND,
    Camera3D,
    CanvasSize,
    ExplicitPanelLayoutV1,
    LogicalPixelRect,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryStatus,
    RenderTarget,
    ResolvedLayoutSnapshot,
    resolve_panel_layout_intent,
)
from gsp_datoviz.live_layout import install_live_layout_provider
from gsp_datoviz.navigation import _invalidate_consumed_layout
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
from gsp_datoviz.session import DatovizSession
from test_datoviz_v04_protocol_renderer import (
    FakeDatovizV04WithInteractiveRetainedView3D,
    _canonical_view3d_for_datoviz_query,
)


class _LiveLayoutNative(FakeDatovizV04WithInteractiveRetainedView3D):
    """Keep panel placements distinct and inject public mutation/readback failures."""

    def __init__(self):
        super().__init__()
        self.observed = _metrics(800, 600)
        self.placements = {}
        self.fail_setter_panel = None
        self.fail_readback_panel = None
        self.placement_attempts = []
        self.readback_attempts = []
        self.metrics_reads = 0
        self.panel_counter = 0

    def dvz_panel(self, figure, desc):
        self.panel_counter += 1
        panel = f"native-panel:{self.panel_counter}"
        self.placements[panel] = (desc.x, desc.y, desc.width, desc.height)
        return panel

    def dvz_panel_set_desc(self, panel, desc):
        desc = getattr(desc, "_obj", desc)
        bounds = (desc.x, desc.y, desc.width, desc.height)
        self.placement_attempts.append((panel, bounds))
        if panel == self.fail_setter_panel:
            return -1
        self.placements[panel] = bounds
        return 0

    def dvz_view_resolved_size(self, view):
        self.metrics_reads += 1
        return self.observed

    def dvz_panel_view3d_state(self, panel, out):
        self.readback_attempts.append(panel)
        if panel == self.fail_readback_panel:
            return False
        return super().dvz_panel_view3d_state(panel, out)


def _metrics(width, height, scale=1):
    return SimpleNamespace(
        host_logical_width=width,
        host_logical_height=height,
        framebuffer_width=round(width * scale),
        framebuffer_height=round(height * scale),
        device_scale_x=scale,
        device_scale_y=scale,
    )


def _resize_event(metrics):
    return SimpleNamespace(
        window_width=metrics.host_logical_width,
        window_height=metrics.host_logical_height,
        framebuffer_width=metrics.framebuffer_width,
        framebuffer_height=metrics.framebuffer_height,
        content_scale_x=metrics.device_scale_x,
        content_scale_y=metrics.device_scale_y,
    )


def _snapshot(scene, snapshot_id):
    request = scene.canvas_size
    scale = request.requested_device_scale or 1
    target = RenderTarget(request.width, request.height, scale, request.reference_dpi * scale)
    panels = tuple(
        replace(
            panel,
            view_id=scene.primary_view_for_panel(panel.panel_id).id,
            plot_rect_px=LogicalPixelRect(
                panel.panel_rect_px.x + 20,
                panel.panel_rect_px.y + 25,
                panel.panel_rect_px.width - 40,
                panel.panel_rect_px.height - 60,
            ),
        )
        for panel in resolve_panel_layout_intent(scene.panel_layout, target)
    )
    return ResolvedLayoutSnapshot(snapshot_id, target, panels)


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("GSP_DATOVIZ_ENABLE_EXPERIMENTAL_VIEW3D_NAV", "1")
    views = tuple(
        replace(_canonical_view3d_for_datoviz_query(), id=f"view:{i}", panel_id=f"panel:{i}")
        for i in range(2)
    )
    scene = Scene(
        id="scene:live-layout",
        panels=tuple(Panel(view.panel_id) for view in views),
        panel_layout=ExplicitPanelLayoutV1(
            tuple(
                PanelPlacement(view.panel_id, NormalizedRenderTargetRect(i / 2, 0, 0.5, 1))
                for i, view in enumerate(views)
            )
        ),
        views3d=views,
        canvas_size=CanvasSize.host_logical_px(800, 600).with_requested_device_scale(1),
    )
    old = _snapshot(scene, "layout:initial")
    fake = _LiveLayoutNative()
    renderer = DatovizV04ProtocolRenderer(
        dvz=fake,
        view3d=views[0],
        panel_id=views[0].panel_id,
        consumed_layout_snapshot=replace(old, panels=(old.panels[0],)),
    )
    renderer.add_retained_panel(
        panel_id=views[1].panel_id,
        view=None,
        view3d=views[1],
        panel_layout=scene.panel_layout,
        consumed_layout_snapshot=replace(old, panels=(old.panels[1],)),
    )
    renderer.set_authoritative_scene_layout_snapshot(old)
    navigations = tuple(renderer.enable_gsp_view3d_navigation(view) for view in views)
    received = []

    def provider(current_scene):
        received.append(current_scene)
        return _snapshot(current_scene, f"layout:refresh-{len(received)}")

    install_live_layout_provider(renderer, scene, provider)
    session = DatovizSession.__new__(DatovizSession)
    session._frame_coordinators = {}
    session._closed = False
    session._latest_scene_id = scene.id
    session._scene_renderers = {scene.id: (scene, renderer)}
    harness = SimpleNamespace(
        renderer=renderer,
        session=session,
        fake=fake,
        navigations=navigations,
        received=received,
        old=old,
        native_panels=tuple(renderer._panel_states[v.panel_id].panel for v in views),
    )
    yield harness
    renderer.close()


def _assert_all_stale(live):
    assert live.renderer.live_layout_stale
    assert all(nav.layout_stale for nav in live.navigations)
    assert live.renderer.authoritative_layout_snapshot() is live.old
    assert all(nav.layout_snapshot_id == live.old.snapshot_id for nav in live.navigations)
    for nav in live.navigations:
        for extensions in ((), (VIEW3D_QUERY_PAYLOAD_KIND,)):
            request = QueryRequest(
                "query:blocked-during-refresh",
                nav.view3d.panel_id,
                (100, 100),
                coordinate_space=QueryCoordinateSpace.PANEL,
                requested_payload=(QueryPayload.IDENTITY,),
                requested_extension_payload_kinds=extensions,
            )
            assert live.session.query(request).status is QueryStatus.STALE


@pytest.mark.parametrize("failure", ["setter", "readback"])
@pytest.mark.parametrize("recovery_size", [(1000, 700), (800, 600)])
def test_failed_panel_transaction_stays_stale_and_replays_every_panel(live, failure, recovery_size):
    renderer, fake = live.renderer, live.fake
    fake.observed = _metrics(1000, 700)
    failing = live.native_panels[1]
    setattr(fake, f"fail_{failure}_panel", failing)
    live.navigations[0].handle_resize_event(_resize_event(fake.observed))
    assert fake.placement_attempts == []  # Native work waits until polling has sized the view.
    _assert_all_stale(live)
    assert not renderer.live_layout_flush()
    _assert_all_stale(live)
    assert len(fake.placement_attempts) == 2
    assert fake.placement_attempts[0][0] == live.native_panels[0]
    assert "live_layout_refresh_failed" in renderer.live_layout_diagnostics[0]
    if failure == "readback":
        assert failing in fake.readback_attempts

    setattr(fake, f"fail_{failure}_panel", None)
    fake.observed = _metrics(*recovery_size)
    before = len(fake.placement_attempts)
    live.navigations[0].handle_resize_event(_resize_event(fake.observed))
    assert renderer.live_layout_flush()
    assert [panel for panel, _ in fake.placement_attempts[before:]] == list(live.native_panels)
    fresh = renderer.authoritative_layout_snapshot()
    assert fresh.snapshot_id != live.old.snapshot_id
    assert fresh.render_target.logical_width_px == recovery_size[0]
    assert not renderer.live_layout_stale
    assert all(
        not nav.layout_stale and nav.layout_snapshot_id == fresh.snapshot_id
        for nav in live.navigations
    )
    for nav in live.navigations:
        renderer.activate_panel(nav.view3d.panel_id)
        assert renderer.consumed_layout_snapshot.snapshot_id == fresh.snapshot_id
        assert nav.panel_rect == fresh.panel(nav.view3d.panel_id).plot_rect_px


def test_scale_only_queues_observed_metrics_and_provider_receives_current_camera(live):
    renderer, fake = live.renderer, live.fake
    navigation = live.navigations[0]
    current = replace(
        navigation.view3d,
        camera=Camera3D(eye=(1, 0, 1), target=(0, 0, 0), up=(0, 1, 0)),
        revision=navigation.view3d.revision + 1,
    )
    renderer.activate_panel(current.panel_id)
    renderer.apply_retained_view3d_navigation(current, layout_snapshot_id=live.old.snapshot_id)
    navigation.view3d = current
    fake.observed = _metrics(800, 600, 1.25)
    # Scale callbacks contain no window dimensions; refresh must query current native metrics.
    _invalidate_consumed_layout(
        navigation, SimpleNamespace(content_scale_x=1.25, content_scale_y=1.25), scale_only=True
    )
    _assert_all_stale(live)
    assert live.received == []
    assert fake.metrics_reads == 0
    assert renderer.live_layout_flush()
    assert fake.metrics_reads == 1
    assert live.received[0].views3d[0] == current
    assert live.received[0].canvas_size.requested_device_scale == 1.25
    assert renderer.resolved_canvas.framebuffer_width == 1000
    assert renderer.resolved_canvas.framebuffer_height == 750
    fresh = renderer.authoritative_layout_snapshot()
    for nav in live.navigations:
        renderer.activate_panel(nav.view3d.panel_id)
        assert renderer.view3d == nav.view3d
        result = renderer.query_panel(
            QueryRequest(
                "query:old-layout",
                nav.view3d.panel_id,
                (100, 100),
                coordinate_space=QueryCoordinateSpace.PANEL,
                requested_payload=(QueryPayload.IDENTITY,),
                layout_snapshot_id=live.old.snapshot_id,
            )
        )
        assert result.status is QueryStatus.STALE
        assert result.layout_snapshot_id == fresh.snapshot_id
        plot = fresh.panel(nav.view3d.panel_id).plot_rect_px
        ray_request = QueryRequest(
            "query:ray",
            nav.view3d.panel_id,
            (plot.x + plot.width / 2, plot.y + plot.height / 2),
            coordinate_space=QueryCoordinateSpace.PANEL,
            requested_payload=(QueryPayload.IDENTITY,),
            requested_extension_payload_kinds=(VIEW3D_QUERY_PAYLOAD_KIND,),
            layout_snapshot_id=live.old.snapshot_id,
        )
        stale_ray = live.session.query(ray_request)
        assert stale_ray.status is QueryStatus.STALE
        assert stale_ray.layout_snapshot_id == fresh.snapshot_id
        fresh_ray = live.session.query(replace(ray_request, layout_snapshot_id=fresh.snapshot_id))
        assert fresh_ray.status is QueryStatus.HIT
        assert fresh_ray.layout_snapshot_id == fresh.snapshot_id
        assert fresh_ray.extension_payload_kind == VIEW3D_QUERY_PAYLOAD_KIND


def test_close_discards_pending_refresh_without_provider_or_native_work(live):
    live.fake.observed = _metrics(1000, 700)
    live.navigations[0].handle_resize_event(_resize_event(live.fake.observed))
    _assert_all_stale(live)
    flush = live.renderer.live_layout_flush
    live.renderer.close()
    assert live.renderer.live_layout_flush is None
    assert not flush()
    assert live.fake.metrics_reads == 0
    assert live.fake.placement_attempts == []
    assert live.received == []
