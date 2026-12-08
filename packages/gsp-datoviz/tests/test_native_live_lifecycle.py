"""Capture-view ownership and deferred native geometry regressions."""

from types import SimpleNamespace

import pytest
from gsp.protocol import LogicalPixelRect, PixelOrigin, View2D
from gsp_datoviz.navigation import _DatovizLiveView2DNavigation
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer

from test_datoviz_v04_protocol_renderer import FakeDatovizV04WithInteractive


class CaptureLifecycleFake(FakeDatovizV04WithInteractive):
    def dvz_view_set_render_enabled(self, view, enabled):
        self.calls.append(("render_enabled", view, enabled))
        return 0


@pytest.mark.parametrize("capture_first", [False, True])
def test_live_capture_suspends_export_between_explicit_captures(capture_first):
    fake = CaptureLifecycleFake()
    renderer = DatovizV04ProtocolRenderer(dvz=fake)
    if capture_first:
        renderer.capture_png_bytes()
    renderer._ensure_live_view()
    renderer.capture_png_bytes()
    toggles = [c for c in fake.calls if c[0] == "render_enabled"]
    assert toggles[-2:] == [
        ("render_enabled", "offscreen-view", True),
        ("render_enabled", "offscreen-view", False),
    ]
    if capture_first:
        assert toggles[0] == ("render_enabled", "offscreen-view", False)
    assert fake.calls[-1] == ("request_frame", "live-view")
    renderer.close()


def test_live_capture_failure_still_suspends_export_and_requests_live_redraw():
    fake = CaptureLifecycleFake()
    renderer = DatovizV04ProtocolRenderer(dvz=fake)
    renderer._ensure_live_view()

    def fail(*args):
        raise RuntimeError("readback failed")

    fake.dvz_view_capture_png = fail
    with pytest.raises(RuntimeError, match="readback failed"):
        renderer.capture_png_bytes()
    assert fake.calls[-2:] == [
        ("render_enabled", "offscreen-view", False),
        ("request_frame", "live-view"),
    ]
    renderer.close()


def test_coordinated_figure_layers_retain_their_own_render_enable_policy():
    fake = CaptureLifecycleFake()
    renderer = DatovizV04ProtocolRenderer(dvz=fake)
    renderer._ensure_live_view()
    renderer.figure_layers = (object(),)
    renderer.capture_png_bytes()
    assert not [c for c in fake.calls if c[0] == "render_enabled"]
    renderer.close()


@pytest.mark.parametrize("panel_count", [1, 2])
def test_pending_resize_waits_for_native_frame_then_refreshes_actual_plot_rect(panel_count):
    state = SimpleNamespace(width=800, height=600, rect=LogicalPixelRect(45, 30, 330, 510))
    observed = SimpleNamespace(host_logical_width=800, host_logical_height=600)

    def snapshot():
        return SimpleNamespace(
            render_target=SimpleNamespace(
                logical_width_px=state.width,
                logical_height_px=state.height,
                pixel_origin=PixelOrigin.TOP_LEFT,
            ),
            panel=lambda panel_id: SimpleNamespace(plot_rect_px=state.rect),
        )

    renderer = SimpleNamespace(
        dvz=SimpleNamespace(
            dvz_panel_resolve_frame=lambda panel: None,
            dvz_view_resolved_size=lambda view: observed,
        ),
        live_view="live",
        _panel_states={str(i): object() for i in range(panel_count)},
        resolve_partial_layout_snapshot=snapshot,
        update_view2d_axes=lambda view: None,
    )
    nav = _DatovizLiveView2DNavigation(
        renderer=renderer,
        router=None,
        live_view="live",
        view=View2D("view:p", "panel:p"),
        controller_id="nav:p",
        layout_snapshot_id="layout:p",
    )
    assert nav.panel_rect == LogicalPixelRect(45, 60, 330, 510)
    observed.host_logical_width, observed.host_logical_height = 864, 648
    nav.handle_resize_event(SimpleNamespace(window_width=864, window_height=648))
    # The callback sees an old native frame: never replace it with a full canvas.
    assert nav.panel_rect == LogicalPixelRect(45, 60, 330, 510)
    assert nav._refresh_panel_rect
    state.width, state.height = 864, 648
    state.rect = LogicalPixelRect(45, 30, 362, 558)
    assert nav.panel_rect == LogicalPixelRect(45, 60, 362, 558)
    assert not nav._refresh_panel_rect
