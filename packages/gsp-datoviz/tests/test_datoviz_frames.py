"""Completed-resource retirement and failure containment at native commit boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gsp import FrameUpdate
from gsp.backends import SessionRequest
from gsp.protocol import CanvasSize
from gsp_datoviz import session as session_module
from gsp_datoviz.session import DatovizSession
from gsp_datoviz.native_api import _datoviz_view_size_desc
from test_datoviz_figure_layers import LayerFacade, snapshot


class FrameFacade(LayerFacade):
    DVZ_CANVAS_FRAME_READY = 0

    def __init__(self):
        super().__init__()
        self.size = (8, 10)
        self.logical_size = (10, 8)
        self.scale = 1.0
        self.fail_capture = False

    def dvz_panel_set_desc(self, panel, desc):
        self.calls.append(("panel_set_desc", panel, desc))
        return 0

    def dvz_view_resize_scaled(self, view, width, height, scale):
        self.calls.append(("resize", view, width, height, scale))
        self.size = (round(height * scale), round(width * scale))
        self.logical_size = (width, height)
        self.scale = scale
        return 0

    def dvz_view_render_once(self, view):
        self.calls.append(("render", view))
        return 0

    def dvz_view_capture_rgba(self, view):
        self.calls.append(("completed_capture", view))
        if self.fail_capture:
            raise RuntimeError("injected completion failure")
        return np.zeros((*self.size, 4), np.uint8)

    def dvz_view_request_frame(self, view):
        self.calls.append(("request_frame", view))

    def dvz_view_resolved_size(self, view):
        width, height = self.logical_size
        return SimpleNamespace(
            canvas_width_px=width,
            canvas_height_px=height,
            host_logical_width=width,
            host_logical_height=height,
            framebuffer_width=self.size[1],
            framebuffer_height=self.size[0],
            device_scale_x=self.scale,
            device_scale_y=self.scale,
            framebuffer_per_canvas_px_x=self.scale,
            framebuffer_per_canvas_px_y=self.scale,
        )


@pytest.mark.parametrize("failure", [None, "second-upload", "completion"])
def test_native_frame_commit_retains_or_retires_fields_after_completion(monkeypatch, failure):
    fake = FrameFacade()
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    scene = snapshot()
    with DatovizSession(request=SessionRequest()) as session:
        result = session.render(scene)
        result.offscreen_view = "offscreen"
        handles = dict(result.figure_layer_handles)

        def prepare(request):
            c = request.resolved_canvas
            return FrameUpdate.from_request(
                request,
                tuple(
                    replace(
                        layer,
                        image=np.ones((c.framebuffer_height, c.framebuffer_width, 4), np.uint8),
                    )
                    for layer in scene.figure_layers
                ),
            )

        outcomes = []
        session.on_prepare_frame(prepare, on_outcome=outcomes.append)
        before = len(fake.calls)
        if failure == "second-upload":
            fake.fail_at = fake.uploads + 2
            with pytest.raises(Exception, match="upload failed"):
                session.refresh_frame(expected_revision=0, source_generation=1)
        else:
            fake.fail_capture = failure == "completion"
            if failure:
                with pytest.raises(RuntimeError, match="completion failure"):
                    session.refresh_frame(
                        expected_revision=0,
                        source_generation=1,
                        canvas_size=CanvasSize.pixel_exact(20, 16),
                    )
            else:
                assert session.refresh_frame(expected_revision=0, source_generation=1).revision == 1
                assert result.figure_layer_handles == handles
                assert not any(c[0] == "set_data" for c in fake.calls[before:])
                assert (
                    session.refresh_frame(
                        expected_revision=1,
                        source_generation=2,
                        canvas_size=CanvasSize.pixel_exact(20, 16),
                    ).revision
                    == 2
                )
                assert fake.fields == 4
                complete = max(i for i, c in enumerate(fake.calls) if c[0] == "completed_capture")
                retired = [i for i, c in enumerate(fake.calls) if c[0] == "sampled_field_destroy"]
                assert len(retired) == 2 and min(retired) > complete
        if failure:
            # Resume failure follows canonical acceptance and its single outcome.
            committed = failure == "completion"
            assert session._scene_revisions[scene.id] == int(committed)
            assert outcomes[-1].status.value == ("committed" if committed else "failed")
            assert result.figure_layers_held
            assert not any(c[0] == "sampled_field_destroy" for c in fake.calls[before:])
            assert [c for c in fake.calls if c[0] == "render_enabled"][-1][2] is False
            with pytest.raises(RuntimeError, match="held"):
                result.capture_png_bytes()
    assert fake.destroyed


def test_direct_renderer_close_cleans_frame_owner_before_native_destruction(monkeypatch):
    fake = FrameFacade()
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    session = DatovizSession(request=SessionRequest())
    scene = snapshot()
    result = session.render(scene)
    result.offscreen_view = "offscreen"
    session.on_prepare_frame(lambda request: FrameUpdate.from_request(request, scene.figure_layers))
    result.close()
    before = len(fake.calls)
    assert session._frame_coordinators[scene.id].state == "closed"
    with pytest.raises(RuntimeError, match="closed"):
        session.refresh_frame(expected_revision=0, source_generation=1)
    with pytest.raises(RuntimeError, match="closed"):
        result.capture_png_bytes()
    session.close()
    assert len(fake.calls) == before


def test_resize_uses_event_metrics_before_native_cached_size_updates(monkeypatch):
    fake = FrameFacade()
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    scene = snapshot()
    with DatovizSession(request=SessionRequest()) as session:
        result = session.render(scene)
        result.live_view = "live"
        requests = []

        def prepare(request):
            requests.append(request)
            c = request.resolved_canvas
            return FrameUpdate.from_request(
                request,
                tuple(
                    replace(
                        layer,
                        image=np.zeros((c.framebuffer_height, c.framebuffer_width, 4), np.uint8),
                    )
                    for layer in scene.figure_layers
                ),
            )

        session.on_prepare_frame(prepare)
        # Native query and cached framebuffer fields still describe 10 x 8;
        # the event's host dimensions are authoritative for this resize.
        event = SimpleNamespace(
            window_width=20,
            window_height=16,
            framebuffer_width=10,
            framebuffer_height=8,
            content_scale_x=1,
            content_scale_y=1,
        )
        result.frame_resize(event)
        assert session.scene_revision() == 1
        assert requests[-1].resolved_canvas.framebuffer_width == 20
        result.frame_resize(SimpleNamespace(content_scale_x=1.25, content_scale_y=1.25))
        assert session.scene_revision() == 2
        assert requests[-1].resolved_canvas.framebuffer_width == 25
        assert requests[-1].resolved_canvas.framebuffer_height == 20


def test_native_pixel_size_factory_gets_integers_for_numeric_protocol_dimensions():
    received = []

    def factory(width, height):
        assert type(width) is int and type(height) is int
        received.append((width, height))
        return SimpleNamespace()

    facade = SimpleNamespace(dvz_view_size_desc_host_logical_px=factory)
    _datoviz_view_size_desc(facade, CanvasSize.host_logical_px(20.0, 16.0))
    assert received == [(20, 16)]
