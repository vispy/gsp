"""Release boundaries not covered by the normal update and event happy paths."""

from dataclasses import replace

import numpy as np
import pytest

from gsp.protocol import CoordinateSpace, View2D, VisualTransformBinding
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
from test_datoviz_v04_protocol_renderer import (
    FakeDatovizV04WithInteractiveAxes,
    FakeInputEvent,
    FakeInputEventPtr,
)
from types import SimpleNamespace

pytest_plugins = ("test_retained_point_updates",)


@pytest.mark.parametrize("change", ["coordinate_space", "transform"])
def test_same_size_semantic_change_rejected_before_native_calls(retained, change):
    session, scene, point, renderer, dvz = retained
    changed = replace(
        point,
        **(
            {"coordinate_space": CoordinateSpace.NDC}
            if change == "coordinate_space"
            else {"transform": VisualTransformBinding.inline_affine(np.eye(3))}
        ),
    )
    calls = len(dvz.calls)
    with pytest.raises(ValueError, match="cannot change"):
        session.update_point(changed)
    assert len(dvz.calls) == calls
    assert session.scene_revision() == 0
    assert session._scene_renderers[scene.id] == (scene, renderer)
    assert not renderer._closed
    assert session.update_point(point) == 1


def test_partial_native_upload_failure_closes_session_without_publishing(retained, monkeypatch):
    session, scene, point, renderer, dvz = retained
    original = dvz.dvz_visual_set_data
    uploads = []

    def upload(visual, name, data):
        uploads.append(name)
        if name != "position":
            raise RuntimeError("second attribute upload failed")
        return original(visual, name, data)

    monkeypatch.setattr(dvz, "dvz_visual_set_data", upload)
    changed = replace(point, positions=np.asarray([[0.5, 0.25]], dtype=np.float32))
    with pytest.raises(RuntimeError, match="second attribute"):
        session.update_point(changed)
    assert uploads == ["position", "color"]
    assert renderer._closed
    assert session._scene_revisions[scene.id] == 0
    with pytest.raises(RuntimeError, match="closed"):
        session.update_point(point)


def test_queued_resize_callback_after_close_does_not_touch_native_resources():
    dvz = FakeDatovizV04WithInteractiveAxes()
    view = View2D(id="view:main", panel_id="panel:main")
    renderer = DatovizV04ProtocolRenderer(dvz=dvz)
    renderer.configure_view2d_axes(view, x_label="x", y_label="y", grid=True)
    navigation = renderer.enable_gsp_view2d_navigation(view)
    callback = dvz.input_callback
    assert callback is not None
    renderer.close()
    calls = len(dvz.calls)
    rectangle = navigation.panel_rect
    callback(
        "input-router",
        FakeInputEventPtr(
            FakeInputEvent(
                dvz.DvzInputEventType.DVZ_INPUT_EVENT_RESIZE,
                resize_event=SimpleNamespace(
                    window_width=1600,
                    window_height=1200,
                    framebuffer_width=1600,
                    framebuffer_height=1200,
                    content_scale_x=1.0,
                    content_scale_y=1.0,
                ),
            )
        ),
        None,
    )
    assert len(dvz.calls) == calls
    assert navigation.panel_rect == rectangle
