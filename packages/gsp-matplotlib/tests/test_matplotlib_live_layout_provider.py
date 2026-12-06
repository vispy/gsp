"""Consumed layouts recover through explicit providers and real canvas callbacks."""

from dataclasses import replace

from matplotlib.backend_bases import ResizeEvent
import pytest

import gsp
from gsp.protocol import (
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    View2D,
)
from test_direct_mouse_navigation import scene3d, drag


def resize(result):
    result.figure.set_size_inches(result.figure.get_size_inches() * 1.2)
    notify_resize(result)


def notify_resize(result):
    result.figure.canvas.callbacks.process(
        "resize_event", ResizeEvent("resize_event", result.figure.canvas)
    )


def provider(calls):
    def resolve(scene):
        calls.append(scene)
        with gsp.open_session("matplotlib") as reference:
            layout = reference.render(scene).layout_snapshot
        return replace(layout, snapshot_id=f"layout:provider:{len(calls)}")

    return resolve


@pytest.mark.parametrize("mixed", [False, True])
def test_consumed_resize_preserves_camera_and_resumes_navigation(mixed):
    scene = scene3d()
    if mixed:
        left, right = Panel("panel:main"), Panel("panel:right")
        scene = replace(
            scene,
            panels=(left, right),
            views2d=(View2D("view:right", right.id),),
            panel_layout=ExplicitPanelLayoutV1(
                (
                    PanelPlacement(left.id, NormalizedRenderTargetRect(0, 0, 0.5, 1)),
                    PanelPlacement(right.id, NormalizedRenderTargetRect(0.5, 0, 0.5, 1)),
                )
            ),
        )
    calls = []
    with gsp.open_session("matplotlib") as session:
        layout = session.render(scene).layout_snapshot
        result = session.display(scene, layout_snapshot=layout, layout_provider=provider(calls))
        binding = session._view3d_bindings[result.axes_for_panel("panel:main")]
        drag(result, 20, 10)
        camera = binding.view.camera
        resize(result)
        assert calls[-1].views3d[0].camera == camera
        assert binding.view.camera == camera
        assert result.layout_snapshot_id != layout.snapshot_id
        assert all(
            not b.layout_stale
            for b in (*session._view2d_bindings.values(), *session._view3d_bindings.values())
        )
        assert (
            result.view3d_projection_snapshot_for_panel("panel:main").layout_snapshot_id
            == result.layout_snapshot_id
        )
        revision = binding.view.revision
        drag(result, 20, 10)
        assert binding.view.revision > revision
        assert not any("refresh_failed" in d for d in session.diagnostics)


def test_failed_provider_keeps_old_identity_and_retries_same_size():
    calls = []
    resolve = provider(calls)
    fail = True

    def flaky(scene):
        if fail:
            raise RuntimeError("reference renderer unavailable")
        return resolve(scene)

    with gsp.open_session("matplotlib") as session:
        scene = scene3d()
        layout = session.render(scene).layout_snapshot
        result = session.display(scene, layout_snapshot=layout, layout_provider=flaky)
        binding = session._view3d_bindings[result.axes]
        resize(result)
        assert binding.layout_stale
        assert result.layout_snapshot == layout
        drag(result, 20, 10)
        assert binding.view.camera == scene.views3d[0].camera
        fail = False
        notify_resize(result)
        assert not binding.layout_stale
        assert result.layout_snapshot_id != layout.snapshot_id
        drag(result, 20, 10)
        assert binding.view.camera != scene.views3d[0].camera


def test_scale_only_resize_refreshes_without_changing_logical_size():
    calls = []
    with gsp.open_session("matplotlib") as session:
        scene = scene3d()
        layout = session.render(scene).layout_snapshot
        result = session.display(scene, layout_snapshot=layout, layout_provider=provider(calls))
        before = result.figure.canvas.get_width_height()
        result.figure.canvas._set_device_pixel_ratio(1.25)
        notify_resize(result)
        assert result.figure.canvas.get_width_height() == before
        assert calls[-1].canvas_size.requested_device_scale == 1.25
        assert result.layout_snapshot.render_target.device_scale == 1.25
        assert not session._view3d_bindings[result.axes].layout_stale
