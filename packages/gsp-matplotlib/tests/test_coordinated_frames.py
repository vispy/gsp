"""Complete-frame generations through public sessions and real native pixels."""

from dataclasses import replace
import os

import numpy as np
import pytest

import gsp
from gsp import FrameReason, FrameUpdate
from gsp.protocol import (
    CanvasSize,
    FigureLayerPhase,
    Panel,
    View2D,
    VisualAttachment,
    ExplicitPanelLayoutV1,
    PanelPlacement,
    NormalizedRenderTargetRect,
)
from gsp.frames import FRAME_UPDATES_CAPABILITY
from test_figure_layers import snapshot, pixels


@pytest.fixture(params=("matplotlib", "datoviz"))
def backend(request):
    if request.param == "datoviz" and os.environ.get("GSP_COMPAT_NATIVE_TESTS") != "1":
        pytest.skip("real native frame transactions require an identified runtime and GPU lease")
    return request.param


def prepared(request, original):
    canvas = request.resolved_canvas
    under = np.full(
        (canvas.framebuffer_height, canvas.framebuffer_width, 4), (20, 40, 80, 255), np.uint8
    )
    over = np.zeros_like(under)
    color = (0, 170 + request.source_generation, 70, 255)
    under[-10:, :10] = color
    over[:10, -10:] = color
    return FrameUpdate.from_request(
        request,
        tuple(
            replace(layer, image=under if layer.phase is FigureLayerPhase.UNDERLAY else over)
            for layer in original.figure_layers
        ),
    )


def assert_generation(image, generation, fraction=0.25):
    h, w = image.shape[:2]
    np.testing.assert_allclose(image[-5, 5, :3], (0, 170 + generation, 70), atol=1)
    np.testing.assert_allclose(image[5, -5, :3], (0, 170 + generation, 70), atol=1)
    red = (image[..., 0] > 170) & (image[..., 1] < 60) & (image[..., 2] < 60)
    y, x = np.where(red)
    assert len(x) > 40
    np.testing.assert_allclose([x.mean(), y.mean()], [fraction * w, h / 2], atol=1.5)


@pytest.mark.parametrize("logical_size", [(320, 200), (317, 239)])
def test_complete_view_and_layer_commit_resize_and_revision_guards(backend, logical_size):
    original = snapshot()
    with gsp.open_session(backend=backend) as session:
        assert isinstance(session, gsp.FrameUpdateSession)
        assert FRAME_UPDATES_CAPABILITY in session.capabilities.extensions
        result = session.render(original)
        pixels(result, backend)
        point = (
            result.axes.collections[0]
            if backend == "matplotlib"
            else result.visuals["visual:point"]
        )
        seen = []

        def prepare(request):
            seen.append(request)
            with pytest.raises(RuntimeError, match="busy"):
                session.refresh_frame(expected_revision=0, source_generation=1)
            with pytest.raises(RuntimeError, match="during a frame"):
                session.close()
            if backend == "matplotlib":
                before = np.asarray(result.figure.canvas.buffer_rgba()).copy()
                result.figure.canvas.draw()
                np.testing.assert_array_equal(result.figure.canvas.buffer_rgba(), before)
            else:
                with pytest.raises(RuntimeError, match="blocked"):
                    result.capture_png_bytes()
            return prepared(request, original)

        subscription = session.on_prepare_frame(prepare)
        with pytest.raises(RuntimeError, match="already"):
            session.on_prepare_frame(prepare)
        views = (replace(original.views2d[0], x_range=(-0.5, 1.5)),)
        receipt = session.refresh_frame(
            expected_revision=0, source_generation=1, views2d=views, reason=FrameReason.NAVIGATION
        )
        assert receipt.revision == 1
        assert seen[0].expected_revision == 0
        assert_generation(pixels(result, backend), 1)
        size = CanvasSize.reference_px(*logical_size).with_requested_device_scale(1.25)
        receipt = session.refresh_frame(
            expected_revision=1, source_generation=2, canvas_size=size, reason=FrameReason.RESIZE
        )
        assert receipt.revision == 2
        image = pixels(result, backend)
        assert image.shape[:2] == tuple(round(x * 1.25) for x in reversed(logical_size))
        assert_generation(image, 2)
        assert (
            (result.axes.collections[0] is point)
            if backend == "matplotlib"
            else (result.visuals["visual:point"] is point)
        )
        calls = len(seen)
        with pytest.raises(ValueError, match="expected_revision"):
            session.refresh_frame(expected_revision=1, source_generation=3)
        with pytest.raises(ValueError, match="source_generation"):
            session.refresh_frame(expected_revision=2, source_generation=1)
        assert len(seen) == calls
        subscription.close()
        subscription.close()
        with pytest.raises(RuntimeError, match="preparer"):
            session.refresh_frame(expected_revision=2, source_generation=3)
        assert session.scene_revision() == 2


def test_preparation_cancel_error_and_stale_return_preserve_frame(backend):
    original = snapshot()
    with gsp.open_session(backend=backend) as session:
        result = session.render(original)
        before = pixels(result, backend)
        old_request = []

        def cancel(request):
            old_request.append(request)
            return None

        subscription = session.on_prepare_frame(cancel)
        assert session.refresh_frame(expected_revision=0, source_generation=1) is None
        subscription.close()
        subscription = session.on_prepare_frame(lambda request: prepared(old_request[0], original))
        with pytest.raises(ValueError, match="stale request"):
            session.refresh_frame(expected_revision=0, source_generation=1)
        subscription.close()

        def fail(request):
            raise RuntimeError("source drawing failed")

        subscription = session.on_prepare_frame(fail)
        with pytest.raises(RuntimeError, match="source drawing failed"):
            session.refresh_frame(expected_revision=0, source_generation=1)
        np.testing.assert_array_equal(pixels(result, backend), before)
        assert session.scene_revision() == 0
        subscription.close()


def test_hosted_navigation_prepares_before_accepting_native_view(backend):
    original = snapshot()
    seen = []
    mode = ["accept"]
    with gsp.open_session(backend=backend) as session:

        def prepare(request):
            seen.append(request)
            accepted = (
                session._scene_results if backend == "matplotlib" else session._scene_renderers
            )[original.id][0]
            assert request.expected_revision == session._scene_revisions[original.id]
            if request.reason is FrameReason.NAVIGATION:
                assert accepted.views2d != request.views2d
                if backend == "matplotlib":
                    np.testing.assert_allclose(result.axes.get_xlim(), accepted.views2d[0].x_range)
            if mode[0] == "cancel":
                return None
            if mode[0] == "error":
                raise RuntimeError("injected source preparation failure")
            return prepared(request, original)

        if backend == "matplotlib":
            result = session.display(original, frame_preparer=prepare)
            from matplotlib.backend_bases import MouseEvent

            def wheel():
                result.figure.canvas.callbacks.process(
                    "scroll_event",
                    MouseEvent(
                        "scroll_event",
                        result.figure.canvas,
                        140,
                        80,
                        step=1,
                    ),
                )
        else:
            result = session.display(original, frame_preparer=prepare, block=False)
            d = result.dvz

            def wheel():
                event = d.DvzInputEvent()
                event.type = d.DvzInputEventType.DVZ_INPUT_EVENT_POINTER
                pointer = event.content.pointer
                pointer.type = d.DvzPointerEventType.DVZ_POINTER_EVENT_WHEEL
                pointer.pos[:] = (140, 80)
                pointer.window_size[:] = (200, 160)
                pointer.content.w.dir[1] = 1.0
                d.dvz_input_emit_event(d.dvz_view_input(result.live_view), event)

        pixels(result, backend)
        wheel()
        assert session.scene_revision() == 1
        assert seen[-1].reason is FrameReason.NAVIGATION
        after = pixels(result, backend)
        mode[0] = "cancel"
        wheel()
        assert session.scene_revision() == 1
        np.testing.assert_array_equal(pixels(result, backend), after)
        mode[0] = "error"
        wheel()
        assert "frame_preparation_failed" in session.diagnostics
        assert session.scene_revision() == 1
        np.testing.assert_array_equal(pixels(result, backend), after)
        mode[0] = "accept"
        wheel()
        assert session.scene_revision() == 2


def test_matplotlib_native_limits_restore_before_prepare_and_external_resize_fails_closed():
    from matplotlib.backend_bases import ResizeEvent

    original = snapshot()
    mode = ["accept"]
    with gsp.open_session(backend="matplotlib") as session:

        def prepare(request):
            if request.reason is FrameReason.NAVIGATION:
                assert result.axes.get_xlim() == original.views2d[0].x_range
            return None if mode[0] == "cancel" else prepared(request, original)

        result = session.display(original, frame_preparer=prepare)
        result.axes.set_xlim(-0.5, 1.5)
        assert session.scene_revision() == 1
        assert result.axes.get_xlim() == (-0.5, 1.5)
        pixels(result, "matplotlib")
        mode[0] = "cancel"
        result.figure.set_size_inches(3, 2)
        result.figure.canvas.callbacks.process(
            "resize_event", ResizeEvent("resize_event", result.figure.canvas)
        )
        assert session._frame_coordinators[original.id].state == "held"
        with pytest.raises(RuntimeError, match="close or render"):
            session.scene_revision()


def test_shared_axes_and_inversion_are_one_frame_revision(backend):
    base = snapshot()
    panels = tuple(Panel(f"panel:{i}") for i in range(2))
    views = tuple(View2D(f"view:{i}", p.id) for i, p in enumerate(panels))
    points = tuple(
        replace(base.visuals[0], id=f"visual:{i}", positions=np.array([[0, 0.25]], np.float32))
        for i in range(2)
    )
    scene = replace(
        base,
        panels=panels,
        views2d=views,
        visuals=points,
        panel_layout=ExplicitPanelLayoutV1(
            placements=tuple(
                PanelPlacement(p.id, NormalizedRenderTargetRect(i / 2, 0, 0.5, 1))
                for i, p in enumerate(panels)
            )
        ),
        attachments=tuple(
            VisualAttachment(v.id, p.id, view.id)
            for v, p, view in zip(points, panels, views, strict=True)
        ),
    )
    with gsp.open_session(backend=backend) as session:
        result = session.render(scene)
        calls = []

        def prepare(request):
            calls.append(request)
            shared = request.views2d[0].x_range
            update = prepared(request, scene)
            return FrameUpdate.from_request(
                request,
                update.layers,
                views2d=tuple(
                    replace(view, x_range=shared, y_range=(1, -1)) for view in request.views2d
                ),
            )

        session.on_prepare_frame(prepare)
        requested = (replace(views[0], x_range=(1.5, -0.5)), views[1])
        receipt = session.refresh_frame(
            expected_revision=0,
            source_generation=3,
            views2d=requested,
            reason=FrameReason.NAVIGATION,
        )
        assert receipt.revision == 1 and len(calls) == 1
        image = pixels(result, backend)
        for offset in (0, 100):
            roi = image[:, offset : offset + 100]
            y, x = np.where((roi[..., 0] > 170) & (roi[..., 1] < 60) & (roi[..., 2] < 60))
            assert len(x) > 40
            np.testing.assert_allclose([x.mean(), y.mean()], [75, 100], atol=1.5)


def test_pixel_exact_frame_keeps_marker_size_through_navigation_and_device_scale(backend):
    original = snapshot()
    scene = replace(
        original,
        canvas_size=CanvasSize.pixel_exact(200, 160),
        figure_layers=tuple(
            replace(layer, image=np.zeros_like(layer.image))
            if layer.phase is FigureLayerPhase.OVERLAY
            else layer
            for layer in original.figure_layers
        ),
    )

    def diameter(image):
        y, x = np.where((image[..., 0] > 170) & (image[..., 1] < 60) & (image[..., 2] < 60))
        assert len(x) > 40
        return x.max() - x.min() + 1

    with gsp.open_session(backend=backend) as session:
        result = session.render(scene)
        before = diameter(pixels(result, backend))
        session.on_prepare_frame(lambda request: prepared(request, scene))
        session.refresh_frame(
            expected_revision=0,
            source_generation=1,
            views2d=(replace(scene.views2d[0], x_range=(-0.5, 1.5)),),
        )
        assert abs(diameter(pixels(result, backend)) - before) <= 1
        session.refresh_frame(
            expected_revision=1,
            source_generation=2,
            canvas_size=CanvasSize.host_logical_px(320, 240).with_requested_device_scale(1.25),
        )
        assert abs(diameter(pixels(result, backend)) - 20) <= 2


def test_paired_outcome_observes_canonical_acceptance_before_resume(backend):
    scene = snapshot()
    outcomes = []
    with gsp.open_session(backend=backend) as session:
        result = session.render(scene)

        def observe(outcome):
            outcomes.append(outcome)
            assert outcome.status is gsp.FrameOutcomeStatus.COMMITTED
            assert session._scene_revisions[scene.id] == outcome.receipt.revision
            with pytest.raises(RuntimeError, match="busy"):
                session.scene_revision(scene.id)
            with pytest.raises(RuntimeError):
                session.render(scene)
            with pytest.raises(RuntimeError):
                token.close()
            if backend == "datoviz":
                with pytest.raises(RuntimeError, match="blocked"):
                    result.capture_png_bytes()

        token = session.on_prepare_frame(
            lambda request: prepared(request, scene), on_outcome=observe
        )
        receipt = session.refresh_frame(
            expected_revision=0,
            source_generation=1,
            canvas_size=CanvasSize.reference_px(317, 239).with_requested_device_scale(1.25),
            reason=FrameReason.RESIZE,
        )
        assert len(outcomes) == 1 and outcomes[0].receipt is receipt
        assert_generation(pixels(result, backend), 1, fraction=0.5)
        token.close()
        assert not session._frame_coordinators[scene.id].has_preparer


def test_hosted_initialization_failure_detaches_both_callbacks(backend, monkeypatch):
    from importlib import import_module

    module = import_module(
        "gsp_matplotlib._frames" if backend == "matplotlib" else "gsp_datoviz.frames"
    )
    failure = RuntimeError("input installation failed")

    def fail(*args):
        raise failure

    monkeypatch.setattr(module, "install_input", fail)
    scene = snapshot()
    with gsp.open_session(backend=backend) as session:
        with pytest.raises(RuntimeError, match="input installation failed") as caught:
            session.display(
                scene,
                frame_preparer=lambda request: prepared(request, scene),
                frame_outcome=lambda outcome: None,
                block=False,
            )
        assert caught.value is failure
        coordinator = session._frame_coordinators[scene.id]
        assert not coordinator.has_preparer and coordinator.state == "held"
