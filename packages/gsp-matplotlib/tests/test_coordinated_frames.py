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


def test_data_frame_point_image_alpha_and_navigation_retention(backend):
    from gsp.protocol import ImageVisual

    base = snapshot()
    image = ImageVisual(
        "visual:image",
        np.full((8, 8, 4), (30, 70, 220, 255), np.uint8),
        extent=(-0.9, -0.3, -0.9, -0.3),
        coordinate_space=base.visuals[0].coordinate_space,
    )
    scene = replace(
        base,
        visuals=(*base.visuals, image),
        attachments=(
            *base.attachments,
            VisualAttachment(image.id, "panel:main", "view:main", z_order=-1),
        ),
    )
    with gsp.open_session(backend=backend) as session:
        assert gsp.FRAME_DATA_UPDATES_CAPABILITY in session.capabilities.extensions
        result = session.render(scene)
        point = replace(
            scene.visuals[0],
            positions=np.array([[0.6, 0.4]], np.float64),
            colors=np.array([[40, 220, 70, 255]], np.uint8),
            sizes=np.array([20], np.float32),
        )
        translucent = replace(
            image,
            image=np.full((8, 8, 4), (255, 200, 0, 128), np.uint8),
            extent=(-0.95, -0.25, -0.95, -0.25),
        )
        replacements = (point, translucent)
        session.on_prepare_frame(
            lambda request: replace(
                prepared(request, scene),
                visuals=replacements if request.reason is FrameReason.SOURCE else (),
            )
        )
        receipt = session.refresh_frame(
            expected_revision=0, source_generation=1, reason=FrameReason.SOURCE
        )
        assert receipt.source_generation == 1
        rgba = pixels(result, backend)
        h, w = rgba.shape[:2]
        np.testing.assert_allclose(rgba[round(0.3 * h), round(0.8 * w), :3], (40, 220, 70), atol=2)
        np.testing.assert_allclose(rgba[round(0.8 * h), round(0.2 * w), :3], (138, 120, 40), atol=2)
        before = session.frame_update_stats()
        assert before["point_visual_updates"] == before["image_visual_updates"] == 1
        assert before["image_texels_uploaded"] == 64
        session.refresh_frame(
            expected_revision=1,
            source_generation=1,
            reason=FrameReason.NAVIGATION,
            views2d=(replace(scene.views2d[0], x_range=(-0.5, 1.5)),),
        )
        after = session.frame_update_stats()
        for name in (
            "point_visual_updates",
            "point_items_uploaded",
            "image_visual_updates",
            "image_texels_uploaded",
        ):
            assert after[name] == before[name]
        # Resetting opacity is a separate positive control after a blended update.
        replacements = (
            replace(translucent, image=np.full((8, 8, 4), (30, 200, 90, 255), np.uint8)),
        )
        session.refresh_frame(
            expected_revision=2,
            source_generation=2,
            reason=FrameReason.SOURCE,
            views2d=scene.views2d,
        )
        rgba = pixels(result, backend)
        np.testing.assert_allclose(rgba[round(0.8 * h), round(0.2 * w), :3], (30, 200, 90), atol=2)
        assert session.frame_update_stats()["image_visual_updates"] == 2
        assert session.scene_revision() == 3


def test_data_backend_failure_holds_and_new_layer_render_retires_old(backend, monkeypatch):
    scene = snapshot()
    with gsp.open_session(backend=backend) as session:
        result = session.render(scene)
        point = replace(scene.visuals[0], positions=np.array([[0.5, 0.5]], np.float32))
        session.on_prepare_frame(
            lambda request: replace(prepared(request, scene), visuals=(point,))
        )
        if backend == "matplotlib":
            from gsp_matplotlib import _frame_data

            def fail(*args):
                raise RuntimeError("injected data execution failure")

            monkeypatch.setattr(_frame_data, "apply", fail)
        else:
            from gsp_datoviz import frame_data

            def fail(*args):
                raise RuntimeError("injected data execution failure")

            monkeypatch.setattr(frame_data, "apply", fail)
        with pytest.raises(RuntimeError, match="data execution failure"):
            session.refresh_frame(
                expected_revision=0, source_generation=1, reason=FrameReason.SOURCE
            )
        assert not session._closed and session._scene_revisions[scene.id] == 0
        assert session._frame_coordinators[scene.id].state == "held"
        fresh = session.render(scene)
        assert fresh is not result
        if backend == "datoviz":
            assert result._closed and len(session._renderers) == 1
        else:
            assert not result.figure.axes and len(session._results) == 1


@pytest.mark.skipif(
    os.environ.get("GSP_COMPAT_NATIVE_TESTS") != "1",
    reason="dense native readback requires an identified runtime and GPU lease",
)
def test_native_batch_replacements_advance_versions_and_copy_exact_attribute_bytes():
    import ctypes
    from gsp_datoviz.frame_data import prepare

    scene = snapshot()
    point = scene.visuals[0]
    changed = replace(
        point,
        positions=np.array([[0.25, 0.25]], dtype=np.float64),
        colors=np.array([[20, 200, 80, 255]], dtype=np.uint8),
        sizes=np.full_like(point.sizes, 14),
    )
    updated = replace(scene, visuals=(changed,))
    with gsp.open_session("datoviz") as session:
        result = session.render(scene)
        plan = prepare(updated, scene, result, result.resolved_canvas)
        native, attrs = plan[0][2], plan[0][3]

        def read(name):
            view = result.dvz.DvzVisualDataView()
            assert result.dvz.dvz_visual_data(native, name.encode("utf8"), ctypes.byref(view)) == 0
            assert view.data
            return view.version, ctypes.string_at(view.data, view.item_count * view.item_size)

        before = {name: read(name)[0] for name, _ in attrs}
        token = session.on_prepare_frame(
            lambda request: FrameUpdate.from_request(
                request, scene.figure_layers, visuals=(changed,)
            ),
            scene_id=scene.id,
        )
        receipt = session.refresh_frame(
            scene_id=scene.id,
            expected_revision=0,
            source_generation=1,
            reason=FrameReason.SOURCE,
        )
        assert receipt is not None
        for name, expected in attrs:
            version, data = read(name)
            assert version > before[name]
            assert data == expected.tobytes(order="C")
        assert pixels(result, "datoviz").shape[:2] == (
            result.resolved_canvas.framebuffer_height,
            result.resolved_canvas.framebuffer_width,
        )
        token.close()
