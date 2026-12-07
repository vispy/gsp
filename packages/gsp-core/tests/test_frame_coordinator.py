from dataclasses import replace
from threading import Thread
import gc
import weakref

import numpy as np
import pytest

from gsp import Scene, FrameUpdate
from gsp.frames import FrameCoordinator, initial_frame_layout
from gsp.protocol import (
    CanvasSize,
    FigureImageLayer,
    FigureLayerPhase,
    Panel,
    View2D,
    full_target_panel_layout,
)


def harness():
    size = CanvasSize.reference_px(20, 16)
    layer = FigureImageLayer(
        "layer:under", np.zeros((16, 20, 4), np.uint8), FigureLayerPhase.UNDERLAY
    )
    scene = Scene(
        "scene:frame",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        canvas_size=size,
        figure_layers=(layer,),
        views2d=(View2D("view:main", "panel:main"),),
    )
    state = dict(
        scene=scene, revision=0, layout=initial_frame_layout(scene, size.resolve()), fail=False
    )
    calls = []

    def apply(scene, canvas, layout):
        calls.append("apply")
        if state["fail"]:
            raise RuntimeError("partial backend failure")
        state["layout"] = layout

    def accept(scene):
        calls.append("accept")
        state["scene"] = scene
        state["revision"] += 1
        return state["revision"]

    coordinator = FrameCoordinator(
        current=lambda: (state["scene"], state["revision"], state["layout"]),
        resolve=lambda size: size.resolve(
            output_dpi=size.reference_dpi * (size.requested_device_scale or 1)
        ),
        apply=apply,
        accept=accept,
        pause=lambda: calls.append("pause"),
        resume=lambda: calls.append("resume"),
        hold=lambda: calls.append("hold"),
        cleanup=lambda: calls.append("cleanup"),
    )

    def prepared(request):
        c = request.resolved_canvas
        return FrameUpdate.from_request(
            request,
            (
                replace(
                    layer, image=np.zeros((c.framebuffer_height, c.framebuffer_width, 4), np.uint8)
                ),
            ),
        )

    return coordinator, state, calls, prepared


def test_complete_revision_and_resize_acceptance_and_stale_generation():
    c, state, calls, prepare = harness()
    c.subscribe(prepare)
    receipt = c.refresh(
        expected_revision=0,
        source_generation=4,
        canvas_size=CanvasSize.reference_px(32, 24).with_requested_device_scale(1.25),
    )
    assert receipt.revision == 1 and receipt.source_generation == 4
    assert calls == ["pause", "apply", "accept", "resume"]
    assert state["scene"].figure_layers[0].image.shape == (30, 40, 4)
    for args in (
        dict(expected_revision=0, source_generation=5),
        dict(expected_revision=1, source_generation=3),
    ):
        with pytest.raises(ValueError):
            c.refresh(**args)
    assert len(calls) == 4


@pytest.mark.parametrize(
    "mode", ["cancel", "error", "wrong-request", "wrong-size", "wrong-topology", "stale-layout"]
)
def test_preparation_rejections_do_not_mutate_backend(mode):
    c, state, calls, prepared = harness()

    def prepare(request):
        if mode == "cancel":
            return None
        if mode == "error":
            raise RuntimeError("source failure")
        update = prepared(request)
        if mode == "wrong-request":
            return replace(update, request=replace(request, request_id=100))
        if mode == "wrong-size":
            return replace(
                update, layers=(replace(update.layers[0], image=np.zeros((8, 8, 4), np.uint8)),)
            )
        if mode == "wrong-topology":
            return replace(update, views2d=(replace(update.views2d[0], id="view:other"),))
        return replace(
            update, layout_snapshot=replace(update.layout_snapshot, snapshot_id="layout:stale")
        )

    c.subscribe(prepare)
    original = state["scene"]
    if mode == "cancel":
        assert c.refresh(expected_revision=0, source_generation=1) is None
    else:
        with pytest.raises((ValueError, RuntimeError)):
            c.refresh(expected_revision=0, source_generation=1)
    assert c.can_draw and state["scene"] is original and state["revision"] == 0
    assert calls == ["pause", "resume"]


def test_partial_commit_never_resumes_and_subscription_cleanup_is_owned():
    c, state, calls, prepared = harness()
    subscription = c.subscribe(prepared)
    state["fail"] = True
    with pytest.raises(RuntimeError, match="partial"):
        c.refresh(expected_revision=0, source_generation=1)
    assert c.state == "held" and not c.can_draw and state["revision"] == 0
    assert calls == ["pause", "apply", "hold"]
    subscription.close()
    subscription.close()
    c.close()
    c.close()
    assert calls == ["pause", "apply", "hold", "pause", "cleanup"]


def test_reentrant_and_cross_thread_mutation_are_rejected():
    c, state, calls, prepared = harness()
    errors = []

    def other_thread():
        try:
            c.refresh(expected_revision=0, source_generation=1)
        except RuntimeError as error:
            errors.append(str(error))

    thread = Thread(target=other_thread)
    thread.start()
    thread.join()
    assert errors and "owning GUI thread" in errors[0] and calls == []

    def prepare(request):
        with pytest.raises(RuntimeError, match="preparing"):
            c.refresh(expected_revision=0, source_generation=1)
        with pytest.raises(RuntimeError, match="during"):
            subscription.close()
        with pytest.raises(RuntimeError, match="during"):
            c.close()
        return prepared(request)

    subscription = c.subscribe(prepare)
    assert c.refresh(expected_revision=0, source_generation=1).revision == 1


def test_close_releases_source_owner_even_when_subscription_token_is_retained():
    c, state, calls, prepared = harness()

    class SourceOwner:
        def __call__(self, request):
            return prepared(request)

    source = SourceOwner()
    ref = weakref.ref(source)
    token = c.subscribe(source)
    del source
    assert ref() is not None
    c.close()
    gc.collect()
    assert ref() is None
    token.close()
