"""Contract for typed point/image replacements in frames (scene.frame_data_updates.v1).

A SOURCE frame at a strictly newer source generation may replace the values of
existing visible PointVisual/ImageVisual objects together with views and layers.
Every replacement is validated, and the adapter preflight runs on the complete
updated scene, before the first backend mutation. Empty replacements keep the
exact visuals tuple and the legacy generation semantics. These tests use a fake
adapter only; adapter traffic counters are tested by the adapters.
"""

from dataclasses import fields, replace
import gc
import inspect
import weakref

import numpy as np
import pytest

import gsp
from gsp import FrameOutcomeStatus, FrameReason, FrameUpdate, Scene
from gsp.frames import FrameCoordinator, initial_frame_layout
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    FigureImageLayer,
    FigureLayerPhase,
    ImageColormap,
    ImageInterpolation,
    ImageOrigin,
    ImageVisual,
    Panel,
    PixelVisual,
    PointVisual,
    ScalarColorDomain,
    ScalarColorEncoding,
    ScalarColorSlot,
    View2D,
    VisualAttachment,
    VisualTransformBinding,
    full_target_panel_layout,
)

DATA = CoordinateSpace.DATA


def f32(values):
    return np.asarray(values, dtype=np.float32)


def u8(values):
    return np.asarray(values, dtype=np.uint8)


def data_scene():
    """One 2D panel with every replacement-relevant visual kind."""
    visuals = (
        PointVisual(
            "visual:points",
            f32([[0, 0], [1, 1], [2, 0]]),
            u8([[255, 0, 0, 255]] * 3),
            sizes=4.0,
            coordinate_space=DATA,
        ),
        PointVisual(
            "visual:scalar",
            f32([[0, 1], [1, 0]]),
            sizes=f32([3, 5]),
            coordinate_space=DATA,
            color_encoding=ScalarColorEncoding(ScalarColorSlot.COLOR, f32([0, 1]), "scale:main"),
        ),
        ImageVisual("visual:image", np.zeros((2, 3, 4), np.uint8), (0, 3, 0, 2), DATA),
        ImageVisual(
            "visual:gray",
            np.zeros((2, 3), np.float32),
            (0, 3, 0, 2),
            DATA,
            colormap=ImageColormap.GRAY,
            clim=(0.0, 1.0),
        ),
        PixelVisual("visual:pixels", f32([[0, 0]]), u8([[0, 0, 255, 255]])),
        PointVisual("visual:hidden", f32([[0, 0]]), u8([[0, 255, 0, 255]]), coordinate_space=DATA),
    )
    return Scene(
        "scene:data",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        visuals=visuals,
        views2d=(View2D("view:main", "panel:main"),),
        attachments=tuple(
            VisualAttachment(v.id, "panel:main", "view:main", visible=v.id != "visual:hidden")
            for v in visuals
        ),
        canvas_size=CanvasSize.reference_px(20, 16),
        figure_layers=(
            FigureImageLayer(
                "layer:under", np.zeros((16, 20, 4), np.uint8), FigureLayerPhase.UNDERLAY
            ),
        ),
    )


def visual(scene, visual_id):
    return next(v for v in scene.visuals if v.id == visual_id)


def harness(*, data_updates=True, preflight=None):
    """Fake adapter in the style of test_frame_coordinator.harness()."""
    scene = data_scene()
    state = dict(
        scene=scene,
        revision=0,
        layout=initial_frame_layout(scene, scene.canvas_size.resolve()),
        fail=None,
        applied=[],
    )
    del scene  # the harness must not keep the initial snapshot alive
    calls = []

    def apply(updated, canvas, layout):
        calls.append("apply")
        if state["fail"] == "apply":
            raise RuntimeError("partial backend failure")
        # Fake adapter diff by identity, the same rule real adapters use.
        old = state["scene"].visuals
        state["applied"].append(
            tuple(new.id for new, prev in zip(updated.visuals, old, strict=True) if new is not prev)
        )
        state["layout"] = layout

    def accept(updated):
        calls.append("accept")
        if state["fail"] == "accept":
            raise RuntimeError("accept failure")
        state["scene"] = updated
        state["revision"] += 1
        return state["revision"]

    def run_preflight(updated):
        calls.append("preflight")
        if preflight is not None:
            preflight(updated)

    kwargs = {} if data_updates is None else dict(data_updates=data_updates)
    coordinator = FrameCoordinator(
        current=lambda: (state["scene"], state["revision"], state["layout"]),
        resolve=lambda size: size.resolve(),
        apply=apply,
        accept=accept,
        pause=lambda: calls.append("pause"),
        resume=lambda: calls.append("resume"),
        hold=lambda: calls.append("hold"),
        cleanup=lambda: calls.append("cleanup"),
        preflight=run_preflight,
        **kwargs,
    )
    return coordinator, state, calls


def update_for(request, visuals=(), **kwargs):
    c = request.resolved_canvas
    layer = FigureImageLayer(
        "layer:under",
        np.zeros((c.framebuffer_height, c.framebuffer_width, 4), np.uint8),
        FigureLayerPhase.UNDERLAY,
    )
    return FrameUpdate.from_request(request, (layer,), visuals=visuals, **kwargs)


def preparer(make_visuals, requests=None):
    """Build replacements from the request-time accepted scene, like a source controller."""

    def prepare(request):
        if requests is not None:
            requests.append(request)
        return update_for(request, make_visuals())

    return prepare


def observed(c, calls, action=None):
    outcomes = []

    def on_outcome(outcome):
        calls.append(f"outcome:{outcome.status.value}")
        outcomes.append((outcome, c.state))
        if action is not None:
            action(outcome)

    return on_outcome, outcomes


def moved_points(scene, dx=1.0):
    old = visual(scene, "visual:points")
    return replace(old, positions=old.positions + np.float32(dx))


def repainted_image(scene, value=200):
    old = visual(scene, "visual:image")
    return replace(old, image=np.full(old.image.shape, value, np.uint8), extent=(1, 4, -1, 1))


# ---------------------------------------------------------------------------
# Public surface and backward compatibility
# ---------------------------------------------------------------------------


def test_public_capability_types_and_signatures():
    from gsp import frames, updates

    assert frames.FRAME_DATA_UPDATES_CAPABILITY == "scene.frame_data_updates.v1"
    assert gsp.FRAME_DATA_UPDATES_CAPABILITY == frames.FRAME_DATA_UPDATES_CAPABILITY
    assert "FRAME_DATA_UPDATES_CAPABILITY" in gsp.__all__
    assert frames.FrameDataVisual == PointVisual | ImageVisual
    assert callable(updates.prepare_visual_replacements)
    names = [f.name for f in fields(FrameUpdate)]
    assert names == ["request", "layers", "views2d", "layout_snapshot", "visuals"]
    assert fields(FrameUpdate)[-1].default == ()
    parameter = inspect.signature(FrameUpdate.from_request).parameters["visuals"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default == ()
    params = inspect.signature(FrameCoordinator).parameters
    assert params["data_updates"].default is False
    assert params["preflight"].default is None


def test_legacy_four_field_update_and_from_request_keep_visual_identity():
    c, state, calls = harness(data_updates=None)  # constructor default: opted out
    original = state["scene"].visuals
    built = []

    def prepare(request):
        legacy = update_for(request)
        positional = FrameUpdate(request, legacy.layers, legacy.views2d, legacy.layout_snapshot)
        plain = FrameUpdate.from_request(request, legacy.layers)
        assert positional.visuals == () and plain.visuals == ()
        built.append(positional)
        return positional

    c.subscribe(prepare)
    receipt = c.refresh(expected_revision=0, source_generation=1)
    assert receipt.source_generation == 1 and c.source_generation == 1
    assert built and state["scene"].visuals is original
    assert calls == ["pause", "preflight", "apply", "accept", "resume"]


@pytest.mark.parametrize("reason", list(FrameReason))
def test_empty_frames_retain_the_exact_visuals_tuple_and_objects(reason):
    c, state, calls = harness()
    original = state["scene"].visuals
    seen = []
    c.subscribe(preparer(tuple), on_outcome=lambda outcome: seen.append(outcome.status))
    size = CanvasSize.reference_px(32, 24) if reason is FrameReason.RESIZE else None
    view = replace(state["scene"].views2d[0], x_range=(-2.0, 5.0))
    receipt = c.refresh(
        expected_revision=0, source_generation=0, reason=reason, canvas_size=size, views2d=(view,)
    )
    assert receipt.revision == 1 and seen == [FrameOutcomeStatus.COMMITTED]
    accepted = state["scene"]
    assert accepted.visuals is original
    assert state["applied"] == [()]  # the fake adapter sees no changed visual
    assert accepted.views2d == (view,)
    if reason is FrameReason.RESIZE:
        assert accepted.figure_layers[0].image.shape == (24, 32, 4)


@pytest.mark.parametrize("reason", [FrameReason.NAVIGATION, FrameReason.RESIZE])
def test_empty_non_source_frames_keep_legacy_generation_semantics(reason):
    """Core does not pin NAVIGATION/RESIZE to the accepted generation (controller does)."""
    c, state, calls = harness()
    c.subscribe(preparer(tuple))
    c.refresh(expected_revision=0, source_generation=3, reason=reason)
    assert c.source_generation == 3
    receipt = c.refresh(expected_revision=1, source_generation=3, reason=reason)
    assert receipt.source_generation == 3
    receipt = c.refresh(expected_revision=2, source_generation=5, reason=reason)
    assert receipt.source_generation == 5 and c.source_generation == 5
    with pytest.raises(ValueError):
        c.refresh(expected_revision=3, source_generation=4, reason=reason)
    assert calls.count("apply") == 3


# ---------------------------------------------------------------------------
# Accepted SOURCE replacements
# ---------------------------------------------------------------------------


def test_source_point_and_image_replacement_commits_atomically():
    seen = []
    c, state, calls = harness(preflight=seen.append)
    before = state["scene"]
    original = before.visuals
    points, image = moved_points(before), repainted_image(before)
    scalar_old = visual(before, "visual:scalar")
    scalar = replace(
        scalar_old,
        sizes=f32([7, 9]),
        color_encoding=replace(scalar_old.color_encoding, values=f32([0.25, 0.75])),
    )
    on_outcome, outcomes = observed(c, calls)
    c.subscribe(preparer(lambda: (image, points, scalar)), on_outcome=on_outcome)
    receipt = c.refresh(expected_revision=0, source_generation=1)
    assert calls == ["pause", "preflight", "apply", "accept", "outcome:committed", "resume"]
    assert receipt.source_generation == 1 and c.source_generation == 1
    ((outcome, observed_state),) = outcomes
    assert outcome.receipt == receipt and observed_state == "committing"
    accepted = state["scene"]
    assert [v.id for v in accepted.visuals] == [v.id for v in original]
    by_id = {v.id: v for v in accepted.visuals}
    assert by_id["visual:points"] is points
    assert by_id["visual:image"] is image and by_id["visual:image"].extent == (1, 4, -1, 1)
    assert by_id["visual:scalar"] is scalar
    for unchanged in ("visual:gray", "visual:pixels", "visual:hidden"):
        assert by_id[unchanged] is visual(before, unchanged)
    assert accepted.attachments is before.attachments
    assert state["applied"] == [("visual:points", "visual:scalar", "visual:image")]
    # Preflight saw the complete scene that was then applied and accepted.
    assert len(seen) == 1 and seen[0] is accepted
    # The previous snapshot is untouched.
    assert before.visuals is original
    np.testing.assert_array_equal(visual(before, "visual:points").positions[0], [0, 0])


def test_point_value_dtype_change_is_not_structural():
    c, state, calls = harness()
    old = visual(state["scene"], "visual:points")
    new = replace(old, positions=old.positions.astype(np.float64) * 2)
    c.subscribe(preparer(lambda: (new,)))
    c.refresh(expected_revision=0, source_generation=1)
    assert visual(state["scene"], "visual:points") is new


def test_prepare_visual_replacements_is_pure_and_preserves_order_and_identity():
    from gsp.updates import prepare_visual_replacements

    scene = data_scene()
    original = scene.visuals
    image, points = repainted_image(scene), moved_points(scene)
    result = prepare_visual_replacements(scene, (image, points))
    assert type(result) is tuple
    assert [v.id for v in result] == [v.id for v in original]
    assert result[0] is points and result[2] is image
    assert all(
        new is old
        for new, old in zip(result, original, strict=True)
        if new.id
        not in {
            points.id,
            image.id,
        }
    )
    assert scene.visuals is original and original[0] is not points
    assert prepare_visual_replacements(scene, ()) is original


# ---------------------------------------------------------------------------
# Rejections: FAILED, resumed, never applied, generation unchanged
# ---------------------------------------------------------------------------


class SubPoint(PointVisual):
    __slots__ = ()


def _as_subclass(point):
    return SubPoint(**{f.name: getattr(point, f.name) for f in fields(PointVisual)})


def _scalar(scene, **changes):
    old = visual(scene, "visual:scalar")
    return replace(old, **changes)


def _point(scene, **changes):
    return replace(visual(scene, "visual:points"), **changes)


def _image(scene, **changes):
    return replace(visual(scene, "visual:image"), **changes)


INVALID = {
    "list-container": lambda s: [moved_points(s)],
    "not-a-visual": lambda s: ("visual:points",),
    "unknown-id": lambda s: (replace(moved_points(s), id="visual:unknown"),),
    "duplicate-id": lambda s: (moved_points(s, 1.0), moved_points(s, 2.0)),
    "same-object": lambda s: (visual(s, "visual:points"),),
    "subclass": lambda s: (_as_subclass(moved_points(s)),),
    "other-visual-type": lambda s: (
        replace(visual(s, "visual:pixels"), colors=u8([[1, 2, 3, 255]])),
    ),
    "point-to-image": lambda s: (replace(visual(s, "visual:image"), id="visual:points"),),
    "image-to-point": lambda s: (replace(moved_points(s), id="visual:image"),),
    "hidden-attachment": lambda s: (replace(visual(s, "visual:hidden"), positions=f32([[1, 1]])),),
    "point-count": lambda s: (
        _point(s, positions=f32([[0, 0], [1, 1]]), colors=u8([[0, 0, 0, 255]] * 2)),
    ),
    "point-dimension": lambda s: (_point(s, positions=np.zeros((3, 3), np.float32)),),
    "point-space": lambda s: (_point(s, coordinate_space=CoordinateSpace.NDC),),
    "point-transform": lambda s: (
        _point(s, transform=VisualTransformBinding.inline_affine(np.eye(3))),
    ),
    "point-colors-to-scalar": lambda s: (
        _point(
            s,
            colors=None,
            color_encoding=ScalarColorEncoding(ScalarColorSlot.COLOR, f32([0, 1, 2]), "scale:main"),
        ),
    ),
    "point-scalar-to-colors": lambda s: (
        _scalar(s, colors=u8([[0, 0, 0, 255]] * 2), color_encoding=None),
    ),
    "point-color-scale-id": lambda s: (
        _scalar(
            s,
            color_encoding=replace(
                visual(s, "visual:scalar").color_encoding, color_scale_id="scale:other"
            ),
        ),
    ),
    "point-color-domain": lambda s: (
        _scalar(
            s,
            color_encoding=replace(
                visual(s, "visual:scalar").color_encoding, domain=ScalarColorDomain.ITEM
            ),
        ),
    ),
    "point-sizes-scalar-to-array": lambda s: (_point(s, sizes=f32([1, 2, 3])),),
    "point-sizes-array-to-scalar": lambda s: (_scalar(s, sizes=4.0),),
    "image-shape": lambda s: (_image(s, image=np.zeros((3, 3, 4), np.uint8)),),
    "image-transposed": lambda s: (_image(s, image=np.zeros((3, 2, 4), np.uint8)),),
    "image-dtype": lambda s: (_image(s, image=np.zeros((2, 3, 4), np.float32)),),
    "image-rgb": lambda s: (_image(s, image=np.zeros((2, 3, 3), np.uint8)),),
    "image-to-scalar": lambda s: (_image(s, image=np.zeros((2, 3), np.uint8)),),
    "image-space": lambda s: (_image(s, coordinate_space=CoordinateSpace.NDC),),
    "image-interpolation": lambda s: (_image(s, interpolation=ImageInterpolation.LINEAR),),
    "image-origin": lambda s: (_image(s, origin=ImageOrigin.LOWER),),
    "scalar-image": lambda s: (
        replace(visual(s, "visual:gray"), image=np.ones((2, 3), np.float32) / 2),
    ),
    "scalar-image-clim": lambda s: (replace(visual(s, "visual:gray"), clim=(0.0, 2.0)),),
    "scalar-image-scale-id": lambda s: (
        replace(visual(s, "visual:gray"), color_scale_id="scale:main"),
    ),
}


@pytest.mark.parametrize("case", sorted(INVALID))
def test_invalid_replacement_fails_before_backend_mutation(case):
    c, state, calls = harness()
    before = state["scene"]
    on_outcome, outcomes = observed(c, calls)
    c.subscribe(preparer(lambda: INVALID[case](before)), on_outcome=on_outcome)
    with pytest.raises((TypeError, ValueError)) as info:
        c.refresh(expected_revision=0, source_generation=1)
    ((outcome, _),) = outcomes
    assert outcome.status is FrameOutcomeStatus.FAILED and outcome.error is info.value
    assert calls == ["pause", "outcome:failed", "resume"]
    assert c.state == "ready" and c.can_draw
    assert state["scene"] is before and state["revision"] == 0 and c.source_generation == 0


@pytest.mark.parametrize("case", sorted(set(INVALID) - {"list-container"}))
def test_prepare_visual_replacements_rejects_without_side_effects(case):
    from gsp.updates import prepare_visual_replacements

    scene = data_scene()
    original = scene.visuals
    with pytest.raises((TypeError, ValueError)):
        prepare_visual_replacements(scene, INVALID[case](scene))
    assert scene.visuals is original


def test_one_invalid_replacement_rejects_the_whole_batch():
    c, state, calls = harness()
    before = state["scene"]
    batch = (
        moved_points(before),
        repainted_image(before),
        _image(before, image=np.zeros((4, 4, 4), np.uint8)),
    )
    c.subscribe(preparer(lambda: batch))
    with pytest.raises(ValueError):
        c.refresh(expected_revision=0, source_generation=1)
    assert calls == ["pause", "resume"] and state["scene"] is before
    assert state["applied"] == [] and c.source_generation == 0


@pytest.mark.parametrize("data_updates", [None, False])
def test_opted_out_coordinator_rejects_nonempty_visuals(data_updates):
    c, state, calls = harness(data_updates=data_updates)
    before = state["scene"]
    on_outcome, outcomes = observed(c, calls)
    c.subscribe(preparer(lambda: (moved_points(before),)), on_outcome=on_outcome)
    with pytest.raises(ValueError):
        c.refresh(expected_revision=0, source_generation=1)
    assert [o.status for o, _ in outcomes] == [FrameOutcomeStatus.FAILED]
    assert calls == ["pause", "outcome:failed", "resume"]
    assert state["scene"] is before and c.can_draw and c.source_generation == 0


# ---------------------------------------------------------------------------
# Generations: SOURCE and strictly newer for data, accepted-only advance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reason, generation",
    [
        (FrameReason.NAVIGATION, 1),
        (FrameReason.RESIZE, 1),
        (FrameReason.SOURCE, 0),
    ],
)
def test_visuals_require_source_reason_and_a_newer_generation(reason, generation):
    c, state, calls = harness()
    before = state["scene"]
    on_outcome, outcomes = observed(c, calls)
    c.subscribe(preparer(lambda: (moved_points(before),)), on_outcome=on_outcome)
    with pytest.raises(ValueError):
        c.refresh(expected_revision=0, source_generation=generation, reason=reason)
    assert [o.status for o, _ in outcomes] == [FrameOutcomeStatus.FAILED]
    assert calls == ["pause", "outcome:failed", "resume"]
    assert state["scene"] is before and c.source_generation == 0


def test_source_generation_monotonicity_across_data_and_view_frames():
    c, state, calls = harness()
    pending = {}
    c.subscribe(preparer(lambda: pending.pop("visuals", ())))

    def refresh(generation, reason=FrameReason.SOURCE, visuals=()):
        pending["visuals"] = visuals
        return c.refresh(
            expected_revision=state["revision"], source_generation=generation, reason=reason
        )

    assert refresh(3, visuals=(moved_points(state["scene"]),)).source_generation == 3
    assert c.source_generation == 3
    calls.clear()
    with pytest.raises(ValueError):
        refresh(2)  # stale: rejected before pause or the preparer
    assert calls == [] and "visuals" in pending
    pending.clear()
    with pytest.raises(ValueError):
        refresh(3, visuals=(moved_points(state["scene"]),))
    with pytest.raises(ValueError):
        refresh(3, FrameReason.NAVIGATION, visuals=(moved_points(state["scene"]),))
    assert refresh(3, FrameReason.NAVIGATION).source_generation == 3
    accepted = state["scene"]
    assert refresh(4, visuals=(moved_points(accepted),)).source_generation == 4
    assert visual(state["scene"], "visual:points") is not visual(accepted, "visual:points")
    assert c.source_generation == 4


def test_cancelled_data_frame_does_not_consume_a_generation():
    c, state, calls = harness()
    before = state["scene"]
    mode = {"cancel": True}

    def prepare(request):
        if mode.pop("cancel", False):
            return None
        return update_for(request, (moved_points(before),))

    c.subscribe(prepare)
    assert c.refresh(expected_revision=0, source_generation=1) is None
    assert c.source_generation == 0 and state["scene"] is before
    assert c.refresh(expected_revision=0, source_generation=1).source_generation == 1


# ---------------------------------------------------------------------------
# Preflight and backend failures
# ---------------------------------------------------------------------------


def test_preflight_sees_the_complete_scene_while_preparing():
    seen = []
    holder = {}

    def preflight(updated):
        c = holder["c"]
        seen.append((updated, c.state, c.can_draw))
        with pytest.raises(RuntimeError):
            c.refresh(expected_revision=0, source_generation=2)
        with pytest.raises(RuntimeError):
            c.close()

    c, state, calls = harness(preflight=preflight)
    holder["c"] = c
    before = state["scene"]
    points = moved_points(before)
    size = CanvasSize.reference_px(30, 20)
    view = replace(before.views2d[0], y_range=(-1.0, 3.0))
    c.subscribe(preparer(lambda: (points,)))
    c.refresh(expected_revision=0, source_generation=1, canvas_size=size, views2d=(view,))
    ((updated, phase, can_draw),) = seen
    assert phase != "committing" and phase != "ready" and not can_draw
    assert visual(updated, "visual:points") is points
    assert updated.views2d == (view,) and updated.canvas_size == size
    assert updated.figure_layers[0].image.shape == (20, 30, 4)
    assert updated is state["scene"]
    assert calls.index("preflight") < calls.index("apply")


def test_preflight_failure_is_failed_resumed_and_retryable():
    failure = RuntimeError("float32 conversion failed")
    attempts = []

    def preflight(updated):
        attempts.append(updated)
        if len(attempts) == 1:
            raise failure

    c, state, calls = harness(preflight=preflight)
    before = state["scene"]
    points = moved_points(before)
    on_outcome, outcomes = observed(c, calls)
    c.subscribe(preparer(lambda: (points,)), on_outcome=on_outcome)
    with pytest.raises(RuntimeError) as info:
        c.refresh(expected_revision=0, source_generation=1)
    assert info.value is failure
    ((outcome, _),) = outcomes
    assert outcome.status is FrameOutcomeStatus.FAILED and outcome.error is failure
    assert calls == ["pause", "preflight", "outcome:failed", "resume"]
    assert c.state == "ready" and state["scene"] is before and c.source_generation == 0
    calls.clear()
    receipt = c.refresh(expected_revision=0, source_generation=1)
    assert receipt.source_generation == 1 and visual(state["scene"], "visual:points") is points
    assert calls == ["pause", "preflight", "apply", "accept", "outcome:committed", "resume"]


@pytest.mark.parametrize("stage", ["apply", "accept"])
def test_backend_failure_with_visuals_holds_without_accepting(stage):
    c, state, calls = harness()
    before = state["scene"]
    on_outcome, outcomes = observed(c, calls)
    c.subscribe(preparer(lambda: (moved_points(before),)), on_outcome=on_outcome)
    state["fail"] = stage
    with pytest.raises(RuntimeError) as info:
        c.refresh(expected_revision=0, source_generation=1)
    ((outcome, observed_state),) = outcomes
    assert outcome.status is FrameOutcomeStatus.FAILED and outcome.error is info.value
    assert observed_state == "committing"
    assert calls[-2:] == ["outcome:failed", "hold"] and "resume" not in calls
    assert c.state == "held" and not c.can_draw
    assert state["scene"] is before and state["revision"] == 0 and c.source_generation == 0
    with pytest.raises(RuntimeError, match="held"):
        c.refresh(expected_revision=0, source_generation=1)


def test_base_change_during_preparation_is_detected_with_visuals():
    c, state, calls = harness()
    before = state["scene"]

    def prepare(request):
        state["scene"] = replace(before)  # a concurrent full render replaced the base
        return update_for(request, (moved_points(before),))

    c.subscribe(prepare)
    with pytest.raises(ValueError, match="base changed"):
        c.refresh(expected_revision=0, source_generation=1)
    assert "apply" not in calls and calls[0] == "pause" and calls[-1] == "resume"
    assert state["applied"] == [] and c.source_generation == 0 and c.can_draw


# ---------------------------------------------------------------------------
# Outcome observer semantics for data frames
# ---------------------------------------------------------------------------


def test_observer_cannot_reenter_during_a_data_frame():
    holder, rejected = {}, []

    def action(outcome):
        c = holder["c"]
        for attempt in (
            lambda: c.refresh(expected_revision=1, source_generation=2),
            holder["token"].close,
            c.close,
            lambda: c.subscribe(lambda request: None),
        ):
            with pytest.raises(RuntimeError):
                attempt()
            rejected.append(True)

    c, state, calls = harness()
    holder["c"] = c
    before = state["scene"]
    on_outcome, outcomes = observed(c, calls, action)
    holder["token"] = c.subscribe(preparer(lambda: (moved_points(before),)), on_outcome=on_outcome)
    receipt = c.refresh(expected_revision=0, source_generation=1)
    assert receipt.source_generation == 1 and len(rejected) == 4
    assert calls[-2:] == ["outcome:committed", "resume"] and c.can_draw and c.has_preparer


def test_observer_error_after_data_commit_holds_with_new_visuals_accepted():
    class ObserverError(Exception):
        pass

    def action(outcome):
        raise ObserverError("observer")

    c, state, calls = harness()
    before = state["scene"]
    points = moved_points(before)
    on_outcome, outcomes = observed(c, calls, action)
    c.subscribe(preparer(lambda: (points,)), on_outcome=on_outcome)
    with pytest.raises(ObserverError):
        c.refresh(expected_revision=0, source_generation=1)
    assert calls == ["pause", "preflight", "apply", "accept", "outcome:committed", "hold"]
    assert c.state == "held" and state["revision"] == 1
    assert visual(state["scene"], "visual:points") is points
    assert c.source_generation == 1  # accepted by the backend before the observer ran


# ---------------------------------------------------------------------------
# Array ownership and release
# ---------------------------------------------------------------------------


def test_replacement_arrays_are_owned_shared_once_and_old_payload_is_released():
    c, state, calls = harness()
    old_ref = weakref.ref(visual(state["scene"], "visual:points").positions)
    source = f32([[5, 5], [6, 6], [7, 7]])
    pending = {"points": _point(state["scene"], positions=source)}
    source[:] = -1  # the caller reuses its buffer after building the replacement
    c.subscribe(preparer(lambda: (pending["points"],)))
    c.refresh(expected_revision=0, source_generation=1)
    accepted = visual(state["scene"], "visual:points")
    points = pending.pop("points")
    assert accepted is points and accepted.positions is points.positions
    np.testing.assert_array_equal(accepted.positions, [[5, 5], [6, 6], [7, 7]])
    assert not accepted.positions.flags.writeable
    del points, accepted
    gc.collect()
    assert old_ref() is None  # the coordinator keeps no reference to the replaced payload


def test_rejected_and_failed_payloads_are_not_retained():
    attempts = {"n": 0}

    def preflight(updated):
        attempts["n"] += 1
        raise RuntimeError("preflight failed")

    c, state, calls = harness(preflight=preflight)
    holder = {}
    holder["batch"] = (moved_points(state["scene"]),)
    refs = [weakref.ref(holder["batch"][0].positions)]
    c.subscribe(preparer(lambda: holder["batch"]))
    try:
        c.refresh(expected_revision=0, source_generation=1)
    except RuntimeError:
        pass
    holder["batch"] = (_image(state["scene"], image=np.zeros((4, 4, 4), np.uint8)),)
    refs.append(weakref.ref(holder["batch"][0].image))
    try:
        c.refresh(expected_revision=0, source_generation=1)
    except ValueError:
        pass
    assert attempts["n"] == 1 and c.can_draw
    holder.clear()
    gc.collect()
    assert [ref() for ref in refs] == [None, None]
