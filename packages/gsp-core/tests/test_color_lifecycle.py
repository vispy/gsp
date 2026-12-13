"""Complete snapshot preflight, invalidation, revisions and measured guide queries."""

from dataclasses import replace

import numpy as np
import pytest

from gsp import Scene
from gsp.protocol import (
    COLOR_PLAN_CAPABILITY,
    COLORBAR_QUERY_V2_KIND,
    ColorbarGuide,
    ColorbarBody,
    ColorbarBodyKind,
    ColorbarEndShape,
    ColorbarExtend,
    ColorbarOrientation,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    GuideEnds,
    ImageVisual,
    LinearNormalize,
    ListedPalette,
    LogNormalize,
    Panel,
    PointVisual,
    QueryRequest,
    QueryCoordinateSpace,
    QueryScope,
    QueryHitPolicy,
    QueryPayload,
    QueryStatus,
    ScalarColorEncoding,
    ScalarColorSlot,
    TextMarkup,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.color_updates import (
    COLOR_SCENE_UPDATE_CAPABILITY,
    color_scene_fingerprint,
    prepare_color_scene_update,
    required_color_capabilities,
    validate_color_capabilities,
    validate_color_scene_update,
)
from gsp.protocol.color_guides import guide_query_result, guide_plan
from gsp.protocol.color_mapping import inspect_scalar_color
from gsp.protocol.text_markup import TEXT_MARKUP_MATHTEXT_CAPABILITY
from gsp.updates import prepare_point_update
from test_color_intervals import scale, guide, bands, triangle, scene


def legacy_scene():
    s = ColorScale("scale:x", ColorMapRef(ColorMapId.GRAY), LinearNormalize(1, 100))
    image = ImageVisual("visual:image", np.array([[1.0, 100.0]]), (0, 1, 0, 1), color_scale_id=s.id)
    g = ColorbarGuide("guide:x", "panel:x", s.id, linked_visual_ids=(image.id,), ticks=(1, 100))
    return Scene(
        "scene:x",
        (Panel("panel:x"),),
        full_target_panel_layout("panel:x"),
        visuals=(image,),
        attachments=(VisualAttachment(image.id, "panel:x"),),
        color_scales=(s,),
        colorbar_guides=(g,),
    )


def request(coordinate, **kwargs):
    return QueryRequest(
        "query:x",
        "panel:x",
        coordinate,
        coordinate_space=QueryCoordinateSpace.PANEL,
        scope=QueryScope.GUIDES,
        **kwargs,
    )


def test_source_cell_ids_preserve_paired_triangle_provenance():
    v = triangle()
    v = replace(v, color_encoding=replace(v.color_encoding, source_cell_ids=np.array([42, 42])))
    assert scene(v)
    for ordinal in (0, 1):
        q = inspect_scalar_color(v, {"scale:x": scale()}, index=ordinal, bands={"bands:x": bands()})
        assert q.item_id == 42 and q.face_index == ordinal and q.item_kind == "cell"
    with pytest.raises(ValueError):
        v.color_encoding.source_cell_ids.flags.writeable = True
    for ids in (np.array([-1, 1]), np.array([1]), np.array([1.0, 2.0])):
        with pytest.raises((ValueError, TypeError)):
            replace(v, color_encoding=replace(v.color_encoding, source_cell_ids=ids))
    encoding = replace(
        v.color_encoding, values=np.array([1.0, 2.0]), bands_id=None, band_ordinals=None
    )
    with pytest.raises(ValueError):
        PointVisual("visual:point", np.array([[0.0, 0.0], [1, 1]]), color_encoding=encoding)


@pytest.mark.parametrize("orientation", list(ColorbarOrientation))
@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("shape", list(ColorbarEndShape))
def test_measured_guide_query_checks_triangles_and_inversion(orientation, inverted, shape):
    g = replace(
        guide(),
        orientation=orientation,
        placement=None,
        inverted=inverted,
        ends=GuideEnds(ColorbarExtend.BOTH, shape, 0.1, 0.2),
    )
    authored = scene(triangle(), guides=(g,))
    rect = (
        (10.0, 20.0, 20.0, 100.0)
        if orientation is ColorbarOrientation.VERTICAL
        else (10.0, 20.0, 100.0, 20.0)
    )

    def xy(physical, cross):
        x, y, w, h = rect
        return (
            (x + cross * w, y + (1 - physical) * h)
            if orientation is ColorbarOrientation.VERTICAL
            else (x + physical * w, y + cross * h)
        )

    point = xy(0.5, 0.5)
    hit = guide_query_result(authored, request(point), body_rects={g.id: rect}, scene_revision=8)
    assert hit.status is QueryStatus.HIT and hit.extension_payload_kind == COLORBAR_QUERY_V2_KIND
    assert hit.extension_payload.scene_revision == 8 and hit.extension_payload.region == "body"
    assert hit.hits[0].contribution_kind.value == "guide"
    low_physical = 1.05 if inverted else -0.05
    hit = guide_query_result(authored, request(xy(low_physical, 0.5)), body_rects={g.id: rect})
    assert hit.status is QueryStatus.HIT and hit.extension_payload.region == "low"
    edge = guide_query_result(authored, request(xy(low_physical, 0.95)), body_rects={g.id: rect})
    assert edge.hit == (shape is ColorbarEndShape.RECTANGLE)
    assert (
        guide_query_result(authored, request(xy(-1, 0.5)), body_rects={g.id: rect}).status
        is QueryStatus.MISS
    )


def test_guide_query_frontmost_requested_payload_and_failure_diagnostics():
    a = replace(guide(), id="guide:first")
    b = replace(guide(), id="guide:last")
    authored = scene(triangle(), guides=(a, b))
    rects = {a.id: (10.0, 20.0, 20.0, 100.0), b.id: (10.0, 20.0, 20.0, 100.0)}
    q = guide_query_result(
        authored, request((20, 70), requested_payload=(QueryPayload.IDENTITY,)), body_rects=rects
    )
    assert (
        q.hit
        and q.extension_payload.guide_id == b.id
        and q.displayed_rgba is None
        and q.value is None
    )
    assert (
        guide_query_result(authored, request((20, 70)), body_rects={a.id: rects[a.id]}).status
        is QueryStatus.UNSUPPORTED
    )
    assert (
        guide_query_result(
            authored, request((20, 70), hit_policy=QueryHitPolicy.ALL), body_rects=rects
        ).status
        is QueryStatus.UNSUPPORTED
    )
    r = replace(request((20, 70)), coordinate_space=QueryCoordinateSpace.DATA)
    assert guide_query_result(authored, r, body_rects=rects).status is QueryStatus.UNSUPPORTED
    r = replace(r, coordinate_space=QueryCoordinateSpace.PANEL, scope=QueryScope.DATA)
    assert guide_query_result(authored, r, body_rects=rects).status is QueryStatus.UNSUPPORTED
    r = replace(request((20, 70)), requested_extension_payload_kinds=("unknown",))
    assert guide_query_result(authored, r, body_rects=rects).status is QueryStatus.UNSUPPORTED
    r = replace(request((20, 70)), panel_id="panel:missing")
    assert guide_query_result(authored, r, body_rects=rects).status is QueryStatus.INVALID
    assert (
        guide_query_result(authored, request((float("nan"), 70)), body_rects=rects).status
        is QueryStatus.INVALID
    )
    for rect in ((0, 0, 0, 1), (0, 0, 1, float("nan"))):
        assert (
            guide_query_result(
                authored, request((20, 70)), body_rects={a.id: rect, b.id: rect}
            ).status
            is QueryStatus.UNSUPPORTED
        )


def test_color_transaction_replaces_scale_size_mask_labels_and_revision_atomically():
    old = legacy_scene()
    before = color_scene_fingerprint(old)
    s = replace(
        old.color_scales[0],
        colormap=ListedPalette(
            np.array([[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 255]], dtype=np.uint8)
        ),
        normalize=LogNormalize(1, 100),
    )
    v = replace(
        old.visuals[0],
        valid=np.array([[False, True]]),
        invalid_reasons=np.array([[1, 0]], dtype=np.uint8),
    )
    g = replace(
        old.colorbar_guides[0],
        axis_transform=__import__("gsp").protocol.ColorbarAxisTransform.LOG,
        tick_labels=("low", "high"),
    )
    proposed = replace(old, color_scales=(s,), visuals=(v,), colorbar_guides=(g,))
    update = prepare_color_scene_update(old, proposed, expected_revision=4, current_revision=4)
    assert update.revision == 5 and update.base_revision == 4
    assert (
        update.affected_scale_ids == (s.id,)
        and update.affected_visual_ids == (v.id,)
        and update.affected_guide_ids == (g.id,)
    )
    assert (
        update.invalidate_layout and COLOR_SCENE_UPDATE_CAPABILITY in update.required_capabilities
    )
    assert update.scene is proposed and color_scene_fingerprint(old) == before
    validate_color_scene_update(update, old, current_revision=4)
    with pytest.raises(ValueError, match="stale"):
        validate_color_scene_update(update, proposed, current_revision=5)
    with pytest.raises(ValueError, match="invalidation"):
        validate_color_scene_update(
            replace(update, affected_visual_ids=()), old, current_revision=4
        )
    assert (
        inspect_scalar_color(
            update.scene.visuals[0], {s.id: s}, index=(0, 0), scene_revision=update.revision
        ).invalid_reason
        == "masked"
    )


def test_legacy_masks_and_labels_can_be_added_removed_without_changing_old_snapshot():
    old = legacy_scene()
    v = old.visuals[0]
    masked = replace(
        old,
        visuals=(replace(v, valid=np.array([[True, False]])),),
        colorbar_guides=(replace(old.colorbar_guides[0], tick_labels=("one", "hundred")),),
    )
    added = prepare_color_scene_update(old, masked, expected_revision=0, current_revision=0)
    removed = prepare_color_scene_update(added.scene, old, expected_revision=1, current_revision=1)
    assert added.revision == 1 and removed.revision == 2
    assert (
        removed.scene.colorbar_guides[0].tick_labels is None
        and removed.scene.visuals[0].valid is None
    )
    assert color_scene_fingerprint(removed.scene) == color_scene_fingerprint(old)
    no_op = prepare_color_scene_update(old, replace(old), expected_revision=2, current_revision=2)
    assert no_op.scene is old and no_op.revision == 2 and not no_op.affected_visual_ids
    assert not no_op.invalidate_queries and not no_op.invalidate_capture


def test_contour_geometry_and_shared_band_replacement_invalidate_linked_guide():
    visual = triangle()
    resource = bands()
    g = replace(
        guide(),
        body=ColorbarBody(ColorbarBodyKind.BANDS, resource.id),
        linked_visual_ids=(visual.id,),
    )
    old = scene(visual, guides=(g,))
    new_resource = replace(resource, representatives=np.array([1.25, 5.0, 50.0]))
    small = replace(
        visual,
        positions=visual.positions[:3],
        color_encoding=replace(
            visual.color_encoding,
            values=np.full(3, 50.0),
            band_ordinals=np.array([2]),
            source_cell_ids=np.array([77]),
        ),
    )
    proposed = replace(old, visuals=(small,), contour_bands=(new_resource,))
    update = prepare_color_scene_update(old, proposed, expected_revision=0, current_revision=0)
    assert update.affected_visual_ids == (visual.id,) and update.affected_guide_ids == (g.id,)
    assert len(guide_plan(scale(), g, bands=new_resource).colors) == 3
    q = inspect_scalar_color(
        small, {"scale:x": scale()}, index=0, bands={new_resource.id: new_resource}
    )
    assert q.item_id == 77 and q.face_index == 0 and q.band_ordinal == 2


def test_failed_update_and_stale_preflight_preserve_original_graph():
    old = legacy_scene()
    fingerprint = color_scene_fingerprint(old)
    for proposed in (
        replace(old, background_rgba=(0, 0, 0, 1)),
        replace(old, visuals=(replace(old.visuals[0], extent=(0, 2, 0, 2)),)),
        replace(old, color_scales=()),
    ):
        with pytest.raises(ValueError):
            prepare_color_scene_update(old, proposed, expected_revision=0, current_revision=0)
    with pytest.raises(ValueError, match="stale"):
        prepare_color_scene_update(old, old, expected_revision=0, current_revision=1)
    assert color_scene_fingerprint(old) == fingerprint


def test_fingerprint_includes_shapes_dtypes_masks_reasons_source_ids_and_tick_policy():
    old = legacy_scene()
    fingerprint = color_scene_fingerprint(old)
    variants = (
        replace(
            old, visuals=(replace(old.visuals[0], image=old.visuals[0].image.astype(np.float32)),)
        ),
        replace(old, visuals=(replace(old.visuals[0], valid=np.array([[True, True]])),)),
        replace(old, colorbar_guides=(replace(old.colorbar_guides[0], auto_ticks=False),)),
    )
    assert all(color_scene_fingerprint(value) != fingerprint for value in variants)
    v = triangle()
    base = scene(v)
    changed = replace(v, color_encoding=replace(v.color_encoding, source_cell_ids=np.array([0, 0])))
    assert color_scene_fingerprint(scene(changed)) != color_scene_fingerprint(base)
    assert color_scene_fingerprint(replace(old)) == fingerprint


def test_capability_audit_covers_new_fields_math_and_declared_limits():
    old = legacy_scene()
    assert required_color_capabilities(old) == ()
    validate_color_capabilities(old, supported=())
    masked = replace(old, visuals=(replace(old.visuals[0], valid=np.array([[True, False]])),))
    assert required_color_capabilities(masked) == (COLOR_PLAN_CAPABILITY,)
    with pytest.raises(ValueError, match="capabilities"):
        validate_color_capabilities(masked, supported=())
    validate_color_capabilities(masked, supported=(COLOR_PLAN_CAPABILITY,))
    with pytest.raises(ValueError, match="palette"):
        validate_color_capabilities(masked, supported=(COLOR_PLAN_CAPABILITY,), max_palette_rows=3)
    g = replace(
        old.colorbar_guides[0],
        tick_labels=(r"$1$", r"$100$"),
        tick_label_markups=(TextMarkup.MATHTEXT, TextMarkup.MATHTEXT),
        minor_ticks=tuple(np.linspace(2, 99, 257)),
    )
    math_scene = replace(old, colorbar_guides=(g,))
    assert TEXT_MARKUP_MATHTEXT_CAPABILITY in required_color_capabilities(math_scene)
    with pytest.raises(ValueError, match="minor ticks"):
        validate_color_capabilities(
            math_scene,
            supported=(COLOR_PLAN_CAPABILITY, TEXT_MARKUP_MATHTEXT_CAPABILITY),
            max_unlabeled_minor_ticks=256,
        )
    with pytest.raises(ValueError, match="labeled"):
        validate_color_capabilities(
            math_scene,
            supported=(COLOR_PLAN_CAPABILITY, TEXT_MARKUP_MATHTEXT_CAPABILITY),
            max_labeled_ticks=1,
        )


def test_legacy_point_frame_path_refuses_new_color_metadata():
    old = legacy_scene()
    s = old.color_scales[0]
    point = PointVisual(
        "visual:p",
        np.array([[0.0, 0.0], [1, 1]]),
        color_encoding=ScalarColorEncoding(ScalarColorSlot.COLOR, np.array([1.0, 100.0]), s.id),
    )
    authored = replace(
        old,
        visuals=(point,),
        attachments=(VisualAttachment(point.id, "panel:x"),),
        colorbar_guides=(),
    )
    updated = replace(
        point, color_encoding=replace(point.color_encoding, valid=np.array([True, False]))
    )
    with pytest.raises(ValueError, match="color-plan"):
        prepare_point_update(authored, updated)
    proposed = replace(authored, visuals=(updated,))
    assert (
        prepare_color_scene_update(
            authored, proposed, expected_revision=0, current_revision=0
        ).revision
        == 1
    )
    assert prepare_point_update(
        authored,
        replace(point, color_encoding=replace(point.color_encoding, values=np.array([2.0, 99.0]))),
    )


def test_blank_major_labels_still_count_against_native_major_slot_limits():
    old = legacy_scene()
    g = replace(
        old.colorbar_guides[0], ticks=tuple(np.linspace(1, 100, 17)), tick_labels=("",) * 17
    )
    with pytest.raises(ValueError, match="labeled"):
        validate_color_capabilities(
            replace(old, colorbar_guides=(g,)), supported=(), max_labeled_ticks=16
        )


def test_guide_query_rejects_unrecognized_standard_payload():
    authored = scene(triangle(), guides=(guide(),))
    r = replace(request((20, 70)), requested_payload=("unrecognized",))
    assert (
        guide_query_result(authored, r, body_rects={"guide:x": (10.0, 20.0, 20.0, 100.0)}).status
        is QueryStatus.UNSUPPORTED
    )


def test_plain_expanded_cell_query_uses_v2_even_with_legacy_named_scale():
    from gsp.protocol import ScalarColorQueryV2

    v = triangle()
    v = replace(
        v,
        color_encoding=replace(
            v.color_encoding, bands_id=None, band_ordinals=None, source_cell_ids=np.array([77, 77])
        ),
    )
    s = legacy_scene().color_scales[0]
    q = inspect_scalar_color(v, {s.id: s}, index=1, scene_revision=12)
    assert isinstance(q, ScalarColorQueryV2)
    assert q.item_id == 77 and q.face_index == 1 and q.scene_revision == 12


def test_guide_inverse_endpoint_is_json_safe_at_maximum_binary64():
    import warnings
    from gsp.protocol import ColorbarAxisTransform
    from gsp.protocol.color_guides import guide_value

    old = legacy_scene()
    s = replace(old.color_scales[0], normalize=LogNormalize(1e-300, np.finfo(float).max))
    g = replace(old.colorbar_guides[0], ticks=(), axis_transform=ColorbarAxisTransform.LOG)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = guide_value(s, g, [0, 1])
    assert np.array_equal(values, [s.normalize.vmin, s.normalize.vmax])


def test_continuous_image_with_explicit_guide_bands_keeps_its_source():
    old = legacy_scene()
    body = ColorbarBody(ColorbarBodyKind.BANDS, "bands:x")
    bar = replace(old.colorbar_guides[0], body=body)
    scene = replace(old, contour_bands=(bands(),), colorbar_guides=(bar,))
    hit = inspect_scalar_color(scene.visuals[0], {"scale:x": scene.color_scales[0]}, index=(0, 1))
    assert hit.source_value == 100
    with pytest.raises(ValueError, match="band and scale"):
        replace(scene, visuals=(replace(scene.visuals[0], color_scale_id="scale:other"),))


def test_retained_named_linear_values_preserve_unclipped_semantics_only_with_default_extremes():
    from gsp.protocol import ExtremeColors

    old = legacy_scene()
    scale = replace(old.color_scales[0], normalize=LinearNormalize(1.0, 100.0, clip=False))
    point = PointVisual(
        "p",
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        color_encoding=ScalarColorEncoding(ScalarColorSlot.COLOR, np.array([1.0, 100.0]), scale.id),
    )
    scene = replace(
        old,
        visuals=(point,),
        attachments=(VisualAttachment(point.id, "panel:x"),),
        color_scales=(scale,),
        colorbar_guides=(),
    )
    changed = replace(
        point, color_encoding=replace(point.color_encoding, values=np.array([-2.0, 150.0]))
    )
    updated = prepare_point_update(scene, changed)
    assert updated.color_scales[0] is scale
    payload = inspect_scalar_color(updated.visuals[0], {scale.id: scale}, index=0)
    assert payload.source_value == -2 and payload.special_color == "under"
    for other in (
        replace(scale, extremes=ExtremeColors(under=(1, 2, 3, 255))),
        replace(scale, colormap=ListedPalette(np.array([[0, 0, 0, 255]], dtype=np.uint8))),
        replace(scale, normalize=LogNormalize(1.0, 100.0)),
    ):
        with pytest.raises(ValueError, match="color-plan"):
            prepare_point_update(replace(scene, color_scales=(other,)), changed)
