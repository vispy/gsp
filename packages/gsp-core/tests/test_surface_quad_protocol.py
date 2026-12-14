"""Atomic source quad geometry, ownership, transport, revision and fail-closed gates."""

from dataclasses import FrozenInstanceError, replace
import inspect
import json

import numpy as np
import pytest
from gsp.color_updates import color_scene_fingerprint
from gsp.scene import Scene
from gsp.protocol import (
    Camera3D,
    ClipScope,
    CoordinateSpace,
    DepthMode,
    FaceCulling,
    Interpolation,
    MeshShading,
    OrthographicProjection3D,
    Panel,
    QueryContributionKind,
    QueryHit,
    QueryResult,
    QueryStatus,
    StrokeJoin,
    SurfaceQuadVisual,
    SURFACE_QUAD_CAPABILITY,
    SURFACE_QUAD_QUERY_CAPABILITY,
    View2D,
    View3D,
    VisualAttachment,
    VisualFamily,
    full_target_panel_layout,
    negotiate_surface_quad_capabilities,
    prepare_surface_quad_replacement,
    surface_quad_required_capabilities,
)
from gsp.updates import prepare_visual_replacements


SQUARE = np.array(
    [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]], np.float64
)


def quad(**changes):
    fields = dict(
        id="surface",
        positions=SQUARE.copy(),
        fill_rgba8=np.array([[10, 20, 30, 255]], np.uint8),
        edge_rgba8=np.array([[0, 0, 0, 255]], np.uint8),
        widths_px=np.array([2.0], np.float64),
        polygon_ids=(7,),
    )
    fields.update(changes)
    return SurfaceQuadVisual(**fields)


def view3d():
    return View3D(
        "view",
        "panel",
        Camera3D((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        OrthographicProjection3D((-2.0, 2.0), (-2.0, 2.0), (0.1, 100.0)),
    )


def scene(visual=None, **attachment_changes):
    visual = visual or quad()
    return Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(visual,),
        views3d=(view3d(),),
        attachments=(VisualAttachment(visual.id, "panel", "view", **attachment_changes),),
    )


def test_exact_constructor_and_fixed_depth_material_properties():
    signature = inspect.signature(SurfaceQuadVisual)
    assert tuple(signature.parameters) == (
        "id",
        "positions",
        "fill_rgba8",
        "edge_rgba8",
        "widths_px",
        "polygon_ids",
        "join",
        "miter_limit",
        "revision",
        "order",
    )
    assert signature.parameters["join"].kind is inspect.Parameter.KEYWORD_ONLY
    visual = quad()
    assert visual.coordinate_space is CoordinateSpace.DATA and visual.transform is None
    assert visual.shading is MeshShading.UNLIT_RGBA and visual.face_culling is FaceCulling.NONE
    assert visual.depth_test is visual.depth_write is DepthMode.ENABLED
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        visual.depth_test = DepthMode.DISABLED


def test_surface_payloads_and_ids_are_owned_immutable_and_ring_disabling_keeps_provenance():
    positions = SQUARE.copy()
    fills, edges = np.array([[10, 20, 30, 255]], np.uint8), np.array([[0, 0, 0, 0]], np.uint8)
    widths = np.array([0.0], np.float64)
    ids = [2**63 - 1]
    visual = quad(
        positions=positions, fill_rgba8=fills, edge_rgba8=edges, widths_px=widths, polygon_ids=ids
    )
    positions[:] = 99
    fills[:] = 0
    edges[:] = 255
    widths[:] = 999
    ids[0] = 0
    np.testing.assert_array_equal(visual.positions, SQUARE)
    assert tuple(visual.fill_rgba8[0]) == (10, 20, 30, 255)
    assert visual.widths_px[0] == 0 and visual.edge_rgba8[0, 3] == 0
    assert visual.polygon_ids == (2**63 - 1,)
    for value in (visual.positions, visual.fill_rgba8, visual.edge_rgba8, visual.widths_px):
        assert not value.flags.writeable
        with pytest.raises(ValueError):
            value.flags.writeable = True
    # 4096 is a post-device-scale framebuffer stroke-width guard owned by adapters.
    assert quad(widths_px=np.array([10000.0])).widths_px[0] == 10000.0


@pytest.mark.parametrize(
    "changes",
    (
        {"positions": SQUARE.astype(np.float32)},
        {"positions": SQUARE.astype(complex)},
        {"positions": SQUARE.astype(bool)},
        {"positions": SQUARE[0]},
        {"positions": np.empty((0, 4, 3), np.float64)},
        {"positions": np.empty((65537, 4, 3), np.float64)},
        {"positions": np.zeros((1, 5, 3), np.float64)},
        {"fill_rgba8": np.array([10, 20, 30, 255], np.uint8)},
        {"fill_rgba8": np.array([[10, 20, 30, 254]], np.uint8)},
        {"fill_rgba8": np.array([[10.0, 20.0, 30.0, 255.0]])},
        {"edge_rgba8": np.array([[0, 0, 0, 1]], np.uint8)},
        {"widths_px": np.array([2.0], np.float32)},
        {"widths_px": np.array([-1.0])},
        {"widths_px": np.array([float("inf")])},
        {"widths_px": np.array([True])},
        {"widths_px": np.array([[2.0]])},
        {"polygon_ids": ()},
        {"polygon_ids": (True,)},
        {"polygon_ids": (-1,)},
        {"polygon_ids": (2**63,)},
        {"revision": True},
        {"revision": -1},
        {"revision": 2**63},
        {"join": "miter"},
        {"miter_limit": True},
        {"miter_limit": 0.0},
        {"miter_limit": 65.0},
        {"order": True},
        {"order": 1 + 0j},
        {"order": 10**400},
    ),
)
def test_surface_strict_shapes_types_counts_and_styles(changes):
    with pytest.raises((TypeError, ValueError)):
        quad(**changes)


@pytest.mark.parametrize("join", tuple(StrokeJoin))
@pytest.mark.parametrize("winding", (1, -1))
def test_both_windings_join_modes_and_stable_source_order(join, winding):
    positions = SQUARE[:, ::winding].copy()
    visual = quad(positions=positions, join=join)
    np.testing.assert_array_equal(visual.positions, positions)
    assert visual.join is join and visual.polygon_ids == (7,)


@pytest.mark.parametrize(
    "positions",
    (
        SQUARE[:, [0, 2, 1, 3]],
        SQUARE[:, [0, 1, 0, 3]],
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.25, 0.0], [0.0, 1.0, 0.0]]]),
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]),
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1e-8]]]),
        SQUARE + 1e20,
    ),
)
def test_source_geometry_refuses_crossing_concavity_degeneracy_warp_and_offset_collapse(positions):
    with pytest.raises(ValueError):
        quad(positions=positions.copy())


def test_strict_source_planarity_does_not_inherit_native_float32_tolerance():
    within = SQUARE.copy()
    within[0, 3, 2] = 16 * np.finfo(np.float64).eps
    quad(positions=within)
    beyond = SQUARE.copy()
    beyond[0, 3, 2] = 128 * np.finfo(np.float64).eps
    with pytest.raises(ValueError, match="nonplanar"):
        quad(positions=beyond)
    for scale in (1e-300, 1e300):
        quad(positions=SQUARE * scale)


def test_count_boundary_and_unique_polygon_ordinals():
    count = 65536
    positions = np.repeat(SQUARE, count, axis=0)
    fills = np.full((count, 4), 255, np.uint8)
    edges = np.zeros((count, 4), np.uint8)
    widths = np.zeros(count, np.float64)
    visual = SurfaceQuadVisual("many", positions, fills, edges, widths, tuple(range(count)))
    assert visual.positions.shape == (count, 4, 3)
    with pytest.raises(ValueError, match="unique"):
        SurfaceQuadVisual("many", positions, fills, edges, widths, (0,) * count)


def test_strict_json_roundtrip_preserves_wide_ids_revisions_and_rejects_lost_number_encodings():
    visual = quad(polygon_ids=(2**63 - 1,), revision=2**63 - 1, join=StrokeJoin.BEVEL)
    data = json.loads(json.dumps(visual.to_dict()))
    assert data["polygon_ids"] == ["9223372036854775807"]
    assert data["revision"] == "9223372036854775807"
    restored = SurfaceQuadVisual.from_dict(data)
    np.testing.assert_array_equal(restored.positions, visual.positions)
    assert restored.polygon_ids == visual.polygon_ids and restored.revision == visual.revision
    for changes in (
        {"unknown": True},
        {"schema": "gsp.mesh.v1"},
        {"polygon_ids": [2**63 - 1]},
        {"revision": 2**63 - 1},
        {"polygon_ids": ["01"]},
        {"revision": "9223372036854775808"},
        {"fill_rgba8": [[256, 0, 0, 255]]},
        {"positions": [[True] * 4]},
        {"widths_px": [True]},
    ):
        with pytest.raises((TypeError, ValueError)):
            SurfaceQuadVisual.from_dict({**data, **changes})


def test_scene_uses_explicit_three_dimensions_and_matching_plot_attachment():
    original = scene(z_order=9, visible=False)
    assert original.attachments[0].z_order == 9 and not original.attachments[0].visible
    for changes in (
        {"clip_scope": ClipScope.RENDER_TARGET},
        {"x_domain_id": "twin"},
        {"interpolation": Interpolation.DATA},
    ):
        with pytest.raises(ValueError, match="plot clipping, CHORD and no domain"):
            scene(**changes)
    with pytest.raises(ValueError, match="View3D"):
        Scene(
            "scene",
            (Panel("panel"),),
            full_target_panel_layout("panel"),
            visuals=(quad(),),
            views2d=(View2D("view", "panel"),),
            attachments=(VisualAttachment("surface", "panel", "view"),),
        )
    with pytest.raises(ValueError, match="requires an attachment view_id"):
        replace(original, attachments=(VisualAttachment("surface", "panel"),))


def test_surface_capabilities_are_resource_free_and_render_does_not_enable_queries():
    value = scene()
    assert surface_quad_required_capabilities(value) == (SURFACE_QUAD_CAPABILITY,)
    assert negotiate_surface_quad_capabilities(value, ())
    assert negotiate_surface_quad_capabilities(value, (SURFACE_QUAD_CAPABILITY,)) == ()
    assert (
        "disabled"
        in negotiate_surface_quad_capabilities(
            value, (SURFACE_QUAD_CAPABILITY, SURFACE_QUAD_QUERY_CAPABILITY), query=True
        )[0]
    )
    for family in (VisualFamily.SURFACE_QUAD, "surfacequad"):
        with pytest.raises(ValueError, match="query.surfacequad.v1 is unsupported"):
            QueryHit(QueryContributionKind.DATA, visual_id="surface", visual_family=family)
        with pytest.raises(ValueError, match="query.surfacequad.v1 is unsupported"):
            QueryResult(
                "q", QueryStatus.HIT, True, (0.0, 0.0), visual_id="surface", visual_family=family
            )


def test_whole_replacement_is_atomic_revisioned_and_partial_updates_remain_disabled():
    original = scene()
    digest = color_scene_fingerprint(original)
    assert prepare_surface_quad_replacement(original, replace(original.visuals[0])) is original
    replacement = quad(
        positions=SQUARE + np.array([0.0, 0.0, 0.5]),
        polygon_ids=(77,),
        revision=1,
        widths_px=np.array([3.0]),
        join=StrokeJoin.ROUND,
    )
    updated = prepare_surface_quad_replacement(original, replacement)
    assert updated.visuals == (replacement,) and updated.attachments == original.attachments
    assert color_scene_fingerprint(updated) != digest
    assert color_scene_fingerprint(original) == digest
    for bad in (replace(replacement, revision=0), replace(replacement, id="other")):
        with pytest.raises(ValueError):
            prepare_surface_quad_replacement(original, bad)
    with pytest.raises(ValueError, match="strictly newer"):
        prepare_surface_quad_replacement(updated, original.visuals[0])
    with pytest.raises(TypeError, match="PointVisual or ImageVisual"):
        prepare_visual_replacements(original, (replacement,))


def test_surface_value_equality_compares_arrays_without_ambiguous_truth_values():
    first, second = quad(), quad()
    assert first == second
    assert first != quad(widths_px=np.array([3.0]))
    assert first != object()
    restored = SurfaceQuadVisual.from_dict(first.to_dict())
    assert restored == first


def test_every_changed_source_or_style_field_requires_new_revision():
    original = scene()
    before = color_scene_fingerprint(original)
    changes = (
        {"polygon_ids": (99,)},
        {"fill_rgba8": np.array([[1, 2, 3, 255]], np.uint8)},
        {"edge_rgba8": np.array([[1, 2, 3, 0]], np.uint8)},
        {"widths_px": np.array([0.0])},
        {"join": StrokeJoin.BEVEL},
        {"miter_limit": 2.0},
        {"order": 9.0},
    )
    for change in changes:
        proposed = replace(original.visuals[0], **change)
        with pytest.raises(ValueError, match="strictly newer revision"):
            prepare_surface_quad_replacement(original, proposed)
        updated = prepare_surface_quad_replacement(original, replace(proposed, revision=1))
        assert updated.visuals[0].revision == 1
    assert color_scene_fingerprint(original) == before
    with pytest.raises(ValueError, match="unknown panel_id"):
        replace(original, views3d=(replace(view3d(), panel_id="other"),))


@pytest.mark.parametrize("family", (VisualFamily.SURFACE_QUAD, "surfacequad"))
@pytest.mark.parametrize("status", (QueryStatus.HIT, "hit"))
def test_surface_top_level_family_cannot_bypass_query_refusal_with_ordinary_explicit_hits(
    family, status
):
    ordinary = QueryHit(
        QueryContributionKind.DATA, visual_id="mesh", visual_family=VisualFamily.MESH
    )
    with pytest.raises(ValueError, match="query.surfacequad.v1 is unsupported"):
        QueryResult(
            "q",
            status,
            True,
            (0.0, 0.0),
            visual_id="surface",
            visual_family=family,
            hits=(ordinary,),
        )


@pytest.mark.parametrize("status", (QueryStatus.UNSUPPORTED, "unsupported"))
def test_surface_query_refusal_preserves_ordinary_hits_and_honest_unsupported_responses(status):
    ordinary = QueryHit(
        QueryContributionKind.DATA, visual_id="mesh", visual_family=VisualFamily.MESH
    )
    result = QueryResult("q", QueryStatus.HIT, True, (0.0, 0.0), hits=(ordinary,))
    assert result.visual_family is VisualFamily.MESH and result.hits == (ordinary,)
    unsupported = QueryResult(
        "q",
        status,
        False,
        (0.0, 0.0),
        diagnostic="query.surfacequad.v1 is disabled",
    )
    assert not unsupported.hit and not unsupported.hits
