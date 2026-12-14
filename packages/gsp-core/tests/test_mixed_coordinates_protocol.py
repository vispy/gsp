"""Mixed authority, span profile, projection/inverse, query and retained boundaries."""

from dataclasses import replace
import json

import numpy as np
import pytest
from gsp.color_updates import color_scene_fingerprint
from gsp.retained import prepare_retained_2d_update
from gsp.scene import Scene
from gsp.protocol import (
    AspectPolicy,
    AspectAdjustable,
    CoordinateTransform,
    ViewKind,
    AxisScale,
    ClipScope,
    CoordinateChannel,
    CoordinateMapping2D,
    CoordinateSpace,
    Interpolation,
    LogicalPixelRect,
    Panel,
    PathVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    QueryContributionKind,
    QueryHit,
    QueryResult,
    QueryStatus,
    View2D,
    VisualAttachment,
    VisualTransformBinding,
    full_target_panel_layout,
    mixed_coordinate_capabilities,
    mixed_to_plot_pixels,
    mixed_from_plot_pixels,
)


XY = CoordinateMapping2D(CoordinateChannel.DATA, CoordinateChannel.PLOT_FRACTION)
YX = CoordinateMapping2D(CoordinateChannel.PLOT_FRACTION, CoordinateChannel.DATA)
PLOT = LogicalPixelRect(31.0, 47.0, 640.0, 320.0)


def path(mapping=XY, **changes):
    value = PathVisual(
        "path",
        np.array([[0.0, 0.0], [1.0, 1.0]], np.float64),
        (2,),
        np.array([[255, 0, 0, 255]], np.uint8),
        1.0,
        coordinate_space=CoordinateSpace.DATA,
        coordinate_mapping=mapping,
    )
    return replace(value, **changes)


def span(mapping=XY, **changes):
    points = np.array(
        [[0.0, 0.2], [1.0, 0.2], [1.0, 0.8], [0.0, 0.2], [1.0, 0.8], [0.0, 0.8]], np.float64
    )
    value = PrimitiveVisual(
        "span",
        PrimitiveTopology.TRIANGLE_LIST,
        points,
        np.array([255, 0, 0, 128], np.uint8),
        coordinate_mapping=mapping,
    )
    return replace(value, **changes)


def scene(visual, view=None, **attachment_changes):
    view = view or View2D("view", "panel")
    return Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(visual,),
        views2d=(view,),
        attachments=(VisualAttachment(visual.id, "panel", view.id, **attachment_changes),),
    )


def test_mapping_strict_detached_roundtrip_and_only_mixed_pairs():
    assert CoordinateMapping2D("data", "plot-fraction") == XY
    assert CoordinateMapping2D.from_dict(json.loads(json.dumps(XY.to_dict()))) == XY
    for a, b in (
        ("data", "data"),
        ("plot-fraction", "plot-fraction"),
        ("ndc", "data"),
        (0, "data"),
    ):
        with pytest.raises((TypeError, ValueError)):
            CoordinateMapping2D(a, b)
    for value in (
        {"x": "data", "y": "plot-fraction"},
        {**XY.to_dict(), "callback": "bad"},
        {**XY.to_dict(), "schema": "unknown"},
    ):
        with pytest.raises(ValueError):
            CoordinateMapping2D.from_dict(value)


@pytest.mark.parametrize("create", (path, span))
def test_mixed_visuals_preserve_source_order_and_reject_extra_transforms(create):
    visual = create()
    assert not visual.positions.flags.writeable
    positions = visual.positions.copy()
    np.testing.assert_array_equal(replace(visual).positions, positions)
    with pytest.raises(ValueError, match="extra visual transform"):
        replace(visual, transform=VisualTransformBinding.inline_affine(np.eye(3, dtype=np.float64)))
    with pytest.raises(ValueError, match="DATA and N x 2"):
        replace(visual, coordinate_space=CoordinateSpace.NDC)
    with pytest.raises(ValueError, match="DATA and N x 2"):
        replace(
            visual, positions=np.column_stack((visual.positions, np.zeros(len(visual.positions))))
        )
    with pytest.raises(TypeError, match="CoordinateMapping2D"):
        replace(visual, coordinate_mapping="data/fraction")


def test_rectangular_span_allows_each_diagonal_winding_and_face_order_without_reordering():
    corners = np.array([[2.0, -1.0], [1.0, -1.0], [1.0, 2.0], [2.0, 2.0]])
    for indices in ((0, 1, 2, 0, 2, 3), (0, 1, 3, 1, 2, 3), (3, 2, 0, 2, 1, 0), (1, 2, 3, 3, 0, 1)):
        positions = corners[list(indices)]
        actual = span(positions=positions)
        np.testing.assert_array_equal(actual.positions, positions)
    for positions in (
        corners[[0, 1, 2, 0, 1, 2]],  # duplicate faces, missing fourth corner
        corners[[0, 1, 2, 0, 1, 3]],  # shared outer edge, overlapping interiors
        corners[[0, 0, 2, 0, 2, 3]],  # degenerate triangle
        np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0.5, 1.0]]),
    ):
        with pytest.raises(ValueError, match="mixed span"):
            span(positions=positions)
    with pytest.raises(ValueError, match="unindexed"):
        span(indices=np.arange(6, dtype=np.int32))
    with pytest.raises(ValueError, match="uniform direct color"):
        span(colors=np.array([[255, 0, 0, 128]] * 5 + [[0, 0, 0, 128]], np.uint8))
    with pytest.raises(ValueError, match="unindexed"):
        span(topology=PrimitiveTopology.TRIANGLE_STRIP)


@pytest.mark.parametrize("mapping", (XY, YX))
@pytest.mark.parametrize("scale", (AxisScale(), AxisScale.log(), AxisScale.symlog()))
@pytest.mark.parametrize("reverse", (False, True))
def test_projection_and_inverse_bypass_fraction_scale_and_preserve_inversion(
    mapping, scale, reverse
):
    data_limits = (1.0, 100.0) if scale.kind.value == "log" else (-10.0, 10.0)
    if reverse:
        data_limits = data_limits[::-1]
    # The fraction channel has a nonlinear domain, but 0 and negative fractions
    # remain valid and independent of those source limits.
    view = View2D(
        "view",
        "panel",
        x_range=data_limits if mapping is XY else (1.0, 1000.0),
        y_range=(1.0, 1000.0) if mapping is XY else data_limits,
        x_scale=scale if mapping is XY else AxisScale.log(),
        y_scale=AxisScale.log() if mapping is XY else scale,
    )
    scaled = scale.forward(data_limits)
    data = scale.inverse(np.linspace(scaled[0], scaled[1], 5))
    fractions = np.array([-0.2, 0.0, 0.4, 1.0, 1.3])
    positions = np.column_stack((data, fractions) if mapping is XY else (fractions, data))
    for factor in (1.0, 2.0):
        plot = LogicalPixelRect(
            PLOT.x * factor, PLOT.y * factor, PLOT.width * factor, PLOT.height * factor
        )
        pixels = mixed_to_plot_pixels(mapping, positions, view, plot)
        expected = np.column_stack(
            (
                plot.x + (np.linspace(0, 1, 5) if mapping is XY else fractions) * plot.width,
                plot.y + (1 - (fractions if mapping is XY else np.linspace(0, 1, 5))) * plot.height,
            )
        )
        np.testing.assert_allclose(pixels, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            mixed_from_plot_pixels(mapping, pixels, view, plot), positions, rtol=1e-12, atol=1e-12
        )
    np.testing.assert_array_equal(positions[:, mapping.fraction_axis], fractions)


def test_large_origin_and_view_update_reproject_only_data_channel():
    view = View2D("view", "panel", x_range=(1e12, 1e12 + 1), y_range=(1.0, 100.0))
    positions = np.array([[1e12 + 0.25, 0.1], [1e12 + 0.75, 0.9]])
    pixels = mixed_to_plot_pixels(XY, positions, view, PLOT)
    restored = mixed_from_plot_pixels(XY, pixels, view, PLOT)
    np.testing.assert_array_equal(restored[:, 0], positions[:, 0])
    np.testing.assert_allclose(restored[:, 1], positions[:, 1], rtol=0, atol=1e-14)
    moved = mixed_to_plot_pixels(
        XY, positions, replace(view, x_range=(1e12 + 0.5, 1e12 + 1.5)), PLOT
    )
    np.testing.assert_array_equal(moved[:, 1], pixels[:, 1])
    np.testing.assert_allclose(moved[:, 0], pixels[:, 0] - PLOT.width / 2)


def test_scene_preflight_refuses_nonprimary_clipping_interpolation_and_data_scale_domain():
    value = path()
    for changes in (
        {"x_domain_id": "twin"},
        {"clip_scope": ClipScope.RENDER_TARGET},
        {"interpolation": Interpolation.DATA},
    ):
        with pytest.raises(ValueError, match="primary domains, CHORD and plot clipping"):
            scene(value, **changes)
    with pytest.raises(ValueError, match="scale domain"):
        scene(value, View2D("view", "panel", x_range=(1.0, 10.0), x_scale=AxisScale.log()))
    # The same zero in the fraction channel bypasses its log domain.
    scene(path(YX), View2D("view", "panel", x_range=(1.0, 10.0), x_scale=AxisScale.log()))


@pytest.mark.parametrize("scale", (AxisScale(), AxisScale.log(), AxisScale.symlog()))
def test_capabilities_are_separate_for_family_scale_and_query(scale):
    view = View2D("view", "panel", x_range=(1.0, 10.0), x_scale=scale)
    for visual, family in (
        (path(positions=np.array([[1.0, 0.0], [2.0, 1.0]])), "pathvisual"),
        (span(positions=span().positions + np.array([1.0, 0.0])), "primitivevisual.span"),
    ):
        required = mixed_coordinate_capabilities(visual, view, query=True)
        assert required == (
            f"{family}.mixed_coordinates.{scale.kind.value}.v1",
            "query.mixed_coordinates.v1",
        )
    assert mixed_coordinate_capabilities(path(None), view) == ()


def test_query_mapping_preserves_extension_slot_and_source_pair_without_data_pair():
    hit = QueryHit(
        QueryContributionKind.DATA,
        visual_id="path",
        visual_coordinate=(0.25, 30.0),
        coordinate_mapping=YX,
        extension_payload_kind="datoviz.native",
        extension_payload={"item": 7},
    )
    result = QueryResult(
        "q",
        QueryStatus.HIT,
        True,
        (120.0, 150.0),
        hits=(hit,),
        layout_snapshot_id="layout:1",
        view_snapshot_id="view:1",
    )
    assert result.coordinate_mapping == YX and result.visual_coordinate == (0.25, 30.0)
    assert result.data_coordinate is None
    assert result.extension_payload == {"item": 7}
    assert result.hits[0].coordinate_mapping == YX
    direct = QueryResult(
        "q",
        QueryStatus.HIT,
        True,
        (120.0, 150.0),
        visual_coordinate=(0.3, 40.0),
        coordinate_mapping=YX,
    )
    assert direct.hits[0].coordinate_mapping == YX
    for changes in (
        {"visual_coordinate": None},
        {"data_coordinate": (0.25, 30.0)},
        {"visual_coordinate": (float("nan"), 2.0)},
    ):
        with pytest.raises(ValueError):
            replace(hit, **changes)
    with pytest.raises(ValueError, match="must agree"):
        replace(result, coordinate_mapping=XY)
    with pytest.raises(ValueError, match="non-hit"):
        QueryResult(
            "q",
            QueryStatus.MISS,
            False,
            (0.0, 0.0),
            visual_coordinate=(0.2, 3.0),
            coordinate_mapping=YX,
        )


@pytest.mark.parametrize("create", (path, span))
def test_retained_updates_reject_mapping_changes_before_mutation(create):
    old = scene(create())
    moved = replace(old.visuals[0], positions=old.visuals[0].positions + np.array([0.1, 0.0]))
    updated = prepare_retained_2d_update(old, replace(old, visuals=(moved,)))
    assert updated.visuals[0].coordinate_mapping == XY
    for mapping in (YX, None):
        with pytest.raises(ValueError, match="cannot change coordinate_mapping"):
            prepare_retained_2d_update(
                old, replace(old, visuals=(replace(old.visuals[0], coordinate_mapping=mapping),))
            )
    assert old.visuals[0].coordinate_mapping == XY


def test_legacy_fingerprint_and_optional_none_are_preserved_but_mapping_is_hashed():
    old = scene(path(None))
    assert (
        color_scene_fingerprint(old)
        == "scene-color:sha256:36a55f8c34dbe831fd8a5e65687f093b77b0d2292fadd4ccd857ab17116edf44"
    )
    assert color_scene_fingerprint(scene(path(XY))) != color_scene_fingerprint(old)
    assert color_scene_fingerprint(scene(path(XY))) != color_scene_fingerprint(scene(path(YX)))


def test_mixed_query_coordinates_own_an_immutable_pair():
    pair = [0.25, 30.0]
    result = QueryResult(
        "q", QueryStatus.HIT, True, (10.0, 20.0), visual_coordinate=pair, coordinate_mapping=YX
    )
    pair[0] = 999.0
    assert result.visual_coordinate == (0.25, 30.0)
    assert result.hits[0].visual_coordinate == (0.25, 30.0)
    assert type(result.visual_coordinate) is tuple
    for pair in ((True, 1.0), (10**400, 1.0)):
        with pytest.raises(ValueError):
            QueryHit(QueryContributionKind.DATA, visual_coordinate=pair, coordinate_mapping=XY)


def test_mixed_unbound_views_and_nonfinite_fraction_values_fail_closed():
    value = path()
    with pytest.raises(ValueError, match="requires an attachment view_id"):
        Scene(
            "scene",
            (Panel("panel"),),
            full_target_panel_layout("panel"),
            visuals=(value,),
            views2d=(View2D("view", "panel"),),
            attachments=(VisualAttachment("path", "panel"),),
        )
    for number in (float("nan"), float("inf")):
        positions = value.positions.copy()
        positions[0, XY.fraction_axis] = number
        with pytest.raises(ValueError, match="positions must be finite"):
            replace(value, positions=positions)


def test_mixed_projected_views_are_refused():
    projected = View2D(
        "view",
        "panel",
        x_range=(0.0, 6.0),
        y_range=(0.0, 1.0),
        kind=ViewKind.VIEW2D_PROJECTED,
        aspect_policy=AspectPolicy.EQUAL,
        projection=CoordinateTransform.polar(),
    )
    with pytest.raises(ValueError, match="primary Cartesian View2D"):
        scene(path(), projected)
    with pytest.raises(ValueError, match="primary Cartesian View2D"):
        mixed_to_plot_pixels(XY, path().positions, projected, PLOT)


def test_mixed_uses_effective_aspect_limits_and_actual_resolved_plot_box():
    view = View2D(
        "view",
        "panel",
        x_range=(0.0, 4.0),
        y_range=(0.0, 4.0),
        aspect_policy=AspectPolicy.EQUAL,
        aspect_adjustable=AspectAdjustable.DATALIM,
    )
    # The 2:1 box expands DATA x to [-2,6]; fraction y stays plot anchored.
    source = np.array([[0.0, 0.0], [4.0, 1.0]])
    pixels = mixed_to_plot_pixels(XY, source, view, PLOT)
    np.testing.assert_allclose(
        pixels,
        [[PLOT.x + PLOT.width / 4, PLOT.y + PLOT.height], [PLOT.x + 3 * PLOT.width / 4, PLOT.y]],
    )
    np.testing.assert_allclose(mixed_from_plot_pixels(XY, pixels, view, PLOT), source)


def test_mixed_result_owns_hit_sequence_and_checks_first_hit_identity():
    hit = QueryHit(
        QueryContributionKind.DATA,
        visual_id="original",
        item_id=1,
        visual_family="pathvisual",
        visual_coordinate=(1.0, 2.0),
        coordinate_mapping=XY,
    )
    hits = [hit]
    result = QueryResult("q", QueryStatus.HIT, True, (0.0, 0.0), hits=hits)
    hits[0] = replace(hit, visual_id="other", coordinate_mapping=YX)
    assert result.hits == (hit,)
    assert result.hits[0].coordinate_mapping == result.coordinate_mapping
    for changes in ({"visual_id": "other"}, {"item_id": 9}, {"visual_family": "primitivevisual"}):
        with pytest.raises(ValueError, match="must agree"):
            QueryResult("q", QueryStatus.HIT, True, (0.0, 0.0), hits=(hit,), **changes)


@pytest.mark.parametrize("project", (mixed_to_plot_pixels, mixed_from_plot_pixels))
@pytest.mark.parametrize(
    "points",
    (
        np.array([[1.0 + 2j, 1.0]]),
        np.array([["1", "2"]]),
        np.array([[True, False]]),
        np.array([[1.0, object()]], dtype=object),
        [[True, 1.0]],
        [[1.0 + 0j, 2.0]],
    ),
)
def test_mixed_projection_rejects_lossy_or_nonnumeric_coordinates(project, points):
    with pytest.raises(ValueError, match="real numeric"):
        project(XY, points, View2D("view", "panel"), PLOT)
