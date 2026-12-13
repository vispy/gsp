"""Scalar bins, original contour identity and backend-independent guide plans."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from gsp import Scene
from gsp.protocol import (
    BoundaryNormalize,
    ColorbarAxisTransform,
    ColorbarBody,
    ColorbarBodyKind,
    ColorbarExtend,
    ColorbarGuide,
    ColorbarSpacing,
    ColorScale,
    ContourBandEnd,
    ContourBands,
    CoordinateSpace,
    ImageVisual,
    LinearNormalize,
    ListedPalette,
    Panel,
    PathVisual,
    PointVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    ScalarColorEncoding,
    ScalarColorSlot,
    ScalarColorDomain,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.protocol.color_mapping import (
    color_scale_key,
    guide_plan,
    inspect_scalar_color,
    map_scalar_value,
    map_scalar_values,
    requires_color_plan,
    scalar_query_payload,
)
from gsp.protocol.color_guides import guide_fraction

ROWS = np.array(
    [[255, 0, 0, 255], [255, 255, 0, 255], [0, 255, 0, 128], [0, 255, 255, 255], [0, 0, 255, 255]],
    dtype=np.uint8,
)
EDGES = np.array([1, 2, 10, 100.0], dtype=np.float64)


def scale(clip=False):
    return ColorScale(
        "scale:x", ListedPalette(ROWS), BoundaryNormalize(EDGES, np.array([0, 2, 4]), clip)
    )


def guide(**kwargs):
    return ColorbarGuide(
        "guide:x", "panel:x", "scale:x", body=ColorbarBody(ColorbarBodyKind.BINS), **kwargs
    )


def bands(**kwargs):
    return ContourBands("bands:x", EDGES, np.array([1.5, 6, 55.0]), **kwargs)


def triangle(ordinals=(0, 2), resource=None, indexed=False):
    resource = resource or bands()
    values = np.repeat([resource.representative(i) for i in ordinals], 3).astype(np.float64)
    positions = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    return PrimitiveVisual(
        "visual:x",
        PrimitiveTopology.TRIANGLE_LIST,
        positions,
        coordinate_space=CoordinateSpace.NDC,
        indices=np.arange(6, dtype=np.uint32) if indexed else None,
        color_encoding=ScalarColorEncoding(
            ScalarColorSlot.COLOR,
            values,
            "scale:x",
            domain=ScalarColorDomain.VERTEX,
            bands_id=resource.id,
            band_ordinals=np.array(ordinals),
        ),
    )


def scene(visual, resource=None, color_scale=None, guides=()):
    return Scene(
        "scene:x",
        (Panel("panel:x"),),
        full_target_panel_layout("panel:x"),
        visuals=(visual,),
        attachments=(VisualAttachment(visual.id, "panel:x"),),
        color_scales=(color_scale or scale(),),
        contour_bands=(resource or bands(),),
        colorbar_guides=guides,
    )


def test_half_open_edges_and_both_machine_neighbors():
    s = scale()
    for i, edge in enumerate(EDGES):
        for value in (np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf)):
            q = map_scalar_value(value, s)
            if value < EDGES[0]:
                assert q.special_color == "under"
            elif value >= EDGES[-1]:
                assert q.special_color == "over"
            else:
                ordinal = int(np.searchsorted(EDGES, value, side="right")) - 1
                assert q.bin_index == ordinal and q.lut_index == [0, 2, 4][ordinal]
            assert q.normalized_value_raw is None and q.normalized_value_clipped is None
    values = np.array([[0.5, 1, 2], [9, 10, 100.0]])
    assert np.array_equal(
        map_scalar_values(values, s),
        np.array([map_scalar_value(v, s).displayed_rgba for v in values.flat]).reshape(2, 3, 4),
    )


def test_one_bin_clipped_endpoint_uses_final_palette_row():
    s = replace(
        scale(), normalize=BoundaryNormalize(np.array([1.0, 2.0]), np.array([2]), clip=True)
    )
    assert [map_scalar_value(v, s).lut_index for v in (-1, 1, 1.5, 2, 3)] == [2, 2, 2, 4, 4]
    assert map_scalar_value(2, s).range_class.value == "over"
    assert map_scalar_value(-1, s).range_class.value == "under"
    assert requires_color_plan(s)


def test_normalization_extensions_are_independent_from_guide_body():
    norm = BoundaryNormalize(
        np.array([1.0, 2.0, 3.0]), np.array([1, 2]), extend=ColorbarExtend.BOTH
    )
    s = replace(scale(), normalize=norm)
    assert map_scalar_value(1.5, s).lut_index == 1
    assert map_scalar_value(3, s).special_color == "over"
    plan = guide_plan(s, guide())
    assert plan.low_fraction == plan.high_fraction == 0
    assert len(plan.colors) == 2
    with pytest.raises(ValueError, match="extensions"):
        replace(norm, clip=True)
    with pytest.raises(ValueError, match="palette"):
        replace(s, colormap=ListedPalette(ROWS[:3]))


@pytest.mark.parametrize(
    "bad",
    [
        dict(edges=np.array([1.0, 1.0, 2.0])),
        dict(edges=np.array([1.0, np.nan, 2.0])),
        dict(indices=np.array([0.0, 2.0, 4.0])),
        dict(indices=np.array([0, 2])),
        dict(indices=np.array([-1, 2, 4])),
        dict(clip=0),
        dict(extend="both"),
    ],
)
def test_boundary_validation_and_failed_replacement_preserve_original(bad):
    old = scale().normalize
    with pytest.raises((ValueError, TypeError)):
        replace(old, **bad)
    assert np.array_equal(old.edges, EDGES)


def test_boundary_ownership_serialization_and_cache_identity():
    s = scale()
    with pytest.raises(ValueError):
        s.normalize.edges.flags.writeable = True
    with pytest.raises(ValueError):
        s.normalize.indices.flags.writeable = True
    assert ColorScale.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    assert color_scale_key(s) != color_scale_key(
        replace(s, normalize=replace(s.normalize, indices=np.array([1, 2, 3])))
    )
    encoded = copy.deepcopy(s.to_dict())
    encoded["normalize"]["edges"][1] = False
    with pytest.raises(ValueError):
        ColorScale.from_dict(encoded)


def test_guide_uniform_proportional_interior_ticks_and_inversion():
    s = scale()
    for spacing, want in (
        (ColorbarSpacing.UNIFORM, [0, 1 / 3, 2 / 3, 1]),
        (ColorbarSpacing.PROPORTIONAL, [0, 1 / 99, 9 / 99, 1]),
    ):
        g = guide(spacing=spacing, ticks=(1, 2, 6, 10, 100))
        p = guide_plan(s, g)
        assert np.allclose(p.edges, want)
        assert np.array_equal(p.colors, ROWS[[0, 2, 4]])
        if spacing is ColorbarSpacing.UNIFORM:
            assert p.positions[2] == 0.5
        assert np.allclose(
            guide_fraction(s, replace(g, inverted=True), [1, 2, 100]),
            1 - guide_fraction(s, g, [1, 2, 100]),
        )
        assert np.allclose(guide_plan(s, replace(g, inverted=True)).positions, p.positions)
        assert guide_plan(s, replace(g, inverted=True)).inverted
        for array in (p.edges, p.colors, p.ticks, p.positions, p.markup, p.minor_positions):
            with pytest.raises(ValueError):
                array.flags.writeable = True
        assert ColorbarGuide.from_dict(json.loads(json.dumps(g.to_dict()))) == g
        with pytest.raises(ValueError, match="schema"):
            ColorbarGuide.from_dict(g.to_dict(), supported_schemas=("gsp.colorbar@0.1",))


def test_guide_continuous_cells_and_deterministic_defaults():
    s = replace(scale(), normalize=LinearNormalize(1, 100))
    g = replace(guide(), body=ColorbarBody())
    p = guide_plan(s, g)
    assert np.allclose(p.edges, np.linspace(0, 1, 6))
    assert np.array_equal(p.colors, ROWS)
    assert len(p.ticks) == 5 and p.labels == ("1", "25.75", "50.5", "75.25", "100")
    assert guide_plan(s, g).labels == p.labels
    assert g.to_dict()["schema"] == "gsp.colorbar@0.1"
    assert ColorbarGuide.from_dict(g.to_dict()) == g


def test_guide_rejects_wrong_scale_body_resource_ticks_and_collapsed_log():
    for g in (
        replace(guide(), color_scale_id="scale:other"),
        replace(guide(), body=ColorbarBody()),
        guide(ticks=(0, 1)),
    ):
        with pytest.raises(ValueError):
            guide_plan(scale(), g)
    g = replace(guide(), body=ColorbarBody(ColorbarBodyKind.BANDS, "bands:x"))
    with pytest.raises(ValueError):
        guide_plan(scale(), g)
    with pytest.raises(ValueError):
        guide_plan(scale(), guide(), bands=bands())
    with pytest.raises(ValueError):
        ColorbarGuide.from_dict({**guide().to_dict(), "silently_ignored": True})


def test_contour_band_identity_preserves_empty_levels_and_original_representative():
    resource = bands()
    visual = triangle()
    g = replace(
        guide(),
        body=ColorbarBody(ColorbarBodyKind.BANDS, resource.id),
        linked_visual_ids=(visual.id,),
    )
    result = scene(visual, guides=(g,))
    assert result.contour_bands == (resource,)
    plan = guide_plan(scale(), g, bands=resource)
    assert len(plan.colors) == 3  # Middle band intentionally has no triangles.
    assert ContourBands.from_dict(json.loads(json.dumps(resource.to_dict()))) == resource
    q = inspect_scalar_color(
        visual, {"scale:x": scale()}, index=1, bands={resource.id: resource}, scene_revision=9
    )
    assert q.source_value is None and q.representative_value == 55
    assert q.band_id == resource.id and q.band_ordinal == 2 and q.face_index == 1
    assert q.scene_revision == 9 and q.lut_index == 4
    assert (
        inspect_scalar_color(
            triangle(indexed=True), {"scale:x": scale()}, index=0, bands={resource.id: resource}
        ).band_ordinal
        == 0
    )


def test_contour_bands_can_have_different_extent_from_shared_scale():
    s = replace(scale(), normalize=LinearNormalize(0, 200))
    g = replace(guide(), body=ColorbarBody(ColorbarBodyKind.BANDS, "bands:x"))
    assert len(guide_plan(s, g, bands=bands()).colors) == 3
    assert scene(triangle(), color_scale=s).color_scales[0] == s


def test_contour_end_identity_and_validation():
    b = bands(low=ContourBandEnd("low", 0), high=ContourBandEnd("high", 200))
    assert b.representative(-1) == 0 and b.representative(3) == 200
    visual = triangle((-1, 3), b)
    assert scene(visual, resource=b)
    q = inspect_scalar_color(visual, {"scale:x": scale()}, index=0, bands={b.id: b})
    assert q.special_color == "under" and q.band_ordinal == -1
    with pytest.raises(ValueError):
        bands(low=ContourBandEnd("high", 200))
    with pytest.raises(ValueError):
        bands(low=ContourBandEnd("low", 1))
    with pytest.raises(ValueError):
        bands().representative(-1)


def test_contour_scene_refuses_mismatched_triples_ordinals_and_resource_links():
    v = triangle()
    e = v.color_encoding
    for changed in (
        replace(e, values=np.array([1.5, 1.5, 6, 55, 55, 55.0])),
        replace(e, band_ordinals=np.array([0])),
        replace(e, band_ordinals=np.array([0, 4])),
        replace(e, bands_id="bands:missing"),
    ):
        with pytest.raises(ValueError):
            scene(replace(v, color_encoding=changed))
    # Equal representatives do not allow indexed sharing between distinct bands.
    b = ContourBands("bands:x", np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0]))
    ev = replace(e, values=np.full(6, 2.0), band_ordinals=np.array([0, 1]))
    vv = replace(v, color_encoding=ev, indices=np.array([0, 1, 2, 0, 4, 5]))
    with pytest.raises(ValueError, match="alias"):
        scene(vv, resource=b)
    g = replace(
        guide(), body=ColorbarBody(ColorbarBodyKind.BANDS, "bands:x"), linked_visual_ids=(v.id,)
    )
    with pytest.raises(ValueError):
        scene(v, guides=(replace(g, color_scale_id="scale:missing"),))


def test_known_source_addresses_for_path_image_point_and_flat_triangle():
    s = scale()
    encoding = ScalarColorEncoding(ScalarColorSlot.COLOR, np.array([1.5, 20.0]), s.id)
    path = PathVisual(
        "visual:path",
        np.array([[0.0, 0.0], [1, 0], [0, 1], [1, 1]]),
        (2, 2),
        None,
        1,
        color_encoding=encoding,
    )
    point = PointVisual("visual:point", np.array([[0.0, 0.0], [1, 1]]), color_encoding=encoding)
    image = ImageVisual("visual:image", np.array([[1.5, 20.0]]), (0, 1, 0, 1), color_scale_id=s.id)
    for v, index in ((path, 1), (point, 1), (image, (0, 1))):
        q = inspect_scalar_color(v, {s.id: s}, index=index)
        assert q.source_value == 20 and q.lut_index == 4
    assert inspect_scalar_color(image, {s.id: s}, index=(0, 1)).texel == (0, 1)
    for v, index in ((path, -1), (point, 2), (image, (1, 0)), (image, 0)):
        with pytest.raises(ValueError):
            inspect_scalar_color(v, {s.id: s}, index=index)
    plain = replace(
        triangle(),
        color_encoding=replace(triangle().color_encoding, bands_id=None, band_ordinals=None),
    )
    assert inspect_scalar_color(plain, {s.id: s}, index=0).source_value == 1.5
    nonflat = replace(
        plain,
        color_encoding=replace(
            plain.color_encoding, values=np.array([1.0, 2.0, 3.0, 55, 55, 55.0])
        ),
    )
    with pytest.raises(ValueError, match="invent"):
        inspect_scalar_color(nonflat, {s.id: s}, index=0)


def test_boundary_query_never_invents_continuous_coordinates():
    s = scale()
    q = scalar_query_payload(
        s, map_scalar_value(2, s), visual_id="visual:x", item_kind="item", color_slot="color"
    )
    assert (
        q.bin_index == 1 and q.normalized_value_raw is None and q.normalized_value_clipped is None
    )


def test_guide_log_axis_is_independent_of_color_normalization():
    g = guide(
        spacing=ColorbarSpacing.PROPORTIONAL,
        axis_transform=ColorbarAxisTransform.LOG,
        ticks=(1, 10, 100),
    )
    p = guide_plan(scale(), g)
    assert np.allclose(p.positions, [0, 0.5, 1])
    uniform = replace(g, spacing=ColorbarSpacing.UNIFORM, ticks=(1, np.sqrt(2), 2, 100))
    assert np.allclose(guide_plan(scale(), uniform).positions, [0, 1 / 6, 1 / 3, 1])
    assert (
        guide_plan(scale(), replace(g, axis_transform=ColorbarAxisTransform.LINEAR)).positions[1]
        == 9 / 99
    )


def test_legacy_guide_json_can_omit_original_defaulted_fields():
    g = ColorbarGuide.from_dict(
        dict(schema="gsp.colorbar@0.1", id="guide:x", panel_id="panel:x", color_scale_id="scale:x")
    )
    assert g == ColorbarGuide("guide:x", "panel:x", "scale:x")
    assert g.body.kind is ColorbarBodyKind.CONTINUOUS
