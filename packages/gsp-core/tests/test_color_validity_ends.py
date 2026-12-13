"""Validity provenance and independently drawn color guide ends."""

import json
from dataclasses import replace

import numpy as np
import pytest

from gsp.protocol import (
    ColorGuideQueryV2,
    ColorbarBody,
    ColorbarBodyKind,
    ColorbarEndShape,
    ColorbarExtend,
    ColorbarGuide,
    ColorbarSpacing,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ContourBandEnd,
    ExtremeColors,
    GuideEnds,
    ImageVisual,
    LinearNormalize,
    ScalarColorEncoding,
    ScalarColorSlot,
    ScalarInvalidReason,
    PointVisual,
)
from gsp.protocol.color_mapping import (
    encoding_requires_color_plan,
    guide_plan,
    guide_requires_color_plan,
    image_requires_color_plan,
    inspect_scalar_color,
    map_scalar_value,
    map_scalar_values,
    scalar_query_payload,
)
from gsp.protocol.color_guides import guide_hit, guide_value, resolved_guide_ends
from test_color_intervals import scale, guide, bands, triangle, scene


def encoding(**kwargs):
    return ScalarColorEncoding(
        ScalarColorSlot.COLOR, np.array([-1.0, 0.0, 1.0]), "scale:x", **kwargs
    )


def test_owned_mask_reason_validation_and_default_validity():
    valid = np.array([True, False, False])
    reasons = np.array([0, 1, 2], dtype=np.uint8)
    e = encoding(valid=valid, invalid_reasons=reasons)
    valid[:] = False
    reasons[:] = 3
    assert e.valid.tolist() == [True, False, False]
    assert e.invalid_reasons.tolist() == [0, 1, 2]
    assert encoding().valid is None
    assert encoding_requires_color_plan(e) and not encoding_requires_color_plan(encoding())
    for a in (e.valid, e.invalid_reasons):
        with pytest.raises(ValueError):
            a.flags.writeable = True
    badcases = (
        dict(valid=np.array([1, 0, 1])),
        dict(valid=np.array([True])),
        dict(invalid_reasons=np.zeros(3, dtype=np.uint8)),
        dict(
            valid=np.array([True, False, False]),
            invalid_reasons=np.array([1, 1, 2], dtype=np.uint8),
        ),
        dict(
            valid=np.array([True, False, False]),
            invalid_reasons=np.array([0, 4, 2], dtype=np.uint8),
        ),
        dict(
            valid=np.array([True, True, False]), invalid_reasons=np.array([0, 0, 3], dtype=np.uint8)
        ),
    )
    for values in badcases:
        with pytest.raises((ValueError, TypeError)):
            encoding(**values)


def test_bad_mapping_precedes_clipping_and_applies_alpha_once():
    s = replace(scale(clip=True), extremes=ExtremeColors(bad=(10, 20, 30, 128)))
    result = map_scalar_value(-1, s, valid=False, alpha=0.5)
    assert not result.valid and result.source_value == -1 and result.invalid_reason == "masked"
    assert result.special_color == "bad" and result.lut_index is None and result.range_class is None
    assert result.normalized_value_raw is None and result.normalized_value_clipped is None
    assert np.allclose(result.displayed_rgba, np.array([10, 20, 30, 64]) / 255)
    q = scalar_query_payload(s, result, visual_id="visual:x", item_kind="item", color_slot="color")
    assert q.source_value == -1 and not q.valid
    assert json.dumps(q.to_dict(), allow_nan=False)
    nf = map_scalar_value(0, s, valid=False, invalid_reason=ScalarInvalidReason.NONFINITE)
    assert nf.source_value is None and nf.invalid_reason == "nonfinite"
    with pytest.raises(ValueError):
        map_scalar_value(0, s, valid=True, invalid_reason="masked")
    with pytest.raises(ValueError):
        map_scalar_value(0, s, valid=False, invalid_reason="unknown")


def test_vector_and_scalar_mask_parity_with_inert_overflow_payload():
    s = ColorScale(
        "scale:x",
        ColorMapRef(ColorMapId.GRAY),
        LinearNormalize(0, 1e-300),
        extremes=ExtremeColors(bad=(0, 0, 255, 255)),
    )
    values = np.array([0.0, 1e308, 1e-300])
    valid = np.array([True, False, True])
    reasons = np.array([0, 2, 0], dtype=np.uint8)
    rgba = map_scalar_values(values, s, valid=valid, invalid_reasons=reasons)
    want = [
        map_scalar_value(
            v, s, valid=bool(ok), invalid_reason=ScalarInvalidReason(int(reason))
        ).displayed_rgba
        for v, ok, reason in zip(values, valid, reasons)
    ]
    assert np.array_equal(rgba, want)


def test_image_and_point_address_inspection_retains_validity_identity():
    s = scale()
    valid = np.array([[False, False, True]])
    reasons = np.array([[1, 2, 0]], dtype=np.uint8)
    image = ImageVisual(
        "visual:image",
        np.array([[2.0, 0.0, 50.0]]),
        (0, 1, 0, 1),
        color_scale_id=s.id,
        valid=valid,
        invalid_reasons=reasons,
    )
    assert image_requires_color_plan(image)
    q = inspect_scalar_color(image, {s.id: s}, index=(0, 0), scene_revision=4)
    assert q.source_value == 2 and q.invalid_reason == "masked" and q.scene_revision == 4
    q = inspect_scalar_color(image, {s.id: s}, index=(0, 1))
    assert q.source_value is None and q.invalid_reason == "nonfinite"
    point = PointVisual(
        "visual:point",
        np.array([[0.0, 0.0], [1, 1], [2, 2]]),
        color_encoding=encoding(valid=valid[0], invalid_reasons=reasons[0]),
    )
    assert not inspect_scalar_color(point, {s.id: s}, index=0).valid
    with pytest.raises(ValueError, match="linked scalar"):
        replace(image, color_scale_id=None)
    with pytest.raises(ValueError):
        replace(image, valid=np.array([True, True, True]))


def test_triangle_masks_require_consistent_triples_and_preserve_band_ids():
    visual = triangle()
    e = replace(visual.color_encoding, valid=np.array([False, False, False, True, True, True]))
    visual = replace(visual, color_encoding=e)
    assert scene(visual)
    q = inspect_scalar_color(visual, {"scale:x": scale()}, index=0, bands={"bands:x": bands()})
    assert not q.valid and q.band_ordinal == 0 and q.representative_value == 1.5
    broken = replace(
        visual, color_encoding=replace(e, valid=np.array([False, True, False, True, True, True]))
    )
    with pytest.raises(ValueError, match="agree"):
        scene(broken)
    with pytest.raises(ValueError, match="agree"):
        inspect_scalar_color(broken, {"scale:x": scale()}, index=0, bands={"bands:x": bands()})


@pytest.mark.parametrize("side", list(ColorbarExtend))
@pytest.mark.parametrize("shape", list(ColorbarEndShape))
@pytest.mark.parametrize("inverted", [False, True])
def test_drawn_end_geometry_hit_and_inversion(side, shape, inverted):
    s = replace(scale(), extremes=ExtremeColors(under=(1, 2, 3, 255), over=(4, 5, 6, 128)))
    g = replace(
        guide(), ends=GuideEnds(side, shape, 0.1, 0.2), inverted=inverted, anchor_fraction=0.25
    )
    plan = guide_plan(s, g)
    assert plan.low_fraction == (0.1 if side in (ColorbarExtend.MIN, ColorbarExtend.BOTH) else 0)
    assert plan.high_fraction == (0.2 if side in (ColorbarExtend.MAX, ColorbarExtend.BOTH) else 0)
    assert plan.rectangular == (shape is ColorbarEndShape.RECTANGLE)
    assert guide_requires_color_plan(g)
    for canonical, region in ((-0.05, "low"), (1.1, "high")):
        physical = 1 - canonical if inverted else canonical
        q = guide_hit(s, g, physical, scene_revision=3)
        enabled = bool(plan.low_fraction if region == "low" else plan.high_fraction)
        assert (q is not None) == enabled
        if q:
            assert q.region == region and q.coordinate is None and q.interval_index is None
            assert q.scene_revision == 3
            assert ColorGuideQueryV2.from_dict(json.loads(json.dumps(q.to_dict()))) == q
    assert guide_hit(s, g, -1) is None and guide_hit(s, g, 2) is None
    assert ColorbarGuide.from_dict(json.loads(json.dumps(g.to_dict()))) == g


def test_body_hit_never_reclassifies_final_bin_edge_as_over():
    s = scale()
    q = guide_hit(s, guide(), 1)
    assert q.region == "body" and q.interval_index == 2 and q.coordinate == 100
    assert np.allclose(q.displayed_rgba, guide_plan(s, guide()).colors[-1] / 255)
    assert map_scalar_value(100, s).special_color == "over"
    for fraction in (0, 0.1, 0.5, 1):
        g = replace(guide(), inverted=True)
        assert guide_hit(s, g, fraction).coordinate == pytest.approx(
            float(guide_value(s, g, fraction))
        )


def test_end_colors_follow_clip_and_original_contour_representatives():
    s = replace(scale(clip=True), extremes=ExtremeColors(under=(1, 2, 3, 255), over=(4, 5, 6, 255)))
    from gsp.protocol import BoundaryNormalize

    s = replace(s, normalize=BoundaryNormalize(np.array([1.0, 100.0]), np.array([2]), clip=True))
    p = guide_plan(s, replace(guide(), ends=GuideEnds(ColorbarExtend.BOTH)))
    assert p.low_color == tuple(map(int, s.colormap.rgba8[2]))
    assert p.high_color == tuple(map(int, s.colormap.rgba8[-1]))
    s = replace(s, normalize=LinearNormalize(0, 200, clip=False))
    b = bands(low=ContourBandEnd("low", 0.5), high=ContourBandEnd("high", 150))
    g = replace(
        guide(),
        body=ColorbarBody(ColorbarBodyKind.BANDS, b.id),
        ends=GuideEnds(ColorbarExtend.BOTH),
    )
    p = guide_plan(s, g, bands=b)
    assert p.low_color == tuple(
        map(int, np.rint(np.array(map_scalar_value(0.5, s).displayed_rgba) * 255))
    )
    assert p.high_color == tuple(
        map(int, np.rint(np.array(map_scalar_value(150, s).displayed_rgba) * 255))
    )
    with pytest.raises(ValueError, match="representatives"):
        guide_plan(s, g, bands=bands())


def test_auto_end_fractions_are_resolved_by_actual_guide_mapping():
    uniform = resolved_guide_ends(scale(), guide())
    assert uniform.low_fraction == pytest.approx(1 / 3) and uniform.high_fraction == pytest.approx(
        1 / 3
    )
    proportional = resolved_guide_ends(scale(), guide(spacing=ColorbarSpacing.PROPORTIONAL))
    assert proportional.low_fraction == pytest.approx(
        1 / 99
    ) and proportional.high_fraction == pytest.approx(90 / 99)
    for kwargs in (
        dict(low_fraction=0),
        dict(high_fraction=float("inf")),
        dict(side="both"),
        dict(shape="triangle"),
    ):
        with pytest.raises((ValueError, TypeError)):
            GuideEnds(**kwargs)
    with pytest.raises(ValueError):
        replace(guide(), anchor_fraction=2)
    with pytest.raises(ValueError):
        guide_hit(scale(), guide(), float("nan"))


def test_auto_end_policy_retained_separately_from_log_body_axis():
    from gsp.protocol import GuideEndLength, ColorbarAxisTransform

    for policy, want in (
        (GuideEndLength.AUTO_DATA, (1 / 99, 90 / 99)),
        (GuideEndLength.AUTO_UNIFORM, (1 / 3, 1 / 3)),
    ):
        g = replace(
            guide(),
            spacing=ColorbarSpacing.PROPORTIONAL,
            axis_transform=ColorbarAxisTransform.LOG,
            ends=GuideEnds(ColorbarExtend.BOTH, length_policy=policy),
        )
        p = guide_plan(scale(), g)
        assert (p.low_fraction, p.high_fraction) == pytest.approx(want)
        decoded = ColorbarGuide.from_dict(json.loads(json.dumps(g.to_dict())))
        assert decoded.ends.length_policy is policy
        assert guide_plan(scale(), decoded).low_fraction == p.low_fraction
