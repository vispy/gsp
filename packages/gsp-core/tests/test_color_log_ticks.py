"""Log scalar/guide separation and explicit major/minor label semantics."""

import json
from dataclasses import replace

import numpy as np
import pytest

from gsp.protocol import (
    ColorScale,
    ColorbarGuide,
    ColorbarBody,
    ColorbarBodyKind,
    ColorbarAxisTransform,
    ColorbarSpacing,
    ExtremeColors,
    LogNormalize,
    ListedPalette,
    TextMarkup,
)
from gsp.protocol.color_mapping import (
    guide_plan,
    guide_requires_color_plan,
    inverse_normalize,
    map_scalar_value,
    map_scalar_values,
    requires_color_plan,
    scalar_query_payload,
)
from gsp.protocol.color_guides import guide_fraction, guide_value
from gsp.protocol.text_markup import scene_markup_items
from test_color_intervals import ROWS, guide, scale, bands, triangle, scene


def logscale(clip=False):
    return ColorScale(
        "scale:x",
        ListedPalette(ROWS),
        LogNormalize(1, 100, clip=clip),
        extremes=ExtremeColors(under=(1, 2, 3, 128), over=(4, 5, 6, 255), bad=(7, 8, 9, 192)),
    )


def test_log_decades_endpoint_rows_raw_classes_and_roundtrip():
    s = logscale()
    for value, coordinate, index in ((1, 0, 0), (10, 0.5, 2), (100, 1, 4)):
        q = map_scalar_value(value, s)
        assert q.normalized_value_raw == coordinate and q.lut_index == index
        assert q.range_class.value == "in_range"
    for value, kind in ((0.1, "under"), (1000, "over")):
        q = map_scalar_value(value, s)
        assert q.special_color == kind and q.lut_index is None
    assert requires_color_plan(replace(s, normalize=LogNormalize(1, 100, clip=True)))
    assert ColorScale.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    payload = s.to_dict()
    payload["schema"] = "gsp.color-scale@0.1"
    payload.pop("extremes")
    payload.pop("required_capabilities")
    with pytest.raises(ValueError):
        ColorScale.from_dict(payload)


def test_nonpositive_modes_masks_and_scalar_vector_parity():
    for clip in (False, True):
        s = logscale(clip)
        values = np.array([[-10.0, 0.0, 0.1], [1, 10, 1000.0]])
        valid = np.array([[True, True, False], [True, True, True]])
        want = []
        for value, ok in zip(values.flat, valid.flat):
            q = map_scalar_value(value, s, valid=bool(ok), alpha=0.5)
            if value <= 0:
                assert q.source_value == value
                assert q.normalized_value_raw is None
                if clip:
                    assert q.valid and q.lut_index == 0 and q.range_class.value == "under"
                    assert q.normalized_value_clipped == 0
                else:
                    assert not q.valid and q.invalid_reason == "nonpositive"
            if not ok:
                assert not q.valid and q.invalid_reason == "masked"
            want.append(q.displayed_rgba)
        assert np.array_equal(
            map_scalar_values(values, s, valid=valid, alpha=0.5), np.array(want).reshape(2, 3, 4)
        )
        invalid = scalar_query_payload(
            s, map_scalar_value(0, s), visual_id="visual:x", item_kind="item", color_slot="color"
        )
        assert json.dumps(invalid.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "limits", [(0, 1), (-1, 1), (1, 1), (1, float("inf")), (1e300, np.nextafter(1e300, np.inf))]
)
def test_log_invalid_or_collapsed_domain_rejected(limits):
    with pytest.raises(ValueError):
        LogNormalize(*limits)


def test_log_row_boundaries_use_inverse_norm_then_actual_guide_mapping():
    s = logscale()
    g = replace(guide(), body=ColorbarBody(), axis_transform=ColorbarAxisTransform.LOG)
    p = guide_plan(s, g)
    assert np.allclose(p.edges, np.linspace(0, 1, 6))
    assert np.array_equal(p.colors, ROWS)
    edges = inverse_normalize(s, np.linspace(0, 1, 6))
    assert edges[0] == 1 and edges[-1] == 100
    assert np.allclose(guide_fraction(s, g, edges), np.linspace(0, 1, 6))
    for value in (1, 2, 10, 100):
        assert float(guide_value(s, g, guide_fraction(s, g, value))) == pytest.approx(value)
    data_axis = replace(g, axis_transform=ColorbarAxisTransform.LINEAR)
    assert not np.allclose(guide_plan(s, data_axis).edges, np.linspace(0, 1, 6))
    with pytest.raises(ValueError):
        inverse_normalize(scale(), [0.5])


def test_explicit_log_boundaries_have_independent_tick_positions():
    s = logscale()
    g = replace(
        guide(),
        body=ColorbarBody(ColorbarBodyKind.BANDS, "bands:x"),
        spacing=ColorbarSpacing.PROPORTIONAL,
        ticks=(1, 10, 100),
    )
    assert guide_plan(s, g, bands=bands()).positions[1] == 9 / 99
    assert (
        guide_plan(
            s, replace(g, axis_transform=ColorbarAxisTransform.LOG), bands=bands()
        ).positions[1]
        == 0.5
    )


def test_empty_explicit_ticks_are_distinct_from_automatic_ticks():
    s = logscale()
    g = replace(
        guide(), body=ColorbarBody(), axis_transform=ColorbarAxisTransform.LOG, auto_ticks=False
    )
    p = guide_plan(s, g)
    assert len(p.ticks) == 0 and p.labels == () and len(p.markup) == 0
    assert len(guide_plan(s, replace(g, auto_ticks=True)).ticks) == 5
    assert guide_requires_color_plan(g)
    assert ColorbarGuide.from_dict(json.loads(json.dumps(g.to_dict()))) == g


def test_mixed_major_minor_markup_and_style_are_owned_and_versioned():
    s = logscale()
    g = replace(
        guide(),
        body=ColorbarBody(),
        axis_transform=ColorbarAxisTransform.LOG,
        ticks=(1, 10, 100),
        tick_labels=("one", r"$10^1$", r"$10^2$"),
        tick_label_markups=(TextMarkup.PLAIN, TextMarkup.MATHTEXT, TextMarkup.MATHTEXT),
        minor_ticks=(2, 5, 20, 50),
        minor_tick_labels=("", r"$5$", "", "fifty"),
        minor_tick_label_markups=(
            TextMarkup.PLAIN,
            TextMarkup.MATHTEXT,
            TextMarkup.PLAIN,
            TextMarkup.PLAIN,
        ),
    )
    p = guide_plan(s, g)
    assert p.markup.tolist() == [0, 1, 1] and p.minor_markup.tolist() == [0, 1, 0, 0]
    assert np.allclose(p.minor_positions, np.log10([2, 5, 20, 50]) / 2)
    assert p.minor_labels == ("", r"$5$", "", "fifty")
    assert ColorbarGuide.from_dict(json.loads(json.dumps(g.to_dict()))) == g
    for a in (p.markup, p.minor_markup, p.minor_ticks, p.minor_positions):
        with pytest.raises(ValueError):
            a.flags.writeable = True
    # Plain source text containing dollars never becomes math by inference.
    plain = replace(g, tick_label_markups=None)
    assert guide_plan(s, plain).markup.tolist() == [0, 0, 0]
    authored = scene(triangle(), color_scale=s, guides=(g,))
    items = list(scene_markup_items(authored))
    assert [item.kind for item in items] == [
        "colorbar_tick",
        "colorbar_tick",
        "colorbar_minor_tick",
    ]
    assert items[-1].size_px == g.style.minor_tick_label_size_px


def test_tick_markup_and_visible_minor_negative_cases():
    g = replace(guide(), ticks=(1, 2))
    for changes in (
        dict(tick_label_markups=(TextMarkup.PLAIN,)),
        dict(tick_labels=("ok", "$"), tick_label_markups=(TextMarkup.PLAIN, TextMarkup.MATHTEXT)),
        dict(minor_ticks=(2, 3), minor_tick_labels=("one",)),
        dict(minor_tick_label_markups=(TextMarkup.PLAIN,)),
        dict(auto_ticks=0),
    ):
        with pytest.raises((ValueError, TypeError)):
            replace(g, **changes)
    for values in ((0,), (101,)):
        with pytest.raises(ValueError):
            guide_plan(scale(), replace(g, minor_ticks=values))
    with pytest.raises(ValueError):
        replace(g, style=replace(g.style, minor_tick_width_px=-1))


def test_log_outside_endpoint_rounding_preserves_authored_source_semantics():
    # A stock source LogNorm may round these transformed coordinates to 0/1.
    # Authored GSP keeps source-value classification; a source importer must
    # refuse a source color mismatch rather than changing the declared mapping.
    s = replace(logscale(), normalize=LogNormalize(0.1, 100))
    for value, kind in (
        (np.nextafter(0.1, -np.inf), "under"),
        (np.nextafter(100.0, np.inf), "over"),
    ):
        q = map_scalar_value(value, s)
        assert q.range_class.value == kind and q.special_color == kind
        assert q.lut_index is None
        assert q.normalized_value_raw in (0.0, 1.0)
        clipped = map_scalar_value(value, replace(s, normalize=LogNormalize(0.1, 100, clip=True)))
        assert clipped.range_class.value == kind and clipped.special_color is None


def test_inverse_log_snaps_maximum_finite_endpoint_without_overflow_warning():
    import warnings

    s = replace(logscale(), normalize=LogNormalize(1e-300, np.finfo(float).max))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = inverse_normalize(s, [0, 0.5, 1])
    assert (
        np.isfinite(result).all()
        and result[0] == s.normalize.vmin
        and result[-1] == s.normalize.vmax
    )


def test_minor_style_cannot_be_smuggled_into_legacy_guide_json():
    g = ColorbarGuide("guide:x", "panel:x", "scale:x")
    encoded = g.to_dict()
    assert encoded["schema"] == "gsp.colorbar@0.1"
    assert "minor_tick_width_px" not in encoded["style"]
    encoded["style"]["minor_tick_width_px"] = 2
    with pytest.raises(ValueError, match="unknown"):
        ColorbarGuide.from_dict(encoded)
