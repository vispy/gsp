"""Listed palette ownership, exact lookup, codecs and incompatible-reader checks."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from gsp.protocol import (
    COLOR_SCALE_SCHEMA_V1,
    COLOR_SCALE_SCHEMA_V2,
    SCALAR_COLOR_QUERY_PAYLOAD_KIND,
    SCALAR_COLOR_QUERY_V2_KIND,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ExtremeColors,
    LinearNormalize,
    ListedPalette,
    ScalarColorQueryPayload,
    ScalarColorQueryV2,
)
from gsp.protocol.color import MAX_LISTED_PALETTE_ROWS
from gsp.protocol.color_mapping import (
    canonical_lut,
    color_scale_key,
    map_scalar_value,
    map_scalar_values,
    palette_id,
    palette_lut,
    requires_color_plan,
    scalar_query_kind,
    scalar_query_payload,
)


ROWS = np.array([[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 0]], dtype=np.uint8)


def listed(**kwargs):
    return ColorScale("scale:listed", ListedPalette(ROWS, "same"), LinearNormalize(0, 1), **kwargs)


def legacy():
    return ColorScale("scale:legacy", ColorMapRef(ColorMapId.VIRIDIS), LinearNormalize(0, 1))


def test_palette_owns_permanently_readonly_contiguous_rows():
    source = ROWS[::-1].copy()
    p = ListedPalette(source)
    source[:] = 0
    assert np.array_equal(p.rgba8, ROWS[::-1])
    assert p.rgba8.flags.c_contiguous
    with pytest.raises(ValueError):
        p.rgba8.flags.writeable = True
    with pytest.raises(ValueError):
        p.rgba8[0, 0] = 0
    with pytest.raises(ValueError):
        canonical_lut(ColorMapId.VIRIDIS).flags.writeable = True


def test_palette_content_identity_and_scale_keys_cannot_alias_labels():
    p = ListedPalette(ROWS, "same")
    equal = ListedPalette(ROWS.copy(), "other description")
    changed = ListedPalette(ROWS[::-1], "same")
    assert p == equal and hash(p) == hash(equal)
    assert p.content_id == equal.content_id
    assert p != changed and p.content_id != changed.content_id
    scales = [
        ColorScale("scale:x", ListedPalette(np.tile(ROWS, (n, 1)), "same"), LinearNormalize(0, 1))
        for n in (1, 2, 3, 10)
    ]
    assert len({color_scale_key(s) for s in scales}) == 4
    s = listed()
    for changed_scale in (
        replace(s, normalize=LinearNormalize(-1, 1)),
        replace(s, normalize=LinearNormalize(0, 1, clip=False)),
        replace(s, extremes=ExtremeColors(over=(1, 2, 3, 4))),
    ):
        assert color_scale_key(s) != color_scale_key(changed_scale)
    assert hash(s) == hash(replace(s, colormap=equal))


@pytest.mark.parametrize(
    "rows",
    [
        np.zeros((0, 4), dtype=np.uint8),
        np.zeros((2, 3), dtype=np.uint8),
        np.zeros((2, 4, 1), dtype=np.uint8),
        np.zeros((MAX_LISTED_PALETTE_ROWS + 1, 4), dtype=np.uint8),
    ],
)
def test_palette_rejects_bad_shapes_and_counts(rows):
    with pytest.raises(ValueError):
        ListedPalette(rows)


@pytest.mark.parametrize(
    "rows", [[[0, 0, 0, 0]], np.zeros((2, 4), dtype=float), np.zeros((2, 4), dtype=np.int16)]
)
def test_palette_requires_uint8_array(rows):
    with pytest.raises(TypeError):
        ListedPalette(rows)


@pytest.mark.parametrize(
    "color", [(1, 2, 3), (0, 0, 0, 256), (-1, 0, 0, 0), (False, 0, 0, 0), [0, 0, 0, 0]]
)
def test_extremes_require_integer_rgba8_tuples(color):
    with pytest.raises(ValueError):
        ExtremeColors(under=color)


def test_exact_indexed_edges_singleton_and_large_palette():
    s = listed()
    for value, row in ((0, 0), (np.nextafter(1 / 3, 0), 0), (1 / 3, 1), (2 / 3, 2), (1, 2)):
        result = map_scalar_value(value, s)
        assert result.lut_index == row
        assert np.array_equal(np.array(result.displayed_rgba) * 255, ROWS[row])
    singleton = replace(s, colormap=ListedPalette(ROWS[:1]))
    assert np.array_equal(
        map_scalar_values([-1, 0, 0.5, 1, 2], singleton), np.tile(ROWS[0] / 255, (5, 1))
    )
    many = replace(s, colormap=ListedPalette(np.zeros((513, 4), dtype=np.uint8)))
    assert map_scalar_value(1, many).lut_index == 512


def test_unclipped_extremes_preserve_range_and_alpha_once():
    s = replace(
        listed(),
        normalize=LinearNormalize(0, 1, clip=False),
        extremes=ExtremeColors(under=(1, 2, 3, 128), over=(4, 5, 6, 64)),
    )
    for value, color, kind in ((-1, s.extremes.under, "under"), (2, s.extremes.over, "over")):
        result = map_scalar_value(value, s, alpha=0.5)
        assert result.source_value == value
        assert result.normalized_value_raw == value
        assert result.lut_index is None and result.special_color == kind
        assert result.range_class.value == kind
        assert np.allclose(result.displayed_rgba, np.array(color) / 255 * [1, 1, 1, 0.5])
    values = np.array([[-1, 0, 0.5], [1, 2, 3.0]])
    assert np.array_equal(
        map_scalar_values(values, s, alpha=0.5),
        np.array([map_scalar_value(x, s, alpha=0.5).displayed_rgba for x in values.flat]).reshape(
            2, 3, 4
        ),
    )
    default_specials = replace(s, extremes=ExtremeColors())
    assert map_scalar_value(-1, default_specials).displayed_rgba == tuple(ROWS[0] / 255)
    assert map_scalar_value(2, default_specials).displayed_rgba == tuple(ROWS[-1] / 255)
    clipped = replace(s, normalize=LinearNormalize(0, 1))
    assert map_scalar_value(-1, clipped).lut_index == 0
    assert map_scalar_value(-1, clipped).range_class.value == "under"


@pytest.mark.parametrize("alpha", [-1, 2, float("nan"), float("inf")])
def test_mapping_rejects_bad_alpha(alpha):
    for mapper, value in ((map_scalar_value, 0), (map_scalar_values, [0])):
        with pytest.raises(ValueError, match="alpha"):
            mapper(value, listed(), alpha=alpha)


def test_nonfinite_input_refused_before_lookup_until_validity_slice():
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="finite"):
            map_scalar_value(value, listed())
        with pytest.raises(ValueError, match="finite"):
            map_scalar_values([value], listed())


def test_legacy_defaults_and_lookup_unchanged():
    s = legacy()
    assert not requires_color_plan(s)
    assert palette_id(s) == "viridis"
    assert palette_lut(s) is canonical_lut(ColorMapId.VIRIDIS)
    for value in (-1, 0, 0.1, 0.5, 1, 2):
        expected = (
            canonical_lut(ColorMapId.VIRIDIS)[min(255, int(np.clip(value, 0, 1) * 256))] / 255
        )
        assert np.array_equal(map_scalar_value(value, s).displayed_rgba, expected)
    assert requires_color_plan(replace(s, normalize=LinearNormalize(0, 1, clip=False)))
    assert requires_color_plan(replace(s, extremes=ExtremeColors(bad=(0, 0, 0, 0))))


def test_color_scale_json_roundtrip_and_strict_legacy_version_defaults():
    for s in (
        legacy(),
        listed(),
        replace(
            listed(),
            normalize=LinearNormalize(0, 1, clip=False),
            extremes=ExtremeColors(under=(1, 2, 3, 4)),
        ),
    ):
        encoded = json.loads(json.dumps(s.to_dict(), allow_nan=False))
        assert ColorScale.from_dict(encoded) == s
        assert color_scale_key(ColorScale.from_dict(encoded)) == color_scale_key(s)
    old = legacy().to_dict()
    assert old["schema"] == COLOR_SCALE_SCHEMA_V1
    assert "extremes" not in old and "required_capabilities" not in old
    del old["normalize"]["clip"]
    del old["normalize"]["kind"]
    assert ColorScale.from_dict(old).normalize.clip is True
    new = listed().to_dict()
    assert new["schema"] == COLOR_SCALE_SCHEMA_V2
    with pytest.raises(ValueError, match="unsupported"):
        ColorScale.from_dict(new, supported_schemas=(COLOR_SCALE_SCHEMA_V1,))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(schema="gsp.color-scale@9"),
        lambda d: d.update(ignored=True),
        lambda d: d["normalize"].update(ignored=True),
        lambda d: d.update(required_capabilities=[]),
        lambda d: d["colormap"].update(rgba8=[[256, 0, 0, 0]]),
        lambda d: d["colormap"].update(rgba8=[[False, 0, 0, 0]]),
        lambda d: d["normalize"].update(kind="callback"),
        lambda d: d["normalize"].update(clip=0),
    ],
)
def test_codec_fails_closed_on_unknown_or_malformed_contract(mutation):
    encoded = copy.deepcopy(listed().to_dict())
    mutation(encoded)
    with pytest.raises((ValueError, TypeError)):
        ColorScale.from_dict(encoded)


def test_new_features_cannot_be_smuggled_into_legacy_schema():
    for scale in (listed(), replace(legacy(), normalize=LinearNormalize(0, 1, clip=False))):
        encoded = scale.to_dict()
        encoded["schema"] = COLOR_SCALE_SCHEMA_V1
        encoded.pop("required_capabilities")
        encoded.pop("extremes")
        with pytest.raises(ValueError):
            ColorScale.from_dict(encoded)


def test_shared_query_builder_selects_version_and_dynamic_index():
    s = legacy()
    q = scalar_query_payload(
        s, map_scalar_value(0.5, s), visual_id="visual:x", item_kind="item", color_slot="color"
    )
    assert isinstance(q, ScalarColorQueryPayload)
    assert scalar_query_kind(q) == SCALAR_COLOR_QUERY_PAYLOAD_KIND
    s = replace(listed(), colormap=ListedPalette(np.zeros((513, 4), dtype=np.uint8)))
    q = scalar_query_payload(
        s,
        map_scalar_value(1, s),
        visual_id="visual:x",
        item_kind="texel",
        color_slot="image",
        texel=(2, 3),
        scene_revision=7,
    )
    assert isinstance(q, ScalarColorQueryV2)
    assert q.palette_size == 513 and q.lut_index == 512 and q.scene_revision == 7
    assert scalar_query_kind(q) == SCALAR_COLOR_QUERY_V2_KIND
    assert ScalarColorQueryV2.from_dict(json.loads(json.dumps(q.to_dict()))) == q
    assert scalar_query_kind(None) is None
    with pytest.raises(TypeError):
        scalar_query_kind(object())
    special = replace(s, normalize=LinearNormalize(0, 1, clip=False))
    q2 = scalar_query_payload(
        special,
        map_scalar_value(-1, special),
        visual_id="visual:x",
        item_kind="item",
        color_slot="color",
    )
    assert q2.lut_index is None and q2.special_color == "under"
    with pytest.raises(ValueError):
        replace(q2, lut_index=0)
    with pytest.raises(ValueError):
        replace(q, lut_index=513)
    with pytest.raises(ValueError):
        replace(q, scene_revision=-1)
    encoded = q.to_dict()
    encoded["kind"] = SCALAR_COLOR_QUERY_PAYLOAD_KIND
    with pytest.raises(ValueError, match="kind"):
        ScalarColorQueryV2.from_dict(encoded)


def test_unsupported_numeric_precision_and_nonboolean_limits_refused():
    with pytest.raises(ValueError, match="binary64"):
        LinearNormalize(-1e308, 1e308)
    with pytest.raises(TypeError, match="real"):
        LinearNormalize(False, 1)
    tiny = replace(legacy(), normalize=LinearNormalize(0, 1e-300))
    for mapper, value in ((map_scalar_value, 1e308), (map_scalar_values, [1e308])):
        with pytest.raises(ValueError, match="binary64"):
            mapper(value, tiny)
