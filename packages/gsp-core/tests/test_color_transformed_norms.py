"""Power, symmetric-log and two-slope normalization, guide positions and codec."""

import json
from dataclasses import replace

import numpy as np
import pytest

from gsp.protocol import (
    BoundaryNormalize,
    ColorbarAxisTransform,
    ColorbarBody,
    ColorbarGuide,
    ColorScale,
    ExtremeColors,
    LinearNormalize,
    ListedPalette,
)
from gsp.protocol.color import PowerNormalize, SymLogNormalize, TwoSlopeNormalize
from gsp.protocol.color_guides import guide_fraction, guide_hit, guide_value
from gsp.protocol.color_mapping import (
    guide_plan,
    guide_requires_color_plan,
    inverse_normalize,
    map_scalar_value,
    map_scalar_values,
    requires_color_plan,
)
from test_color_intervals import ROWS, guide

NORMS = (
    PowerNormalize(1, 5, 0.5),
    PowerNormalize(-2, 2, 3),
    SymLogNormalize(-10, 100, 0.1),
    SymLogNormalize(-8, 2, 0.5, linscale=2, base=2),
    SymLogNormalize(1, 100, 0.1),
    TwoSlopeNormalize(-4, 0, 1),
)


def make(norm):
    return ColorScale(
        "scale:x",
        ListedPalette(ROWS),
        norm,
        extremes=ExtremeColors(under=(1, 2, 3, 255), over=(4, 5, 6, 255)),
    )


def norm_guide(**kwargs):
    return replace(
        guide(), body=ColorbarBody(), axis_transform=ColorbarAxisTransform.NORM, **kwargs
    )


@pytest.mark.parametrize(
    ("norm", "values", "coordinates"),
    [
        (PowerNormalize(1, 5, 0.5), (-3, 1, 2, 5, 17), (-1, 0, 0.5, 1, 2)),
        # linscale 0.9 in base 10 makes each linear half as long as one decade.
        (SymLogNormalize(-10, 10, 1, linscale=0.9), (-10, -1, 0, 1, 10), (0, 0.25, 0.5, 0.75, 1)),
        (TwoSlopeNormalize(-4, 0, 1), (-8, -4, -2, 0, 0.5, 2), (-0.5, 0, 0.25, 0.5, 0.75, 1.5)),
    ],
)
def test_known_coordinates_and_range_classes(norm, values, coordinates):
    for value, coordinate in zip(values, coordinates, strict=True):
        mapped = map_scalar_value(value, make(norm))
        assert mapped.normalized_value_raw == pytest.approx(coordinate, abs=1e-14)
        expected = "under" if value < norm.vmin else "over" if value > norm.vmax else "in_range"
        assert mapped.range_class.value == expected
        assert mapped.special_color == (None if expected == "in_range" else expected)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("clip", [False, True])
def test_scalar_and_vector_paths_agree(norm, clip):
    scale = make(replace(norm, clip=clip))
    span = norm.vmax - norm.vmin
    values = np.r_[
        np.linspace(norm.vmin - span / 4, norm.vmax + span / 4, 41),
        [np.nextafter(v, d) for v in (norm.vmin, norm.vmax) for d in (-np.inf, np.inf)],
        [norm.vmin, norm.vmax],
    ]
    expected = [map_scalar_value(v, scale, alpha=0.5).displayed_rgba for v in values]
    np.testing.assert_array_equal(map_scalar_values(values, scale, alpha=0.5), expected)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("inverted", [False, True])
def test_ramp_ticks_and_inverse_follow_the_norm(norm, inverted):
    scale = make(norm)
    bar = norm_guide(inverted=inverted)
    plan = guide_plan(scale, bar)
    np.testing.assert_allclose(plan.edges, np.linspace(0, 1, 6), atol=1e-12)
    np.testing.assert_array_equal(plan.colors, ROWS)
    np.testing.assert_allclose(plan.positions, np.linspace(0, 1, 5), atol=1e-12)
    assert (plan.ticks[0], plan.ticks[-1]) == (norm.vmin, norm.vmax)
    t = np.linspace(0, 1, 33)
    np.testing.assert_allclose(
        guide_fraction(scale, bar, guide_value(scale, bar, t)), t, atol=1e-12
    )
    start = float(guide_value(scale, bar, 0.0))
    assert start == (norm.vmax if inverted else norm.vmin)
    hit = guide_hit(scale, bar, 0.1)
    assert hit is not None and hit.interval_index == (4 if inverted else 0)
    # Linear spacing keeps the same rows over their actual data intervals.
    linear = guide_plan(scale, replace(bar, axis_transform=ColorbarAxisTransform.LINEAR))
    cells = inverse_normalize(scale, np.linspace(0, 1, 6))
    np.testing.assert_allclose(linear.edges, (cells - norm.vmin) / (norm.vmax - norm.vmin))
    np.testing.assert_array_equal(linear.colors, ROWS)


@pytest.mark.parametrize("norm", NORMS)
def test_codec_is_versioned_and_strict(norm):
    scale = make(norm)
    assert requires_color_plan(scale)
    payload = json.loads(json.dumps(scale.to_dict()))
    assert ColorScale.from_dict(payload) == scale
    for change in ({"extra": 1}, {"kind": "unknown"}):
        with pytest.raises(ValueError):
            ColorScale.from_dict({**payload, "normalize": {**payload["normalize"], **change}})
    with pytest.raises(TypeError):
        ColorScale.from_dict({**payload, "normalize": {**payload["normalize"], "vmin": True}})
    legacy = {k: v for k, v in payload.items() if k not in ("extremes", "required_capabilities")}
    legacy["schema"] = "gsp.color-scale@0.1"
    legacy["colormap"] = {"id": "viridis"}
    with pytest.raises(ValueError, match="requires v2"):
        ColorScale.from_dict(legacy)
    bar = norm_guide()
    assert guide_requires_color_plan(bar)
    assert ColorbarGuide.from_dict(json.loads(json.dumps(bar.to_dict()))) == bar


@pytest.mark.parametrize(
    "build",
    [
        lambda: PowerNormalize(0, 1, 0),
        lambda: PowerNormalize(0, 1, float("inf")),
        lambda: PowerNormalize(1, 1, 2),
        lambda: SymLogNormalize(-1, 1, 0),
        lambda: SymLogNormalize(-1, 1, 1, linscale=-1),
        lambda: SymLogNormalize(-1, 1, 1, base=1),
        lambda: TwoSlopeNormalize(0, 0, 1),
        lambda: TwoSlopeNormalize(0, 2, 1),
    ],
)
def test_invalid_parameters_are_rejected(build):
    with pytest.raises(ValueError):
        build()


def test_unrepresentable_guides_and_values_are_rejected():
    with pytest.raises(ValueError, match="continuous body"):
        replace(guide(), axis_transform=ColorbarAxisTransform.NORM)
    for norm in (LinearNormalize(0, 1), BoundaryNormalize(np.array([0.0, 1.0]), np.array([0]))):
        with pytest.raises(ValueError):
            guide_plan(make(norm), norm_guide())
    with pytest.raises(ValueError, match="collapses adjacent"):
        guide_plan(make(PowerNormalize(1, 2, 0.01)), norm_guide())
    with pytest.raises(ValueError, match="inside the body"):
        guide_plan(make(NORMS[0]), norm_guide(ticks=(0.5,)))
    for mapper in (map_scalar_value, lambda v, s: map_scalar_values([v], s)):
        with pytest.raises(ValueError, match="finite in binary64"):
            mapper(1e200, make(PowerNormalize(0, 1, 2)))
