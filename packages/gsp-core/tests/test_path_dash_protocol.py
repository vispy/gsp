"""GSP-VIS-022 / GSP-SCENE-028 stroke dash contract values."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from conformance.path_dash_support import dash_on_intervals
from gsp.protocol import (
    PATH_VISUAL_DASH_CAPABILITY,
    STROKE_DASH_MAX_ENTRIES,
    AxisGuideStyle,
    AxisProviderCapability,
    PathVisual,
    StrokeDash,
)


def _path(**kwargs: object) -> PathVisual:
    return PathVisual(
        "visual:path",
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        (3,),
        np.array([[0, 0, 0, 255]], dtype=np.uint8),
        2.0,
        **kwargs,  # type: ignore[arg-type]
    )


def test_capability_name_is_versioned_in_logical_pixels() -> None:
    assert PATH_VISUAL_DASH_CAPABILITY == "pathvisual.dash.logical_px.v1"
    assert STROKE_DASH_MAX_ENTRIES == 16


def test_solid_is_the_default_everywhere() -> None:
    assert _path().dash is None
    style = AxisGuideStyle()
    assert (style.grid_dash, style.spine_dash, style.tick_dash) == (None, None, None)
    caps = AxisProviderCapability("p", "b", "strict")
    assert not (caps.supports_grid_dash or caps.supports_spine_dash or caps.supports_tick_dash)


def test_even_pattern_and_offset_are_kept() -> None:
    dash = StrokeDash((6.0, 2.0, 1.0, 2.0), 3.0)
    assert dash.pattern == (6.0, 2.0, 1.0, 2.0)
    assert dash.offset == 3.0
    assert dash.period == 11.0


def test_odd_pattern_repeats_once() -> None:
    assert StrokeDash((5, 2, 1)).pattern == (5.0, 2.0, 1.0, 5.0, 2.0, 1.0)
    assert StrokeDash([4]).pattern == (4.0, 4.0)


@pytest.mark.parametrize(
    ("offset", "expected"),
    [(0.0, 0.0), (12.0, 12.0), (15.0, 0.0), (17.5, 2.5), (-3.0, 12.0), (-33.0, 12.0)],
)
def test_offset_is_reduced_modulo_the_period(offset: float, expected: float) -> None:
    assert StrokeDash((10.0, 5.0), offset).offset == pytest.approx(expected)


def test_tiny_negative_offset_never_equals_the_period() -> None:
    dash = StrokeDash((10.0, 5.0), -1e-18)
    assert 0.0 <= dash.offset < dash.period


def test_zero_entries_are_valid_when_the_period_is_positive() -> None:
    assert StrokeDash((0.0, 3.0)).pattern == (0.0, 3.0)  # Dots made by caps only.
    assert StrokeDash((3.0, 0.0)).period == 3.0  # Touching dashes.


@pytest.mark.parametrize(
    ("pattern", "offset", "error", "match"),
    [
        ((), 0.0, ValueError, "empty"),
        ((1.0, -1.0), 0.0, ValueError, "non-negative"),
        ((0.0, 0.0), 0.0, ValueError, "positive finite period"),
        ((0.0,), 0.0, ValueError, "positive finite period"),
        ((1.0, float("nan")), 0.0, ValueError, "finite"),
        ((1.0, float("inf")), 0.0, ValueError, "finite"),
        ((1.0, 2.0), float("nan"), ValueError, "finite"),
        ((1.0,) * 18, 0.0, ValueError, "more than 16"),
        ((1.0,) * 9, 0.0, ValueError, "more than 16"),  # 9 doubles to 18.
        ((True, 1.0), 0.0, TypeError, "real"),
        (("1", 1.0), 0.0, TypeError, "real"),
        ("12", 0.0, TypeError, "sequence"),
        ((1.0, 2.0), "1", TypeError, "real"),
        ((1e308, 1e308), 0.0, ValueError, "positive finite period"),
    ],
)
def test_invalid_patterns_are_refused(
    pattern: object, offset: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        StrokeDash(pattern, offset)  # type: ignore[arg-type]


def test_sixteen_entries_and_numpy_values_are_accepted() -> None:
    assert len(StrokeDash((1.0,) * 16).pattern) == 16
    dash = StrokeDash(np.array([3, 1], dtype=np.int32), np.float32(0.5))
    assert dash.pattern == (3.0, 1.0) and dash.offset == 0.5
    assert all(type(value) is float for value in (*dash.pattern, dash.offset))


def test_records_are_immutable_and_hashable() -> None:
    dash = StrokeDash((3.0, 1.0), 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        dash.offset = 0.0  # type: ignore[misc]
    assert dash == StrokeDash([3, 1], 5.0) and hash(dash) == hash(StrokeDash((3.0, 1.0), 1.0))


def test_scaled_multiplies_lengths_and_offset() -> None:
    assert StrokeDash((3.0, 1.0), 1.0).scaled(2.0) == StrokeDash((6.0, 2.0), 2.0)
    with pytest.raises(ValueError, match="positive"):
        StrokeDash((3.0, 1.0)).scaled(0.0)


def test_fields_accept_only_stroke_dash_or_none() -> None:
    assert _path(dash=StrokeDash((2.0, 2.0))).dash == StrokeDash((2.0, 2.0))
    with pytest.raises(TypeError, match="PathVisual dash"):
        _path(dash=(2.0, 2.0))
    for name in ("grid_dash", "spine_dash", "tick_dash"):
        assert getattr(AxisGuideStyle(**{name: StrokeDash((1, 1))}), name).pattern == (1.0, 1.0)
        with pytest.raises(TypeError, match=name):
            AxisGuideStyle(**{name: "--"})


def test_reference_intervals_follow_offset_and_period() -> None:
    dash = StrokeDash((10.0, 5.0), 12.0)
    # (s + 12) % 15 < 10  <=>  s in [3, 13) + 15k: the first 3 px are off.
    assert dash_on_intervals(dash, 40.0) == [(3.0, 13.0), (18.0, 28.0), (33.0, 40.0)]
    assert dash_on_intervals(StrokeDash((10.0, 5.0), 7.0), 20.0) == [(0.0, 3.0), (8.0, 18.0)]


def test_retained_updates_keep_the_dash_and_refuse_changing_it() -> None:
    from conformance.path_dash_support import dashed_guides_scene
    from gsp.retained import prepare_retained_2d_update

    scene = dashed_guides_scene(path_dash=StrokeDash((6.0, 3.0)))
    (path,) = scene.visuals
    moved = dataclasses.replace(path, positions=np.asarray(path.positions) + 0.5)
    updated = prepare_retained_2d_update(scene, dataclasses.replace(scene, visuals=(moved,)))
    assert updated.visuals[0].dash == StrokeDash((6.0, 3.0))
    for dash in (None, StrokeDash((6.0, 4.0))):
        changed = dataclasses.replace(path, dash=dash)
        with pytest.raises(ValueError, match="cannot change dash"):
            prepare_retained_2d_update(scene, dataclasses.replace(scene, visuals=(changed,)))


def test_legend_line_handles_may_carry_a_dash() -> None:
    from gsp.protocol import LegendHandle, LegendHandleKind, LegendMarker, MarkerShape

    line = LegendHandle(LegendHandleKind.LINE, (0, 0, 0, 1), 2.0, dash=StrokeDash((3, 1)))
    assert (
        line.dash == StrokeDash((3.0, 1.0))
        and LegendHandle(LegendHandleKind.LINE, (0, 0, 0, 1), 2.0).dash is None
    )
    marker = LegendMarker(MarkerShape.DISC, 6.0, (0, 0, 0, 1))
    for kind, width, extra in (
        (LegendHandleKind.PATCH, 0.0, {}),
        (LegendHandleKind.MARKER, 0.0, {"marker": marker}),
        (LegendHandleKind.LINE, 0.0, {"marker": marker}),
    ):
        with pytest.raises(ValueError, match="stroked line"):
            LegendHandle(kind, (0, 0, 0, 1), width, dash=StrokeDash((3, 1)), **extra)
    with pytest.raises(TypeError, match="LegendHandle dash"):
        LegendHandle(LegendHandleKind.LINE, (0, 0, 0, 1), 2.0, dash=(3, 1))
