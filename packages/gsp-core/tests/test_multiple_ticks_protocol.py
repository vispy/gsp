"""Ticks slice 3a: auto-multiple-v1 ticks and TickLabelFormat (GSP protocol)."""

import math

import pytest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    MinorTickSpec,
    TickLabelFormat,
    TickSpec,
    TickSpecKind,
)
from gsp.protocol.ticks import drawn_in_view, multiple_tick_values, resolve_ticks

MINUS = "\N{MINUS SIGN}"


def _spec(**kw):
    args = dict(
        base=20.0,
        offset=0.0,
        label_format=TickLabelFormat.fixed(0),
        source_values=(0.0, 20.0, 40.0),
        source_labels=("0", "20", "40"),
    )
    args.update(kw)
    return TickSpec.auto_multiple(**args)


def test_multiple_spec_validation():
    spec = _spec(minor_base=5.0, source_minor_values=(5.0, 10.0))
    assert spec.kind is TickSpecKind.AUTO_MULTIPLE_V1 and spec.target_count is None
    for kw in (
        {"base": 0.0},
        {"base": -1.0},
        {"base": math.inf},
        {"offset": math.nan},
        {"source_values": ()},
        {"source_values": (20.0, 0.0, 40.0)},
        {"source_labels": ("0", "20")},
        {"source_labels": ("0", "20", "x" * 32)},
        {"minor_base": 0.0},
        {"source_minor_values": (5.0,)},  # without minor_base
        {"minor_base": 5.0, "source_minor_values": (10.0, 5.0)},
    ):
        with pytest.raises((ValueError, TypeError)):
            _spec(**kw)
    with pytest.raises(ValueError, match="base and a label format"):
        TickSpec(kind=TickSpecKind.AUTO_MULTIPLE_V1, target_count=None, multiple_base=1.0)
    with pytest.raises(ValueError, match="need auto-multiple-v1"):
        TickSpec(multiple_base=1.0)
    with pytest.raises(ValueError, match="label_format applies"):
        TickSpec(label_format=TickLabelFormat.fixed(1), minor=MinorTickSpec.auto_linear())
    with pytest.raises(ValueError, match="label_format applies"):
        TickSpec(
            kind=TickSpecKind.EXPLICIT,
            explicit_values=(1.0,),
            target_count=None,
            label_format=TickLabelFormat.fixed(1),
        )
    # Formatted automatic linear ticks are a valid spec.
    TickSpec(label_format=TickLabelFormat.percent(1.0))


def test_label_format_validation():
    for kw in ({"decimals": -1}, {"decimals": 16}, {"decimals": True}):
        with pytest.raises((ValueError, TypeError)):
            TickLabelFormat.fixed(**kw)
    with pytest.raises(ValueError):
        TickLabelFormat.fixed(None)
    for xmax in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            TickLabelFormat.percent(xmax)
    with pytest.raises(ValueError):
        TickLabelFormat.percent(1.0, symbol="12345678")
    with pytest.raises(ValueError):
        TickLabelFormat.percent(1.0, symbol="%\0")
    with pytest.raises(TypeError):
        TickLabelFormat.percent(1.0, ascii_minus=1)


def test_reference_labels_follow_matplotlib_rules():
    # Values generated from Matplotlib 3.11.2 (3a evidence golden.json).
    fixed = TickLabelFormat.fixed(0)
    assert [fixed.format(x, 0, 1) for x in (-0.0, -0.4, 0.4, -12.5, 13.5)] == [
        f"{MINUS}0",
        f"{MINUS}0",
        "0",
        f"{MINUS}12",
        "14",
    ]
    assert TickLabelFormat.fixed(0, ascii_minus=True).format(-0.4, 0, 1) == "-0"
    pct = TickLabelFormat.percent(1.0)
    assert pct.format(-1e-5, 0.0, 1.0) == f"{MINUS}0%"  # span 100%: 0 decimals, sign kept
    assert TickLabelFormat.percent(1.0, 1).format(-1e-5, 0.0, 1.0) == f"{MINUS}0.0%"
    # Decimals switch points (scaled spans 0.4995, 0.5, 4.995, 5, 49.95, 50).
    cases = [(0.005, 2), (0.04995, 2), (0.05, 1), (0.4995, 1), (0.5, 0)]
    for hi, decimals in cases:
        assert pct.resolved_decimals(0.0, hi) == decimals
        assert pct.resolved_decimals(hi, 0.0) == decimals  # C4: inverted view
    assert pct.format(0.123456, 0.0, 0.005) == "12.35%"
    assert pct.format(0.123456, 0.0, 0.05) == "12.3%"
    assert pct.format(0.123456, 0.0, 0.5) == "12%"
    assert TickLabelFormat.percent(-1.0).resolved_decimals(0.0, 1.0) == 0


def test_reference_multiple_locator_matches_matplotlib():
    # Golden values from Matplotlib 3.11.2 (drawn ticks, Axis._update_ticks).
    raw = multiple_tick_values(20.0, 0.0, -3.7, 97.2)
    assert raw == (-20.0, 0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
    assert drawn_in_view(raw, -3.7, 97.2) == (0.0, 20.0, 40.0, 60.0, 80.0)
    assert drawn_in_view(multiple_tick_values(0.1, 0.0, 0.0, 1.0), 0.0, 1.0)[2] == (
        0.20000000000000004
    )
    assert drawn_in_view(multiple_tick_values(2.5, -1.25, -10.0, 10.0), -10.0, 10.0) == (
        -8.75,
        -6.25,
        -3.75,
        -1.25,
        1.25,
        3.75,
        6.25,
        8.75,
    )
    assert drawn_in_view(multiple_tick_values(0.3, 0.1, -1.0, 1.0), -1.0, 1.0)[0] == (
        -0.7999999999999999
    )


def test_resolver_rules():
    with pytest.raises(ValueError, match="does not resolve"):
        resolve_ticks(_spec(), (0.0, 100.0))
    resolved = resolve_ticks(TickSpec(label_format=TickLabelFormat.percent(1.0)), (0.0, 0.35))
    assert resolved.labels and all(label.endswith("%") for label in resolved.labels)


def test_guides_restrict_label_formats_to_primary_linear():
    from gsp.protocol import AxisDomain  # noqa: F401 - availability only

    with pytest.raises(ValueError, match="primary guides only"):
        AxisGuide(
            "g",
            "v",
            AxisDimension.X,
            AxisSide.BOTTOM,
            tick_spec=TickSpec(label_format=TickLabelFormat.fixed(1)),
            domain_id="d",
        )
