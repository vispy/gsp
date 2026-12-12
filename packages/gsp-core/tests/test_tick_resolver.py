"""Tests for deterministic protocol tick resolution."""

import math

import pytest

from gsp.protocol import TickSpec, TickSpecKind, resolve_ticks


def test_auto_linear_nice_ticks_are_deterministic_for_crossing_zero_range():
    ticks = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=7), (-1.0, 1.0)
    )

    assert ticks.source == TickSpecKind.AUTO_LINEAR_NICE_V0
    assert ticks.step == 0.5
    assert ticks.values == (-1.0, -0.5, 0.0, 0.5, 1.0)
    assert ticks.labels == ("-1.0", "-0.5", "0", "0.5", "1.0")


def test_auto_linear_nice_ticks_cover_large_and_small_domains():
    large = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=5), (0.0, 5000.0)
    )
    small = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=4), (0.001, 0.009)
    )

    assert large.step == 1000.0
    assert large.values == (0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0)
    assert large.labels == ("0", "1e+03", "2e+03", "3e+03", "4e+03", "5e+03")
    assert small.step == 0.002
    assert small.values == (0.002, 0.004, 0.006, 0.008)
    assert small.labels == ("2e-03", "4e-03", "6e-03", "8e-03")


def test_auto_linear_nice_ticks_accept_reversed_domains():
    ticks = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=7), (1.0, -1.0)
    )

    assert ticks.source == TickSpecKind.AUTO_LINEAR_NICE_V0
    assert ticks.step == 0.5
    assert ticks.values == (-1.0, -0.5, 0.0, 0.5, 1.0)
    assert ticks.labels == ("-1.0", "-0.5", "0", "0.5", "1.0")


def test_auto_linear_nice_expands_degenerate_domains_deterministically():
    zero = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=4), (0.0, 0.0)
    )
    nonzero = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=4), (10.0, 10.0)
    )

    assert zero.values == (-0.5, -0.25, 0.0, 0.25, 0.5)
    assert zero.step == 0.25
    assert nonzero.values == (5.0, 7.5, 10.0, 12.5, 15.0)
    assert nonzero.step == 2.5


def test_explicit_ticks_and_labels_are_preserved_exactly():
    spec = TickSpec(
        kind=TickSpecKind.EXPLICIT,
        explicit_values=(0.0, 0.5, 1.0),
        explicit_labels=("zero", "half", "one"),
        target_count=None,
    )

    ticks = resolve_ticks(spec, (-1.0, 1.0))

    assert ticks.values == (0.0, 0.5, 1.0)
    assert ticks.labels == ("zero", "half", "one")
    assert ticks.step is None


def test_explicit_ticks_are_preserved_exactly_for_reversed_domains():
    spec = TickSpec(
        kind=TickSpecKind.EXPLICIT,
        explicit_values=(1.0, 0.0, -1.0),
        explicit_labels=("right", "center", "left"),
        target_count=None,
    )

    ticks = resolve_ticks(spec, (1.0, -1.0))

    assert ticks.values == (1.0, 0.0, -1.0)
    assert ticks.labels == ("right", "center", "left")
    assert ticks.step is None


def test_explicit_ticks_without_labels_get_deterministic_labels():
    ticks = resolve_ticks(
        TickSpec(
            kind=TickSpecKind.EXPLICIT, explicit_values=(0.0, 0.125, 1000.0), target_count=None
        ),
        (0.0, 1.0),
    )

    assert ticks.labels == ("0", "0.125", "1000")


def test_reference_resolver_rejects_nonfinite_ranges_and_backend_adapted_specs():
    with pytest.raises(ValueError, match="finite"):
        resolve_ticks(TickSpec(), (0.0, math.inf))
    with pytest.raises(ValueError, match="backend-adapted"):
        resolve_ticks(TickSpec(kind=TickSpecKind.BACKEND_ADAPTED), (0.0, 1.0))


@pytest.mark.parametrize(
    ("data_range", "target", "values", "labels"),
    [
        # Quarter steps keep their second decimal (was 0.8, 1.2, 1.8).
        (
            (math.log10(3.6), 2.0),
            6,
            (0.75, 1.0, 1.25, 1.5, 1.75, 2.0),
            ("0.75", "1.0", "1.25", "1.5", "1.75", "2.0"),
        ),
        ((0.0, 10.0), 4, (0.0, 2.5, 5.0, 7.5, 10.0), ("0", "2.5", "5", "7.5", "10")),
        # Large values keep the digits that tell them apart (15000 and 20000 were 2e+04).
        (
            (0.0, 25000.0),
            5,
            (0.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0),
            ("0", "5e+03", "1e+04", "1.5e+04", "2e+04", "2.5e+04"),
        ),
        (
            (10000.0, 20000.0),
            5,
            (10000.0, 12000.0, 14000.0, 16000.0, 18000.0, 20000.0),
            ("1e+04", "1.2e+04", "1.4e+04", "1.6e+04", "1.8e+04", "2e+04"),
        ),
        (
            (1.0e6, 1.0e6 + 6.0),
            4,
            (1000000.0, 1000002.0, 1000004.0, 1000006.0),
            ("1e+06", "1.000002e+06", "1.000004e+06", "1.000006e+06"),
        ),
        (
            (0.001, 0.002),
            5,
            (0.001, 0.0012, 0.0014, 0.0016, 0.0018, 0.002),
            ("1e-03", "1.2e-03", "1.4e-03", "1.6e-03", "1.8e-03", "2e-03"),
        ),
        # Labels that were already exact are unchanged.
        ((-1.0, 1.0), 7, (-1.0, -0.5, 0.0, 0.5, 1.0), ("-1.0", "-0.5", "0", "0.5", "1.0")),
        ((0.0, 1.0), 5, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), ("0", "0.2", "0.4", "0.6", "0.8", "1.0")),
        ((0.0, 360.0), 4, (0.0, 100.0, 200.0, 300.0), ("0", "100", "200", "300")),
        (
            (0.0, 5000.0),
            5,
            (0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0),
            ("0", "1e+03", "2e+03", "3e+03", "4e+03", "5e+03"),
        ),
    ],
)
def test_auto_linear_nice_labels_read_back_as_distinct_ticks(data_range, target, values, labels):
    ticks = resolve_ticks(
        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=target), data_range
    )

    assert ticks.values == pytest.approx(values)
    assert ticks.labels == labels
    assert len(set(ticks.labels)) == len(ticks.labels)
    for value, label in zip(ticks.values, ticks.labels):
        assert float(label) == pytest.approx(value, rel=1e-12, abs=0.0)


def test_auto_linear_nice_labels_are_exact_and_distinct_across_scales():
    for exponent in range(-6, 10):
        for span in (1.0, 1.3, 2.5, 3.6, 7.5, 25.0):
            for offset in (0.0, 1.0, 1.0e3, 1.0e6):
                base = 10.0**exponent
                for target in (3, 5, 8):
                    data_range = (offset * base, (offset + span) * base)
                    ticks = resolve_ticks(
                        TickSpec(kind=TickSpecKind.AUTO_LINEAR_NICE_V0, target_count=target),
                        data_range,
                    )
                    assert len(set(ticks.labels)) == len(ticks.labels), data_range
                    for value, label in zip(ticks.values, ticks.labels):
                        assert abs(float(label) - value) <= 1e-9 * max(1.0, abs(value))
