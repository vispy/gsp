"""Detached UTC authority, strict capability checks and portable CPU oracle controls."""

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pytest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisProviderCapability,
    AxisScale,
    AxisSide,
    CalendarCoordinatesV1,
    CalendarFormatterV1,
    CalendarLocatorV1,
    CalendarReadingsV1,
    CalendarResolutionError,
    CalendarResolverInputV1,
    CalendarTickSpecV1,
    CalendarZoneV1,
    CoordinateRebaseV1,
    TickSpec,
    TickSpecKind,
    calendar_missing_capabilities,
    resolve_calendar_ticks,
    resolve_ticks,
    validate_guide_ticks_for_scale,
)


FIXTURE = json.loads((Path(__file__).parent / "fixtures/calendar_3112.json").read_text())


def test_calendar_authority_json_roundtrip_and_detached_sequences():
    descriptor = CalendarTickSpecV1(formatter=CalendarFormatterV1(kind="concise-date"))
    encoded = json.loads(json.dumps(descriptor.to_dict()))
    restored = CalendarTickSpecV1.from_dict(encoded)
    assert restored == descriptor
    encoded["locator"]["intervals"][0][1].append(99999)
    assert restored == descriptor
    assert TickSpec.calendar_spec(restored).kind is TickSpecKind.CALENDAR_V1
    assert TickSpec.calendar_spec(restored).target_count is None


@pytest.mark.parametrize(
    "kind", [kind for kind in TickSpecKind if kind != TickSpecKind.CALENDAR_V1]
)
def test_calendar_authority_cannot_leak_into_existing_tick_kinds(kind):
    with pytest.raises(ValueError, match="requires calendar-v1"):
        TickSpec(kind=kind, calendar=CalendarTickSpecV1())


@pytest.mark.parametrize(
    "extra",
    [
        {"explicit_values": (1.0,)},
        {"explicit_labels": ()},
        {"target_count": 7},
        {"minor_visible": True},
    ],
)
def test_calendar_authority_excludes_snapshot_ticks(extra):
    with pytest.raises(ValueError, match="only calendar authority"):
        replace(TickSpec.calendar_spec(CalendarTickSpecV1()), **extra)


def test_calendar_reference_linear_resolver_refuses_instead_of_freezing():
    with pytest.raises(ValueError, match="resolve_calendar_ticks"):
        resolve_ticks(TickSpec.calendar_spec(CalendarTickSpecV1()), (1.0, 100.0))
    with pytest.raises(TypeError, match="CalendarTickSpecV1"):
        TickSpec(kind=TickSpecKind.CALENDAR_V1, target_count=None)
    # Existing default and explicit payloads keep their meaning.
    assert resolve_ticks(TickSpec(), (0.0, 6.0)).values == tuple(float(i) for i in range(7))
    assert resolve_ticks(TickSpec(TickSpecKind.EXPLICIT, (2.0,), ("two",)), (0.0, 3.0)).labels == (
        "two",
    )


@pytest.mark.parametrize(
    "bad",
    [
        lambda: CalendarZoneV1("Europe/Paris"),
        lambda: CalendarCoordinatesV1(epoch="2024-01-01T00:00:00+00:00"),
        lambda: CalendarCoordinatesV1(unit="second"),
        lambda: CalendarCoordinatesV1(epoch="bad"),
        lambda: CalendarLocatorV1(kind="rrule"),
        lambda: CalendarLocatorV1(minticks=True),
        lambda: CalendarLocatorV1(maxticks=((99, 2),)),
        lambda: CalendarLocatorV1(maxticks=((0, 2), (0, 3))),
        lambda: CalendarLocatorV1(intervals=((0, (lambda: 1,)),)),
        lambda: CalendarFormatterV1(kind="unknown-date"),
        lambda: CalendarFormatterV1(format=lambda: "unsafe"),
        lambda: CalendarFormatterV1(format="%c"),
        lambda: CalendarFormatterV1(format="%"),
        lambda: CalendarFormatterV1(formats=("%Y",)),
        lambda: CalendarFormatterV1(locale="fr_FR"),
        lambda: CalendarTickSpecV1(max_ticks=65),
        lambda: CalendarTickSpecV1(algorithm="latest"),
        lambda: CalendarReadingsV1((1.0,), (), "", 1),
        lambda: CalendarReadingsV1((float("nan"),), ("x",), "", 1),
        lambda: CalendarResolverInputV1((0.0, 0.0), (0.0, 1.0), 320, 100, 0),
        lambda: CalendarResolverInputV1((0.0, 1.0), (0.0, 1.0), -1, 100, 0),
        lambda: CoordinateRebaseV1(0, 0),
        lambda: CoordinateRebaseV1(float("inf")),
    ],
)
def test_calendar_strict_unsupported_values(bad):
    with pytest.raises((TypeError, ValueError)):
        bad()


def test_strict_json_schema_rejects_unknown_nested_and_top_fields():
    for path in ((), ("coordinates",), ("locator",), ("formatter",), ("locator", "zone")):
        data = CalendarTickSpecV1().to_dict()
        record = data
        for key in path:
            record = record[key]
        record["callback"] = "ignored?"
        with pytest.raises(ValueError, match="requires exactly"):
            CalendarTickSpecV1.from_dict(data)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: str(c["request"]["revision"]))
def test_portable_resolver_matches_authored_matplotlib_3112_oracle(case):
    descriptor = CalendarTickSpecV1.from_dict(FIXTURE["descriptors"][case["descriptor"]])
    request = CalendarResolverInputV1(**case["request"])
    actual = resolve_calendar_ticks(descriptor, request)
    assert actual.values == tuple(case["values"])
    assert actual.labels == tuple(case["labels"])
    assert actual.offset_text == case["offset_text"]
    assert actual.revision == request.revision


def test_epoch_coordinate_values_and_readings_are_preserved():
    start = datetime(2024, 2, 1)
    epoch = datetime(1970, 1, 1)
    days = (start - epoch).total_seconds() / 86400
    descriptor = CalendarTickSpecV1(formatter=CalendarFormatterV1(kind="concise-date"))
    original = resolve_calendar_ticks(
        descriptor, CalendarResolverInputV1((days, days + 10), (days, days + 10), 640, 100, 1)
    )
    for epoch_string, shift in (("2024-02-01T00:00:00", -days), ("0000-12-31T00:00:00", 719163.0)):
        shifted = replace(descriptor, coordinates=CalendarCoordinatesV1(epoch=epoch_string))
        limits = (days + shift, days + 10 + shift)
        resolved = resolve_calendar_ticks(
            shifted, CalendarResolverInputV1(limits, limits, 640, 100, 2)
        )
        assert resolved.labels == original.labels
        assert resolved.offset_text == original.offset_text
        assert resolved.values == tuple(v + shift for v in original.values)


def test_precision_mapping_retains_original_queries_and_inverse():
    days = 20000.0
    original = tuple(days + n * 10 / 86400000000 for n in range(3))
    assert len(set(np.asarray(original, dtype=np.float32))) == 1
    rebase = CoordinateRebaseV1(days)
    local = tuple(rebase.forward(v) for v in original)
    assert len(set(np.asarray(local, dtype=np.float32))) == 3
    assert tuple(rebase.inverse(v) for v in local) == original
    with pytest.raises(ValueError, match="finite"):
        CoordinateRebaseV1(-1e308).forward(1e308)


def test_resolver_refuses_unsupported_alignment_microseconds_and_overflow():
    request = CalendarResolverInputV1((19754.0, 19755.0), (19754.0, 19755.0), 640, 100, 3)
    with pytest.raises(CalendarResolutionError, match="interval_multiples=False"):
        resolve_calendar_ticks(
            CalendarTickSpecV1(locator=CalendarLocatorV1(interval_multiples=False)), request
        )
    with pytest.raises(CalendarResolutionError, match="microsecond"):
        resolve_calendar_ticks(
            CalendarTickSpecV1(), replace(request, view_limits=(0.0, 0.000000001))
        )
    with pytest.raises(CalendarResolutionError, match="exceeds 2 ticks"):
        resolve_calendar_ticks(CalendarTickSpecV1(max_ticks=2), request)
    with pytest.raises(CalendarResolutionError, match="years 1..9999"):
        resolve_calendar_ticks(CalendarTickSpecV1(), replace(request, view_limits=(-1e100, 1e100)))


def test_old_providers_fail_closed_and_partial_capabilities_remain_distinct():
    descriptor = CalendarTickSpecV1(formatter=CalendarFormatterV1(kind="concise-date"))
    old = AxisProviderCapability("old", "old", "native")
    missing = calendar_missing_capabilities(descriptor, old)
    assert "calendar.descriptor.v1" in missing
    assert "calendar.regeneration.v1" in missing
    assert "calendar.offset_reading.v1" in missing
    assert "calendar.coordinate_rebase.v1" in missing
    provider = replace(
        old,
        supports_calendar_descriptor=True,
        supports_calendar_regeneration=True,
        supports_calendar_offset_reading=True,
        supports_calendar_coordinate_rebase=True,
        calendar_zones=("utc",),
        calendar_formatter_kinds=("concise-date",),
        calendar_algorithms=("matplotlib-3.11.2",),
        calendar_max_ticks=64,
        calendar_runtime="native",
        calendar_frequencies=(0, 1, 3, 4, 5, 6),
        calendar_interval_multiples=(True,),
    )
    assert calendar_missing_capabilities(descriptor, provider) == ()
    assert calendar_missing_capabilities(
        descriptor, replace(provider, supports_calendar_regeneration=False)
    ) == ("calendar.regeneration.v1",)


def test_calendar_scale_preflight_refuses_nonlinear_axes():
    guide = AxisGuide(
        "calendar",
        "view",
        AxisDimension.X,
        AxisSide.BOTTOM,
        tick_spec=TickSpec.calendar_spec(CalendarTickSpecV1()),
    )
    validate_guide_ticks_for_scale(guide, AxisScale())
    with pytest.raises(ValueError, match="calendar-v1 ticks require a linear"):
        validate_guide_ticks_for_scale(guide, AxisScale.log())


def test_calendar_capability_preflight_rejects_view_frequency_and_alignment():
    old = AxisProviderCapability("old", "old", "native")
    request = CalendarResolverInputV1((19754.0, 19755.0), (19754.0, 19755.0), 640, 100, 3)
    missing = calendar_missing_capabilities(CalendarTickSpecV1(), old, request)
    assert "calendar.frequency:4" in missing
    assert "calendar.interval_multiples:True" in missing
    request = replace(request, view_limits=(0.0, 0.000000001))
    assert "calendar.frequency:7" in calendar_missing_capabilities(
        CalendarTickSpecV1(), old, request
    )
    for kw in (
        {"calendar_frequencies": (True,)},
        {"calendar_frequencies": (0, 0)},
        {"calendar_interval_multiples": (1,)},
        {"calendar_max_ticks": True},
        {"supports_calendar_descriptor": "yes"},
    ):
        with pytest.raises(ValueError):
            replace(old, **kw)


def test_calendar_readings_reject_colliding_or_reordered_original_positions():
    for values in ((1.0, 1.0), (2.0, 1.0)):
        with pytest.raises(ValueError, match="strictly increasing distinct"):
            CalendarReadingsV1(values, ("a", "b"), "", 1)


def test_calendar_plain_tags_reject_objects_without_running_methods():
    class Untrusted:
        def __eq__(self, other):
            pytest.fail("untrusted comparison executed")

        def __iter__(self):
            pytest.fail("untrusted iteration executed")

    for create in (
        lambda: CalendarZoneV1(Untrusted()),
        lambda: CalendarLocatorV1(kind=Untrusted()),
        lambda: CalendarFormatterV1(kind=Untrusted()),
        lambda: CalendarFormatterV1(day_names=(Untrusted(),) * 7),
        lambda: CalendarTickSpecV1(algorithm=Untrusted()),
        lambda: CalendarReadingsV1((), (), Untrusted(), 1),
    ):
        with pytest.raises((ValueError, TypeError)):
            create()


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("interval", (1, 2))
@pytest.mark.parametrize("microseconds", (0, 500000))
def test_year_locator_retains_lower_microsecond_search_boundary(reverse, interval, microseconds):
    # Authored stock Matplotlib3.11.2 controls: YearLocator keeps microseconds
    # in the search lower bound although its recurrence emits whole seconds.
    start = datetime(2010, 3, 1, 10, 12, 34, microseconds)
    end = datetime(2020, 3, 1)
    epoch = datetime(1970, 1, 1)
    limits = tuple((v - epoch).total_seconds() / 86400 for v in (start, end))
    if reverse:
        limits = limits[::-1]
    locator = CalendarLocatorV1()
    intervals = tuple(
        (frequency, (interval,) if frequency == 0 else values)
        for frequency, values in locator.intervals
    )
    descriptor = CalendarTickSpecV1(locator=replace(locator, intervals=intervals))
    result = resolve_calendar_ticks(
        descriptor, CalendarResolverInputV1(limits, limits, 640, 100, 1)
    )
    first = 2010 + (interval if microseconds else 0)
    expected = tuple(
        (datetime(year, 1, 1) - epoch).total_seconds() / 86400
        for year in range(first, 2021, interval)
    )
    assert result.values == expected


@pytest.mark.parametrize(
    "epoch",
    ("2024-01-01T00:00:00.500000", "2024-W01-1T00:00:00", "2024-01-01 00:00:00", "20240101T000000"),
)
def test_calendar_epochs_require_canonical_whole_seconds(epoch):
    with pytest.raises(ValueError, match="canonical"):
        CalendarCoordinatesV1(epoch=epoch)


@pytest.mark.parametrize("text", ("bad\x00text", "bad\ud800text"))
def test_calendar_text_rejects_nul_and_surrogates(text):
    with pytest.raises(ValueError, match="NUL or surrogates"):
        CalendarFormatterV1(format=text)
    with pytest.raises(ValueError, match="NUL or surrogates"):
        CalendarReadingsV1((1.0,), (text,), "", 1)
    with pytest.raises(ValueError, match="NUL or surrogates"):
        CalendarReadingsV1((1.0,), ("label",), text, 1)


def test_calendar_expanded_output_refusal_has_structured_resolution_code():
    descriptor = CalendarTickSpecV1(formatter=CalendarFormatterV1(format="%B" * 512))
    request = CalendarResolverInputV1((19967.0, 19968.0), (19967.0, 19968.0), 640, 100, 1)
    with pytest.raises(CalendarResolutionError) as error:
        resolve_calendar_ticks(descriptor, request)
    assert error.value.code == "GSP_CALENDAR_UNSUPPORTED"


def test_calendar_string_tag_normalizes_before_scale_preflight():
    tick = TickSpec(kind="calendar-v1", calendar=CalendarTickSpecV1(), target_count=None)
    assert tick.kind is TickSpecKind.CALENDAR_V1
    guide = AxisGuide("calendar", "view", AxisDimension.X, AxisSide.BOTTOM, tick_spec=tick)
    with pytest.raises(ValueError, match="require a linear"):
        validate_guide_ticks_for_scale(guide, AxisScale.log())


def test_calendar_real_overflow_is_a_validation_error():
    with pytest.raises(ValueError, match="float64 representation"):
        CoordinateRebaseV1(10**400)


def test_historical_epoch_seconds_round_in_source_arithmetic_order():
    descriptor = CalendarTickSpecV1(coordinates=CalendarCoordinatesV1(epoch="0000-12-31T00:00:00"))
    limits = (2.0, 2.0 + 8.0 / 86400)
    actual = resolve_calendar_ticks(
        descriptor, CalendarResolverInputV1(limits, limits, 640, 100, 1)
    )
    assert actual.values == tuple((2 * 86400 + second) / 86400 for second in range(9))
    assert actual.values[3] == 2.0000347222222223
