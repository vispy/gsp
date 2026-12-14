"""AutoDate selection and strict detached wire authority; no Matplotlib dependency."""

from dataclasses import asdict, fields, replace
from datetime import datetime, timedelta
from decimal import Decimal
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
from gsp.protocol import (
    AxisProviderCapability,
    CalendarCoordinatesV1,
    CalendarFormatterV1,
    CalendarResolutionError,
    CalendarResolverInputV1,
    CalendarTickSpecV1,
    calendar_auto_date_literal,
    calendar_missing_capabilities,
    calendar_required_frequency,
    resolve_calendar_ticks,
)

FIXTURES = Path(__file__).parent / "fixtures"
ORACLE = json.loads((FIXTURES / "calendar_auto_3112.json").read_text())


def test_legacy_wire_fixture_and_signature_stay_compatible():
    frozen = json.loads((FIXTURES / "calendar_3112.json").read_text())
    for record in frozen["descriptors"]:
        restored = CalendarTickSpecV1.from_dict(record)
        assert json.loads(json.dumps(restored.to_dict())) == record
        extended = asdict(restored)
        extended["schema"] = "gsp.calendar_tick_spec.v1"
        assert CalendarTickSpecV1.from_dict(extended) == restored
    parameters = inspect.signature(CalendarFormatterV1).parameters
    assert parameters["scaled"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["default_format"].kind is inspect.Parameter.KEYWORD_ONLY
    assert all(not f.kw_only for f in fields(CalendarFormatterV1)[:-2])


def test_auto_wire_is_numeric_ordered_and_detached():
    pairs = [[30, " 月 %b "], [1, ""], [1 / 24, "%f %% %Z"]]
    formatter = CalendarFormatterV1(kind="auto-date", scaled=pairs)
    descriptor = CalendarTickSpecV1(formatter=formatter)
    pairs[0][1] = "mutated"
    encoded = descriptor.to_dict()
    assert encoded["formatter"]["scaled"] == [[1 / 24, "%f %% %Z"], [1.0, ""], [30.0, " 月 %b "]]
    restored = CalendarTickSpecV1.from_dict(json.loads(json.dumps(encoded)))
    assert restored == descriptor
    encoded["formatter"]["scaled"][0][1] = "mutated"
    assert restored == descriptor
    assert (
        CalendarTickSpecV1.from_dict({"schema": "gsp.calendar_tick_spec.v1", **asdict(descriptor)})
        == descriptor
    )


@pytest.mark.parametrize("kind", ["date-format", "concise-date", "auto-date", "unknown"])
def test_exact_legacy_and_extended_wire_shapes(kind):
    data = CalendarTickSpecV1().to_dict()
    data["formatter"]["kind"] = kind
    if kind in ("auto-date", "unknown"):
        with pytest.raises(ValueError):
            CalendarTickSpecV1.from_dict(data)
    for key, value in (("scaled", []), ("default_format", "%Y-%m-%d")):
        partial = json.loads(json.dumps(data))
        partial["formatter"][key] = value
        with pytest.raises(ValueError):
            CalendarTickSpecV1.from_dict(partial)
    data["formatter"].update(scaled=[], default_format="%Y-%m-%d")
    if kind == "unknown":
        with pytest.raises(ValueError):
            CalendarTickSpecV1.from_dict(data)
    else:
        assert CalendarTickSpecV1.from_dict(data).formatter.kind == kind
    data["formatter"]["extra"] = 0
    with pytest.raises(ValueError):
        CalendarTickSpecV1.from_dict(data)


class Hostile:
    def __float__(self):
        raise AssertionError("conversion callback")

    def __lt__(self, other):
        raise AssertionError("comparison callback")


class FloatSubclass(float):
    def __float__(self):
        raise AssertionError("subclass conversion callback")


class IntSubclass(int):
    pass


@pytest.mark.parametrize(
    "key",
    [
        True,
        0,
        -0.0,
        -1,
        float("nan"),
        float("inf"),
        10**400,
        2**53 + 1,
        1j,
        "1",
        datetime(2024, 1, 1),
        timedelta(days=1),
        np.float64(1),
        np.int64(1),
        np.timedelta64(1, "D"),
        Decimal(1),
        Hostile(),
        FloatSubclass(1),
        IntSubclass(1),
    ],
)
def test_thresholds_refuse_nonplain_or_inexact_numbers_without_hooks(key):
    with pytest.raises(ValueError):
        CalendarFormatterV1(kind="auto-date", scaled=[(key, "%Y")])


@pytest.mark.parametrize(
    "scaled",
    [
        {1: "%Y"},
        [(1, "%Y")] * 65,
        [(1, "%Y"), (1.0, "%m")],
        [(1,)],
        [(1, "%Y", "extra")],
        [Hostile()],
    ],
)
def test_scaled_bounds_pairs_and_normalized_duplicates(scaled):
    with pytest.raises(ValueError):
        CalendarFormatterV1(kind="auto-date", scaled=scaled)


@pytest.mark.parametrize("literal", ["%", "%c", "a\x00", "\ud800", "x" * 1025, Hostile()])
def test_every_literal_is_validated_even_if_unreachable(literal):
    with pytest.raises(ValueError):
        CalendarFormatterV1(kind="auto-date", scaled=[(1e-300, literal)])
    with pytest.raises(ValueError):
        CalendarFormatterV1(kind="auto-date", default_format=literal)


@pytest.mark.parametrize("kind", ["date-format", "concise-date"])
def test_old_kinds_refuse_active_auto_fields(kind):
    with pytest.raises(ValueError):
        CalendarFormatterV1(kind=kind, scaled=[(1, "%Y")])
    with pytest.raises(ValueError):
        CalendarFormatterV1(kind=kind, default_format="")


@pytest.mark.parametrize("row", ORACLE["rows"], ids=lambda row: row["name"])
def test_auto_resolution_replays_frozen_3112_oracle(row):
    index = ORACLE["rows"].index(row)
    scaled = ORACLE["stock"] if index < 6 else ORACLE["custom"]
    if row["name"] == "empty":
        scaled = []
    formatter = CalendarFormatterV1(
        kind="auto-date",
        scaled=scaled,
        default_format=ORACLE["custom_default"] if index >= 6 else "%Y-%m-%d",
    )
    descriptor = CalendarTickSpecV1(formatter=formatter)
    request = CalendarResolverInputV1(
        row["limits"], row["limits"], row["pixels"], row["dpi"], index
    )
    assert calendar_required_frequency(descriptor, request) == row["frequency"]
    assert calendar_auto_date_literal(formatter, row["frequency"]) == row["literal"]
    reading = resolve_calendar_ticks(descriptor, request)
    assert reading.values == tuple(row["values"])
    assert reading.labels == tuple(row["labels"])
    assert reading.offset_text == row["offset"] == ""
    assert reading.revision == index
    shifted = replace(descriptor, coordinates=CalendarCoordinatesV1(epoch="2024-02-27T00:00:00"))
    shift = (datetime(2024, 2, 27) - datetime(1970, 1, 1)).days
    limits = tuple(value - shift for value in row["limits"])
    shifted_reading = resolve_calendar_ticks(
        shifted, replace(request, view_limits=limits, data_limits=limits)
    )
    assert shifted_reading.labels == reading.labels
    assert tuple(value + shift for value in shifted_reading.values) == reading.values


def test_exact_threshold_equality_all_six_slots_and_fallback():
    units = [(0, 365.0), (1, 30.0), (3, 1.0), (4, 1 / 24), (5, 1 / 1440), (6, 1 / 86400)]
    formatter = CalendarFormatterV1(
        kind="auto-date", scaled=[(unit, str(code)) for code, unit in units]
    )
    for frequency, unit in units:
        assert calendar_auto_date_literal(formatter, frequency) == str(frequency)
        below = CalendarFormatterV1(
            kind="auto-date", scaled=[(math.nextafter(unit, 0), "below"), (unit, "equal")]
        )
        assert calendar_auto_date_literal(below, frequency) == "equal"
    assert calendar_auto_date_literal(CalendarFormatterV1(kind="auto-date"), 3) == "%Y-%m-%d"
    for invalid in (7, 2, -1, True, 3.0, Hostile()):
        with pytest.raises(CalendarResolutionError):
            calendar_auto_date_literal(formatter, invalid)


def test_auto_capability_opt_in_does_not_require_offset_and_defaults_stay_disabled():
    descriptor = CalendarTickSpecV1(formatter=CalendarFormatterV1(kind="auto-date"))
    assert "calendar.formatter_kinds:auto-date" in calendar_missing_capabilities(
        descriptor, AxisProviderCapability("default", "test", "strict")
    )
    provider = AxisProviderCapability(
        "auto",
        "test",
        "strict",
        supports_calendar_descriptor=True,
        supports_calendar_regeneration=True,
        supports_calendar_coordinate_rebase=True,
        calendar_zones=("utc",),
        calendar_formatter_kinds=("auto-date",),
        calendar_algorithms=(descriptor.algorithm,),
        calendar_interval_multiples=(True,),
        calendar_max_ticks=64,
        calendar_runtime="host",
    )
    assert calendar_missing_capabilities(descriptor, provider) == ()
    request = CalendarResolverInputV1((0, 10), (0, 10), 640, 100, 1)
    assert calendar_missing_capabilities(descriptor, provider, request) == ("calendar.frequency:3",)


def test_auto_inactive_fields_do_not_change_labels_and_unsupported_views_refuse():
    formatter = CalendarFormatterV1(
        kind="auto-date",
        format="IGNORED",
        formats=("ignored",) * 6,
        zero_formats=("zero",) * 6,
        offset_formats=("offset",) * 6,
        scaled=[(1, "  %S.%f %% 月  ")],
    )
    descriptor = CalendarTickSpecV1(formatter=formatter)
    request = CalendarResolverInputV1((19780, 19781.5), (19780, 19781.5), 640, 100, 1)
    reading = resolve_calendar_ticks(descriptor, request)
    assert reading.offset_text == ""
    assert set(reading.labels) == {"  00.000000 % 月  "}
    assert (
        resolve_calendar_ticks(
            replace(descriptor, formatter=replace(formatter, show_offset=False)), request
        )
        == reading
    )
    with pytest.raises(CalendarResolutionError, match="interval_multiples"):
        resolve_calendar_ticks(
            replace(descriptor, locator=replace(descriptor.locator, interval_multiples=False)),
            request,
        )
    with pytest.raises(CalendarResolutionError, match="microsecond"):
        resolve_calendar_ticks(descriptor, replace(request, view_limits=(0, 1e-10)))


class EqualityHookMeta(type):
    def __eq__(cls, other):
        raise AssertionError("metaclass equality callback")


class ForeignThreshold(metaclass=EqualityHookMeta):
    def __float__(self):
        raise AssertionError("foreign conversion callback")


class ForeignList(list, metaclass=EqualityHookMeta):
    def __len__(self):
        raise AssertionError("foreign length callback")

    def __iter__(self):
        raise AssertionError("foreign iteration callback")


class ForeignTuple(tuple, metaclass=EqualityHookMeta):
    def __len__(self):
        raise AssertionError("foreign length callback")

    def __iter__(self):
        raise AssertionError("foreign iteration callback")


class ForeignString(str, metaclass=EqualityHookMeta):
    def __len__(self):
        raise AssertionError("foreign literal length callback")


@pytest.mark.parametrize("route", ["constructor", "dictionary"])
@pytest.mark.parametrize(
    "changes",
    [
        {"scaled": [(ForeignThreshold(), "x")]},
        {"scaled": ForeignList([(1, "x")])},
        {"scaled": ForeignTuple([(1, "x")])},
        {"scaled": [ForeignList([1, "x"])]},
        {"scaled": [ForeignTuple([1, "x"])]},
        {"scaled": [(1, ForeignString("x"))]},
        {"default_format": ForeignString("x")},
    ],
)
def test_auto_ingress_rejects_hostile_metaclasses_before_any_hook(route, changes):
    # Equality, conversion, length and iteration hooks all raise AssertionError;
    # a normal ValueError proves rejection happened before any callback.
    with pytest.raises(ValueError):
        if route == "constructor":
            CalendarFormatterV1(kind="auto-date", **changes)
        else:
            record = CalendarTickSpecV1(formatter=CalendarFormatterV1(kind="auto-date")).to_dict()
            record["formatter"].update(changes)
            CalendarTickSpecV1.from_dict(record)


@pytest.mark.parametrize(
    "name",
    [
        "calendar_zones",
        "calendar_formatter_kinds",
        "calendar_algorithms",
        "calendar_frequencies",
        "calendar_interval_multiples",
    ],
)
@pytest.mark.parametrize("container", [ForeignList, ForeignTuple])
def test_calendar_capability_sequences_reject_hostile_metaclass_without_hooks(name, container):
    with pytest.raises(ValueError, match="bounded sequence"):
        AxisProviderCapability("auto", "test", "strict", **{name: container()})
