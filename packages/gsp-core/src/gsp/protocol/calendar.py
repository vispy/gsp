"""Detached UTC calendar authority and readings; no rendering backend dependencies.

Algorithm identity names the authored Matplotlib 3.11.2 oracle, not a dependency.
Only the supported UTC/C-locale slice is representable in version one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
import math
import re
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .capabilities import AxisProviderCapability


CALENDAR_ALGORITHM = "matplotlib-3.11.2"
CALENDAR_MAX_TICKS = 64
FREQUENCIES = (0, 1, 3, 4, 5, 6, 7)
DEFAULT_INTERVALS = (
    (0, (1, 2, 4, 5, 10, 20, 40, 50, 100, 200, 400, 500, 1000, 2000, 4000, 5000, 10000)),
    (1, (1, 2, 3, 4, 6)),
    (3, (1, 2, 4, 7, 14)),
    (4, (1, 2, 3, 4, 6, 12)),
    (5, (1, 5, 10, 15, 30)),
    (6, (1, 5, 10, 15, 30)),
    (
        7,
        (
            1,
            2,
            5,
            10,
            20,
            50,
            100,
            200,
            500,
            1000,
            2000,
            5000,
            10000,
            20000,
            50000,
            100000,
            200000,
            500000,
            1000000,
        ),
    ),
)
DEFAULT_MAXTICKS = ((0, 11), (1, 12), (3, 11), (4, 12), (5, 11), (6, 11), (7, 8))
MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _real(value: Any, name: str) -> float:
    if type(value) is not int and type(value) is not float:
        raise ValueError(f"{name} must be a plain finite real")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} exceeds float64 representation") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a plain finite real")
    return result


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _sequence(value: Any, name: str, limit: int) -> tuple[Any, ...]:
    if (type(value) is not tuple and type(value) is not list) or len(value) > limit:
        raise ValueError(f"{name} must be a bounded plain sequence")
    return tuple(value)


def _text(value: Any, name: str, limit: int) -> str:
    if (
        type(value) is not str
        or len(value) > limit
        or any(character == "\x00" or 0xD800 <= ord(character) <= 0xDFFF for character in value)
    ):
        raise ValueError(f"{name} requires bounded plain Unicode text without NUL or surrogates")
    return value


def _literal(value: str) -> str:
    value = _text(value, "calendar format", 1024)
    # Locale-sensitive directives are expanded using detached tables, never process locale.
    index = 0
    while index < len(value):
        if value[index] == "%":
            index += 1
            if index == len(value) or value[index] not in "%YymdHMSfbBaAjwzZ":
                raise ValueError("unsupported calendar formatting directive")
        index += 1
    return value


@dataclass(frozen=True, slots=True)
class CalendarCoordinatesV1:
    epoch: str = "1970-01-01T00:00:00"
    unit: str = "day"
    calendar: str = "proleptic-gregorian"
    interpretation: str = "utc"

    def __post_init__(self) -> None:
        if (
            type(self.epoch) is not str
            or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}", self.epoch)
            is None
        ):
            raise ValueError("calendar epoch requires canonical YYYY-MM-DDTHH:MM:SS UTC")
        try:
            epoch = datetime.fromisoformat(
                "0001-01-01T00:00:00" if self.epoch == "0000-12-31T00:00:00" else self.epoch
            )
        except ValueError:
            raise ValueError("calendar epoch must be an ISO UTC string") from None
        if epoch.tzinfo is not None or "T" not in self.epoch:
            raise ValueError("calendar epoch must be timezone-free ISO UTC")
        if any(type(x) is not str for x in (self.unit, self.calendar, self.interpretation)):
            raise ValueError("calendar coordinate tags must be plain strings")
        if (self.unit, self.calendar, self.interpretation) != ("day", "proleptic-gregorian", "utc"):
            raise ValueError("unsupported calendar coordinates")


@dataclass(frozen=True, slots=True)
class CalendarZoneV1:
    kind: str = "utc"

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind != "utc":
            raise ValueError("calendar-v1 supports UTC only")


@dataclass(frozen=True, slots=True)
class CalendarLocatorV1:
    kind: str = "auto"
    zone: CalendarZoneV1 = field(default_factory=CalendarZoneV1)
    minticks: int = 5
    maxticks: tuple[tuple[int, int], ...] = DEFAULT_MAXTICKS
    interval_multiples: bool = True
    intervals: tuple[tuple[int, tuple[int, ...]], ...] = DEFAULT_INTERVALS

    def __post_init__(self) -> None:
        if (
            type(self.kind) is not str
            or self.kind != "auto"
            or type(self.zone) is not CalendarZoneV1
        ):
            raise ValueError("calendar-v1 requires an auto UTC locator")
        _integer(self.minticks, "minticks", 1, CALENDAR_MAX_TICKS)
        if type(self.interval_multiples) is not bool:
            raise ValueError("interval_multiples must be bool")
        for name in ("maxticks", "intervals"):
            pairs = _sequence(getattr(self, name), name, len(FREQUENCIES))
            normalized = []
            seen = set()
            for pair in pairs:
                pair = _sequence(pair, name, 2)
                if len(pair) != 2 or type(pair[0]) is not int or pair[0] not in FREQUENCIES:
                    raise ValueError("unknown calendar frequency")
                frequency, value = pair
                if frequency in seen:
                    raise ValueError("duplicate calendar frequency")
                seen.add(frequency)
                if name == "maxticks":
                    value = _integer(value, name, 2, CALENDAR_MAX_TICKS)
                else:
                    value = _sequence(value, name, 64)
                    if not value:
                        raise ValueError("interval lists must not be empty")
                    for entry in value:
                        _integer(entry, "calendar interval", 1, 1000000)
                    if tuple(sorted(set(value))) != value:
                        raise ValueError("calendar intervals must be strictly increasing")
                normalized.append((frequency, value))
            if seen != set(FREQUENCIES):
                raise ValueError("calendar frequency table must be complete")
            object.__setattr__(self, name, tuple(sorted(normalized)))


@dataclass(frozen=True, slots=True)
class CalendarFormatterV1:
    kind: str = "date-format"
    zone: CalendarZoneV1 = field(default_factory=CalendarZoneV1)
    format: str = "%Y-%m-%d"
    formats: tuple[str, ...] = ("%Y", "%b", "%d", "%H:%M", "%H:%M", "%S.%f")
    zero_formats: tuple[str, ...] = ("", "%Y", "%b", "%b-%d", "%H:%M", "%H:%M")
    offset_formats: tuple[str, ...] = ("", "%Y", "%Y-%b", "%Y-%b-%d", "%Y-%b-%d", "%Y-%b-%d %H:%M")
    show_offset: bool = True
    locale: str = "C"
    month_names: tuple[str, ...] = MONTH_NAMES
    month_abbreviations: tuple[str, ...] = tuple(x[:3] for x in MONTH_NAMES)
    day_names: tuple[str, ...] = DAY_NAMES
    day_abbreviations: tuple[str, ...] = tuple(x[:3] for x in DAY_NAMES)

    scaled: tuple[tuple[float, str], ...] = field(default=(), kw_only=True)
    default_format: str = field(default="%Y-%m-%d", kw_only=True)

    def __post_init__(self) -> None:
        if (
            type(self.kind) is not str
            or self.kind not in ("date-format", "concise-date", "auto-date")
            or type(self.zone) is not CalendarZoneV1
        ):
            raise ValueError("unsupported calendar formatter")
        if type(self.locale) is not str or self.locale != "C" or type(self.show_offset) is not bool:
            raise ValueError("calendar-v1 requires C locale and boolean show_offset")
        pairs = _sequence(self.scaled, "scaled", 64)
        normalized = []
        seen = set()
        for pair in pairs:
            pair = _sequence(pair, "scaled pair", 2)
            if len(pair) != 2:
                raise ValueError("scaled pairs need two entries")
            key = _real(pair[0], "scaled threshold")
            if key <= 0 or (type(pair[0]) is int and int(key) != pair[0]):
                raise ValueError("scaled thresholds require exact positive float64 values")
            if key in seen:
                raise ValueError("duplicate normalized scaled threshold")
            seen.add(key)
            normalized.append((key, _literal(pair[1])))
        object.__setattr__(self, "scaled", tuple(sorted(normalized)))
        _literal(self.default_format)
        if self.kind != "auto-date" and (self.scaled or self.default_format != "%Y-%m-%d"):
            raise ValueError("auto fields require auto-date formatter")
        _literal(self.format)
        for name in ("formats", "zero_formats", "offset_formats"):
            value = _sequence(getattr(self, name), name, 6)
            if len(value) != 6:
                raise ValueError("concise calendar format arrays need six entries")
            object.__setattr__(self, name, tuple(_literal(x) for x in value))
        for name, expected in (
            ("month_names", MONTH_NAMES),
            ("month_abbreviations", tuple(x[:3] for x in MONTH_NAMES)),
            ("day_names", DAY_NAMES),
            ("day_abbreviations", tuple(x[:3] for x in DAY_NAMES)),
        ):
            value = _sequence(getattr(self, name), name, len(expected))
            if any(type(x) is not str for x in value) or value != expected:
                raise ValueError("calendar-v1 supports detached C locale tables only")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class CalendarTickSpecV1:
    coordinates: CalendarCoordinatesV1 = field(default_factory=CalendarCoordinatesV1)
    locator: CalendarLocatorV1 = field(default_factory=CalendarLocatorV1)
    formatter: CalendarFormatterV1 = field(default_factory=CalendarFormatterV1)
    algorithm: str = CALENDAR_ALGORITHM
    max_ticks: int = CALENDAR_MAX_TICKS

    def __post_init__(self) -> None:
        for name, cls in (
            ("coordinates", CalendarCoordinatesV1),
            ("locator", CalendarLocatorV1),
            ("formatter", CalendarFormatterV1),
        ):
            if type(getattr(self, name)) is not cls:
                raise TypeError(f"{name} requires {cls.__name__}")
        if type(self.algorithm) is not str or self.algorithm != CALENDAR_ALGORITHM:
            raise ValueError("unsupported calendar algorithm")
        _integer(self.max_ticks, "max_ticks", 2, CALENDAR_MAX_TICKS)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.formatter.kind == "auto-date":
            data["formatter"]["scaled"] = [list(pair) for pair in self.formatter.scaled]
        else:
            del data["formatter"]["scaled"]
            del data["formatter"]["default_format"]
        return {"schema": "gsp.calendar_tick_spec.v1", **data}

    @classmethod
    def from_dict(cls, data: Any) -> CalendarTickSpecV1:
        data = _record(data, {"schema", *(f.name for f in fields(cls))})
        schema = data.pop("schema")
        if type(schema) is not str or schema != "gsp.calendar_tick_spec.v1":
            raise ValueError("unsupported calendar schema")
        for name, record in (
            ("coordinates", CalendarCoordinatesV1),
            ("locator", CalendarLocatorV1),
            ("formatter", CalendarFormatterV1),
        ):
            keys = {f.name for f in fields(record)}
            if record is CalendarFormatterV1:
                legacy_keys = keys - {"scaled", "default_format"}
                candidate = data[name]
                if type(candidate) is dict and len(candidate) == len(legacy_keys):
                    value = _record(candidate, legacy_keys)
                    if type(value["kind"]) is not str or value["kind"] not in (
                        "date-format",
                        "concise-date",
                    ):
                        raise ValueError("extended formatter fields required for auto-date")
                else:
                    value = _record(candidate, keys)
            else:
                value = _record(data[name], keys)
            if "zone" in value:
                value["zone"] = CalendarZoneV1(**_record(value["zone"], {"kind"}))
            data[name] = record(**value)
        return cls(**data)


def _record(data: Any, keys: set[str]) -> dict[str, Any]:
    if type(data) is not dict or any(type(key) is not str for key in data) or set(data) != keys:
        raise ValueError(f"calendar record requires exactly {sorted(keys)}")
    return dict(data)


@dataclass(frozen=True, slots=True)
class CalendarResolverInputV1:
    view_limits: tuple[float, float]
    data_limits: tuple[float, float]
    pixel_length: float
    dpi: float
    revision: int

    def __post_init__(self) -> None:
        for name in ("view_limits", "data_limits"):
            value = _sequence(getattr(self, name), name, 2)
            if len(value) != 2:
                raise ValueError("calendar ranges need two values")
            value = tuple(_real(x, name) for x in value)
            if value[0] == value[1]:
                raise ValueError("calendar ranges must be nondegenerate")
            object.__setattr__(self, name, value)
        for name in ("pixel_length", "dpi"):
            scalar = _real(getattr(self, name), name)
            if scalar <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, scalar)
        _integer(self.revision, "revision", 0, 2**63 - 1)


@dataclass(frozen=True, slots=True)
class CalendarReadingsV1:
    values: tuple[float, ...]
    labels: tuple[str, ...]
    offset_text: str
    revision: int

    def __post_init__(self) -> None:
        values = _sequence(self.values, "values", CALENDAR_MAX_TICKS)
        labels = _sequence(self.labels, "labels", CALENDAR_MAX_TICKS)
        if len(values) != len(labels):
            raise ValueError("calendar labels and positions must match")
        object.__setattr__(self, "values", tuple(_real(x, "position") for x in values))
        if any(right <= left for left, right in zip(self.values, self.values[1:])):
            raise ValueError("calendar readings require strictly increasing distinct positions")
        _text(self.offset_text, "calendar offset", 4096)
        for label in labels:
            _text(label, "calendar label", 4096)
        object.__setattr__(self, "labels", labels)
        _integer(self.revision, "revision", 0, 2**63 - 1)


@dataclass(frozen=True, slots=True)
class CoordinateRebaseV1:
    """Private numeric mapping only; this record makes no renderer precision claim."""

    origin_days: float
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin_days", _real(self.origin_days, "origin_days"))
        object.__setattr__(self, "scale", _real(self.scale, "scale"))
        if self.scale <= 0:
            raise ValueError("coordinate rebase scale must be positive")

    def forward(self, original_days: float) -> float:
        return _real(
            (_real(original_days, "original_days") - self.origin_days) * self.scale, "local"
        )

    def inverse(self, local: float) -> float:
        return _real(_real(local, "local") / self.scale + self.origin_days, "original_days")


def calendar_missing_capabilities(
    descriptor: CalendarTickSpecV1,
    provider: AxisProviderCapability,
    request: CalendarResolverInputV1 | None = None,
) -> tuple[str, ...]:
    """Names a provider must satisfy before any calendar scene mutation."""
    if type(descriptor) is not CalendarTickSpecV1:
        raise TypeError("descriptor requires CalendarTickSpecV1")
    required: tuple[str, ...] = ("descriptor", "regeneration", "coordinate_rebase")
    if descriptor.formatter.kind == "concise-date" and descriptor.formatter.show_offset:
        required += ("offset_reading",)
    missing = [
        f"calendar.{name}.v1"
        for name in required
        if not getattr(provider, f"supports_calendar_{name}", False)
    ]
    for name, value in (
        ("zones", "utc"),
        ("formatter_kinds", descriptor.formatter.kind),
        ("algorithms", descriptor.algorithm),
    ):
        if value not in getattr(provider, f"calendar_{name}", ()):
            missing.append(f"calendar.{name}:{value}")
    if descriptor.locator.interval_multiples not in getattr(
        provider, "calendar_interval_multiples", ()
    ):
        missing.append(f"calendar.interval_multiples:{descriptor.locator.interval_multiples}")
    if request is not None:
        from .calendar_resolver import calendar_required_frequency

        frequency = calendar_required_frequency(descriptor, request)
        if frequency not in getattr(provider, "calendar_frequencies", ()):
            missing.append(f"calendar.frequency:{frequency}")
    if getattr(provider, "calendar_max_ticks", 0) < descriptor.max_ticks:
        missing.append(f"calendar.max_ticks:{descriptor.max_ticks}")
    if getattr(provider, "calendar_runtime", "none") not in ("host", "native", "wasm"):
        missing.append("calendar.runtime")
    return tuple(missing)
