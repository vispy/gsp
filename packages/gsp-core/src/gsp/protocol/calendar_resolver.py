"""Bounded portable UTC calendar resolver, qualified against a 3.11.2 CPU oracle.

This is a civil-calendar implementation using the standard library. It does not
reconstruct backend tickers or retain a source axis. Version one deliberately
refuses microsecond locators and non-multiple interval alignment.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import datetime, timedelta
import math

from .calendar import (
    CalendarReadingsV1,
    CalendarFormatterV1,
    CalendarLocatorV1,
    CalendarResolverInputV1,
    CalendarTickSpecV1,
    FREQUENCIES,
)


class CalendarResolutionError(ValueError):
    """A structured capability refusal before a renderer mutates its frame."""

    code = "GSP_CALENDAR_UNSUPPORTED"


def _epoch_parts(epoch: str) -> tuple[datetime, float]:
    if epoch == "0000-12-31T00:00:00":
        return datetime(1, 1, 1), 1.0
    return datetime.fromisoformat(epoch), 0.0


def _date(value: float, epoch: str) -> datetime:
    # Match the source's UTC float64 day conversion and distant-epoch rounding.
    try:
        base, adjustment = _epoch_parts(epoch)
        result = base + timedelta(
            microseconds=round(value * 86400000000) - int(adjustment * 86400000000)
        )
        if abs(value) > 70 * 365:
            rounded = round(result.microsecond / 20) * 20
            result = result.replace(microsecond=0) + timedelta(microseconds=rounded)
        return result
    except (ValueError, OverflowError):
        raise CalendarResolutionError("calendar dates must lie in years 1..9999") from None


def _days(value: datetime, epoch: str) -> float:
    # Use integer days and seconds first, retaining source numeric epoch units.
    base, adjustment = _epoch_parts(epoch)
    delta = value - base
    return (
        (delta.days + int(adjustment)) * 86400 + delta.seconds + delta.microseconds / 1e6
    ) / 86400


def _add_months(value: datetime, count: int) -> datetime:
    year, month = divmod(value.year * 12 + value.month - 1 + count, 12)
    return value.replace(
        year=year, month=month + 1, day=min(value.day, monthrange(year, month + 1)[1])
    )


def _frequency(low: datetime, high: datetime, locator: CalendarLocatorV1) -> tuple[int, int]:
    months = (high.year - low.year) * 12 + high.month - low.month
    if _add_months(low, months) > high:
        months -= 1
    remainder = high - _add_months(low, months)
    seconds = (high - low).total_seconds()
    days = (high - low).days
    hours = days * 24 + remainder.seconds // 3600
    minutes = hours * 60 + (remainder.seconds // 60) % 60
    counts = (
        months // 12,
        months,
        days,
        hours,
        minutes,
        math.floor(seconds),
        math.floor(seconds * 1000000),
    )
    intervals = dict(locator.intervals)
    maximums = dict(locator.maxticks)
    for frequency, count in zip(FREQUENCIES, counts):
        if count >= locator.minticks:
            chosen = intervals[frequency][-1]
            for interval in intervals[frequency]:
                if count <= interval * (maximums[frequency] - 1):
                    chosen = interval
                    break
            return frequency, chosen
    return 7, 1


def _positions(
    low: datetime, high: datetime, frequency: int, interval: int, cap: int
) -> list[datetime]:
    values: list[datetime] = []

    def emit(value: datetime) -> None:
        if len(values) >= cap:
            raise CalendarResolutionError(f"calendar output exceeds {cap} ticks")
        values.append(value)

    if frequency == 0:
        first = max((low.year // interval) * interval, 1)
        last = min(math.ceil(high.year / interval) * interval, 9999)
        for year in range(first, last + 1, interval):
            # The qualified YearLocator retains lower-limit microseconds in its
            # inclusive search bound; its recurrence itself emits whole seconds.
            if year == first and low.microsecond:
                continue
            emit(datetime(year, 1, 1))
        return values
    # At most 64 civil years can reach the month/day path under validated minticks;
    # a deterministic operation limit also protects future changes to selection.
    steps = 0
    if frequency in (1, 3):
        year, month = low.year, low.month
        while (year, month) <= (high.year, high.month):
            steps += 1
            if steps > 10000:
                raise CalendarResolutionError("calendar civil iteration bound exceeded")
            if frequency == 1:
                days: tuple[int, ...] | range = (1,) if (month - 1) % interval == 0 else ()
            elif interval == 14:
                days = (1, 15)
            elif interval == 7:
                days = (1, 8, 15, 22)
            else:
                days = range(1, monthrange(year, month)[1] + 1, interval)
            for day in days:
                date = datetime(year, month, day)
                if low <= date <= high:
                    emit(date)
            month += 1
            if month == 13:
                year, month = year + 1, 1
        return values
    unit = {4: timedelta(hours=1), 5: timedelta(minutes=1), 6: timedelta(seconds=1)}[frequency]
    if frequency == 4:
        current = low.replace(minute=0, second=0, microsecond=0)
    elif frequency == 5:
        current = low.replace(second=0, microsecond=0)
    else:
        current = low.replace(microsecond=0)
    while current <= high:
        steps += 1
        if steps > 10000:
            raise CalendarResolutionError("calendar civil iteration bound exceeded")
        component = {4: current.hour, 5: current.minute, 6: current.second}[frequency]
        if component % interval == 0 and current >= low:
            emit(current)
        try:
            current += unit
        except OverflowError:
            break
    return values


def _format(date: datetime, literal: str, formatter: CalendarFormatterV1) -> str:
    values = {
        "%": "%",
        "Y": str(date.year),
        "y": f"{date.year % 100:02d}",
        "m": f"{date.month:02d}",
        "d": f"{date.day:02d}",
        "H": f"{date.hour:02d}",
        "M": f"{date.minute:02d}",
        "S": f"{date.second:02d}",
        "f": f"{date.microsecond:06d}",
        "b": formatter.month_abbreviations[date.month - 1],
        "B": formatter.month_names[date.month - 1],
        "a": formatter.day_abbreviations[date.weekday()],
        "A": formatter.day_names[date.weekday()],
        "j": f"{date.timetuple().tm_yday:03d}",
        "w": str((date.weekday() + 1) % 7),
        "z": "+0000",
        "Z": "UTC",
    }
    result = []
    i = 0
    while i < len(literal):
        if literal[i] == "%":
            result.append(values[literal[i + 1]])
            i += 2
        else:
            result.append(literal[i])
            i += 1
    return "".join(result)


def calendar_auto_date_literal(formatter: CalendarFormatterV1, frequency: int) -> str:
    """Select an auto literal from the locator frequency's unit in days.

    This pure selection is shared by providers compiling per-frequency literals.
    Tick intervals and the distance between positions do not affect selection.
    """
    if type(formatter) is not CalendarFormatterV1 or formatter.kind != "auto-date":
        raise TypeError("auto literal selection requires an auto-date formatter")
    units = {0: 365.0, 1: 30.0, 3: 1.0, 4: 1 / 24, 5: 1 / 1440, 6: 1 / 86400}
    if type(frequency) is not int or frequency not in units:
        raise CalendarResolutionError("unsupported auto-date calendar frequency")
    unit = units[frequency]
    return next(
        (literal for key, literal in formatter.scaled if key >= unit), formatter.default_format
    )


def _labels(
    dates: list[datetime], formatter: CalendarFormatterV1, reverse: bool, frequency: int
) -> tuple[tuple[str, ...], str]:
    if formatter.kind == "date-format":
        return tuple(_format(d, formatter.format, formatter) for d in dates), ""
    if formatter.kind == "auto-date":
        literal = calendar_auto_date_literal(formatter, frequency)
        return tuple(_format(d, literal, formatter) for d in dates), ""
    components = [(d.year, d.month, d.day, d.hour, d.minute, d.second) for d in dates]
    level = 5
    show_offset = formatter.show_offset
    for candidate in range(5, -1, -1):
        unique = {parts[candidate] for parts in components}
        if len(unique) > 1:
            level = candidate
            if level < 2 and 1 in unique:
                show_offset = False
            break
    zero = (0, 1, 1, 0, 0, 0)
    labels = []
    for date, parts in zip(dates, components):
        is_zero = parts[level] == zero[level] if level < 5 else date.second == date.microsecond == 0
        literal = (formatter.zero_formats if is_zero else formatter.formats)[level]
        labels.append(_format(date, literal, formatter))
    if level == 5:
        trailing = [len(label) - len(label.rstrip("0")) for label in labels if "." in label]
        trim = min(trailing, default=0)
        if trim:
            labels = [label[:-trim].rstrip(".") if "." in label else label for label in labels]
    offset = ""
    if show_offset and dates:
        offset = _format(dates[0 if reverse else -1], formatter.offset_formats[level], formatter)
    return tuple(labels), offset


def calendar_required_frequency(
    descriptor: CalendarTickSpecV1, request: CalendarResolverInputV1
) -> int:
    """Return the qualified automatic frequency for per-view capability preflight."""
    if type(descriptor) is not CalendarTickSpecV1 or type(request) is not CalendarResolverInputV1:
        raise TypeError("calendar resolution requires typed descriptor and request")
    low, high = sorted(_date(v, descriptor.coordinates.epoch) for v in request.view_limits)
    if low == high:
        raise CalendarResolutionError("calendar limits collapse under source date conversion")
    return _frequency(low, high, descriptor.locator)[0]


def resolve_calendar_ticks(
    descriptor: CalendarTickSpecV1, request: CalendarResolverInputV1
) -> CalendarReadingsV1:
    """Resolve original float64 epoch-day readings for one directional view revision.

    Pixel allocation, DPI and data range belong to the immutable request/cache key;
    the qualified source AutoDateLocator selects its frequency from view limits.
    Unsupported cases raise before any partial readings are returned.
    """
    if type(descriptor) is not CalendarTickSpecV1 or type(request) is not CalendarResolverInputV1:
        raise TypeError("calendar resolution requires typed descriptor and request")
    if not descriptor.locator.interval_multiples:
        raise CalendarResolutionError("interval_multiples=False is not implemented")
    epoch = descriptor.coordinates.epoch
    reverse = request.view_limits[0] > request.view_limits[1]
    low, high = sorted(_date(v, epoch) for v in request.view_limits)
    if low == high:
        raise CalendarResolutionError("calendar limits collapse under source date conversion")
    frequency, interval = _frequency(low, high, descriptor.locator)
    if frequency == 7:
        raise CalendarResolutionError("microsecond calendar frequency is not implemented")
    dates = _positions(low, high, frequency, interval, descriptor.max_ticks)
    if not dates:
        dates = [low, high]
    values = tuple(_days(date, epoch) for date in dates)
    if any(right <= left for left, right in zip(values, values[1:])):
        raise CalendarResolutionError(
            "calendar source positions must be strictly increasing and distinct"
        )
    # Formatting uses source num2date rounding even when generation was exact.
    labels, offset = _labels(
        [_date(v, epoch) for v in values], descriptor.formatter, reverse, frequency
    )
    try:
        return CalendarReadingsV1(values, labels, offset, request.revision)
    except ValueError as error:
        raise CalendarResolutionError(str(error)) from None
