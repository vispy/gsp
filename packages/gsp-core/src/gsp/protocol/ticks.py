"""Deterministic reference tick resolution for semantic axis guides."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

from .guides import AxisDimension, MinorTickKind, MinorTickSpec, TickSpec, TickSpecKind
from .scales import AxisScale, AxisScaleKind


@dataclass(frozen=True, slots=True)
class ResolvedTicks:
    """Resolved tick values and labels for one axis guide."""

    values: tuple[float, ...]
    labels: tuple[str, ...]
    step: float | None
    source: TickSpecKind
    # GSP-SCENE-030/034: unlabelled minor tick positions inside the range.
    minor_values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if len(self.values) != len(self.labels):
            raise ValueError("resolved tick labels must match resolved tick values")


# GSP-SCENE-030: Matplotlib's Axis.get_tick_space assumes tick labels at most this many
# font sizes wide (x) or tall (y) per tick; LogLocator clips the result to [2, 9].
LOG_TICK_SPACE_EM = {AxisDimension.X: 3.0, AxisDimension.Y: 2.0}
LOG_NUMTICKS_AUTO_RANGE = (2, 9)
_SUPERSCRIPTS = str.maketrans(
    "-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
)


def log_tick_space(
    axis_length_px: float, tick_label_font_size_px: float, dimension: AxisDimension | str
) -> int:
    """Ticks that fit along an axis, as Matplotlib 3.11 ``Axis.get_tick_space``."""
    dimension = AxisDimension(dimension)
    size = tick_label_font_size_px * LOG_TICK_SPACE_EM[dimension]
    if not math.isfinite(axis_length_px) or axis_length_px < 0:
        raise ValueError("axis_length_px must be finite and non-negative")
    if size <= 0:
        return 2**31 - 1
    return int(math.floor(axis_length_px / size))


def log_tick_label(value: float, base: float = 10.0) -> str:
    """Label of a decade tick, ``10⁻³``: Matplotlib's LogFormatterSciNotation in Unicode.

    One renderer for imported and regenerated labels (U-05); the exponent is written
    with Unicode superscript digits and minus sign instead of mathtext.
    """
    exponent = round(_log_b(abs(value), base))
    base_text = "%d" % base if base % 1 == 0.0 else "%s" % base
    sign = "-" if value < 0 else ""
    return f"{sign}{base_text}{str(int(exponent)).translate(_SUPERSCRIPTS)}"


def resolve_ticks(
    tick_spec: TickSpec,
    data_range: tuple[float, float],
    *,
    scale: AxisScale | None = None,
    tick_space: int | None = None,
) -> ResolvedTicks:
    """Resolve a semantic tick spec into deterministic tick values and labels.

    ``auto-log-v1`` ticks need the axis ``scale`` (log) and, when ``target_count`` is
    None, the axis ``tick_space`` (``log_tick_space``); without it the count is 9, as
    for a Matplotlib LogLocator without an axis.
    """
    resolved = _resolve_majors(tick_spec, data_range, scale=scale, tick_space=tick_space)
    fmt = tick_spec.label_format
    if fmt is not None:
        # Ticks slice 3a: the reference labels of automatic linear ticks follow the
        # label format's Matplotlib rule for the range.
        start, end = data_range
        resolved = replace(
            resolved, labels=tuple(fmt.format(v, start, end) for v in resolved.values)
        )
    if tick_spec.minor is None:
        return resolved
    return replace(
        resolved,
        minor_values=resolve_minor_ticks(
            tick_spec.minor, resolved.values, data_range, scale=scale or AxisScale()
        ),
    )


def _resolve_majors(
    tick_spec: TickSpec,
    data_range: tuple[float, float],
    *,
    scale: AxisScale | None,
    tick_space: int | None,
) -> ResolvedTicks:
    start, end = _finite_range(data_range)
    if tick_spec.kind == TickSpecKind.CALENDAR_V1:
        raise ValueError("calendar-v1 requires resolve_calendar_ticks with full resolver input")
    if tick_spec.kind == TickSpecKind.AUTO_LOG_V1:
        if scale is None or scale.kind != AxisScaleKind.LOG:
            raise ValueError("auto-log-v1 ticks require a log axis scale")
        return _resolve_auto_log(tick_spec, start, end, scale.base, tick_space)
    if tick_spec.kind == TickSpecKind.AUTO_SYMLOG_V1:
        if scale is None or scale.kind != AxisScaleKind.SYMLOG:
            raise ValueError("auto-symlog-v1 ticks require a symlog axis scale")
        return _resolve_auto_symlog(start, end, scale)
    if tick_spec.kind == TickSpecKind.NONE:
        return ResolvedTicks(values=(), labels=(), step=None, source=tick_spec.kind)
    if tick_spec.kind == TickSpecKind.EXPLICIT:
        labels = tick_spec.explicit_labels or tuple(
            _format_tick(value, None) for value in tick_spec.explicit_values
        )
        return ResolvedTicks(
            values=tuple(tick_spec.explicit_values),
            labels=tuple(labels),
            step=None,
            source=tick_spec.kind,
        )
    if tick_spec.kind == TickSpecKind.BACKEND_ADAPTED:
        raise ValueError("backend-adapted ticks cannot be resolved by the GSP reference resolver")
    if tick_spec.kind == TickSpecKind.AUTO_MULTIPLE_V1:
        raise ValueError(
            "auto-multiple-v1 ticks are the provider's committed native ticks; the GSP "
            "reference resolver does not resolve them"
        )
    if tick_spec.kind == TickSpecKind.AUTO_MAXN_INTEGER_V1:
        raise ValueError(
            "auto-maxn-integer-v1 ticks are the provider's committed native ticks; the GSP "
            "reference resolver does not resolve them"
        )
    low, high = sorted((start, end))
    return _resolve_auto_linear_nice(low, high, tick_spec.target_count or 7, tick_spec.kind)


def _resolve_auto_linear_nice(
    start: float, end: float, target_count: int, source: TickSpecKind
) -> ResolvedTicks:
    low, high = _expanded_range(start, end)
    step = _nice_step(low, high, target_count)
    first = math.ceil(low / step) * step
    last = math.floor(high / step) * step
    count = max(0, int(round((last - first) / step)) + 1)
    values = tuple(_round_tick(first + index * step, step) for index in range(count))
    labels = tuple(_format_tick(value, step) for value in values)
    return ResolvedTicks(values=values, labels=labels, step=step, source=source)


def _finite_range(data_range: tuple[float, float]) -> tuple[float, float]:
    start, end = data_range
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("tick range values must be finite")
    return float(start), float(end)


def _expanded_range(start: float, end: float) -> tuple[float, float]:
    if start < end:
        return start, end
    if start == 0:
        return -0.5, 0.5
    delta = abs(start) * 0.5
    return start - delta, end + delta


def _nice_step(start: float, end: float, target_count: int) -> float:
    if target_count <= 0:
        raise ValueError("target_count must be positive")
    data_range = abs(end - start)
    if data_range == 0:
        return _fallback_step(start)
    raw_step = data_range / max(1, target_count)
    exponent = math.floor(math.log10(raw_step))
    base = 10**exponent
    fraction = raw_step / base
    for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= nice:
            return float(nice * base)
    return float(10.0 * base)


def _fallback_step(value: float) -> float:
    if value == 0:
        return 1.0
    exponent = math.floor(math.log10(abs(value)))
    return float(10**exponent)


def _round_tick(value: float, step: float) -> float:
    decimals = max(0, -math.floor(math.log10(step))) + 2
    rounded = round(value, decimals)
    return 0.0 if rounded == 0 else rounded


def _last_digit_exponent(value: float, step: float) -> int:
    """Power of ten of the last significant digit of a tick on the step grid.

    For example, 1.25 with step 0.25 gives -2, and 15000 with step 5000 gives 3.
    """
    exponent = math.floor(math.log10(step))
    for candidate in range(exponent, exponent - 16, -1):
        units = step / 10.0**candidate
        if abs(units - round(units)) <= 1e-9 * units:
            exponent = candidate
            break
    digits = round(abs(value) / 10.0**exponent)
    while digits and digits % 10 == 0:
        digits //= 10
        exponent += 1
    return exponent


def _format_tick(value: float, step: float | None) -> str:
    if value == 0:
        return "0"
    if step is None:
        return f"{value:g}"
    magnitude = abs(value)
    order = math.floor(math.log10(magnitude)) if magnitude > 0 else 0
    # A label gains digits only where its value needs them, so distinct ticks never share
    # a label: 0.25 steps print 1.25, not 1.2; 15000 prints 1.5e+04, not 2e+04. Labels
    # that were already exact are unchanged.
    last_digit = _last_digit_exponent(value, step)
    if abs(order) >= 3:
        return f"{value:.{max(0, order - last_digit)}e}"
    decimals = max(0, -math.floor(math.log10(step)), -last_digit)
    return f"{value:.{decimals}f}"


def _log_b(value: float, base: float) -> float:
    # Matplotlib LogLocator._log_b: exact logs for bases 10 and 2.
    if base == 10:
        return math.log10(value)
    if base == 2:
        return math.log2(value)
    return math.log(value) / math.log(base)


def _power(base: float, exponent: int) -> float:
    # Decades just outside the float range overflow to inf (numpy's behaviour); they are
    # outside every finite view and are dropped.
    try:
        return float(base ** float(exponent))
    except OverflowError:
        return math.inf


def _log_ticks_in_range(
    values: Iterable[float], efmin: float, efmax: float, base: float
) -> tuple[float, ...]:
    # Matplotlib draws the ticks whose scaled position is within the view, rtol 1e-10.
    tolerance = 1e-10 * max(efmax - efmin, 1e-300)
    return tuple(
        float(v)
        for v in values
        if 0.0 < v < math.inf and efmin - tolerance <= _log_b(v, base) <= efmax + tolerance
    )


def _resolve_auto_log(
    tick_spec: TickSpec, start: float, end: float, base: float, tick_space: int | None
) -> ResolvedTicks:
    """GSP-SCENE-030: Matplotlib 3.11 ``LogLocator.tick_values`` (non-classic mode).

    Major ticks use ``subs=(1.0,)``; minor ticks use ``subs='auto'``. Version 1 draws no
    minor ticks where Matplotlib switches the minor locator to ``AutoLocator`` (at most
    one major or minor tick in view) and labels no minor tick.
    """
    vmin, vmax = sorted((start, end))
    if vmin <= 0.0:
        raise ValueError("auto-log-v1 ticks require a positive range")
    if tick_spec.target_count is not None:
        n_request = tick_spec.target_count
    elif tick_space is not None:
        low, high = LOG_NUMTICKS_AUTO_RANGE
        n_request = min(max(int(tick_space), low), high)
    else:
        n_request = LOG_NUMTICKS_AUTO_RANGE[1]
    efmin, efmax = _log_b(vmin, base), _log_b(vmax, base)
    emin, emax = math.ceil(efmin), math.floor(efmax)
    n_avail = emax - emin + 1
    stride = n_avail // (n_request + 1) + 1
    nr = math.ceil(n_avail / stride)
    if nr <= n_request:
        n_request = nr
    if n_request == 0:
        decades = [emin - 1, emax + 1]
        stride = decades[1] - decades[0]
    elif n_request == 1:
        mid = round((efmin + efmax) / 2)
        stride = max(mid - (emin - 1), (emax + 1) - mid)
        decades = [mid - stride, mid, mid + stride]
    else:
        stride = (n_avail - 1) // (n_request - 1)
        if stride < n_avail / n_request:
            stride = n_avail // n_request
        olo = max(n_avail - stride * n_request, 0)
        ohi = min(n_avail - stride * (n_request - 1), stride)
        offset = (-emin) % stride
        if not olo <= offset < ohi:
            offset = olo
        decades = list(range(emin + offset - stride, emax + stride + 1, stride))
    values = _log_ticks_in_range([_power(base, d) for d in decades], efmin, efmax, base)
    minor: tuple[float, ...] = ()
    if tick_spec.minor_visible and n_avail < 10 and base >= 3:
        subs = [float(s) for s in range(2, math.ceil(base))]
        if stride == 1 or n_avail <= 1:
            candidates = [s * _power(base, d) for d in range(emin - 1, emax + 1) for s in subs]
            minor = _log_ticks_in_range(candidates, efmin, efmax, base)
            if len(decades) - 2 + len(minor) <= 1:
                minor = ()  # Matplotlib switches to AutoLocator minors here.
    labels = tuple(log_tick_label(v, base) for v in values)
    return ResolvedTicks(
        values=values, labels=labels, step=None, source=tick_spec.kind, minor_values=minor
    )


# GSP-SCENE-034: Matplotlib 3.11 SymmetricalLogLocator's default numticks.
SYMLOG_NUMTICKS = 15


def symlog_tick_values(
    vmin: float, vmax: float, scale: AxisScale, subs: tuple[float, ...] = (1.0,)
) -> tuple[float, ...]:
    """Matplotlib 3.11 ``SymmetricalLogLocator.tick_values`` (numticks 15), unfiltered."""
    linthresh, base = scale.linthresh, scale.base
    if vmax < vmin:
        vmin, vmax = vmax, vmin
    if -linthresh <= vmin < vmax <= linthresh:
        return tuple(float(v) for v in sorted({vmin, 0.0, vmax}))
    has_a = vmin < -linthresh
    has_c = vmax > linthresh
    has_b = (has_a and vmax > -linthresh) or (has_c and vmin < linthresh)

    def log_range(lo: float, hi: float) -> tuple[float, float]:
        return (
            float(np.floor(np.log(lo) / np.log(base))),
            float(np.ceil(np.log(hi) / np.log(base))),
        )

    a_lo, a_hi = 0.0, 0.0
    if has_a:
        a_lo, a_hi = log_range(abs(min(-linthresh, vmax)), abs(vmin) + 1)
    c_lo, c_hi = 0.0, 0.0
    if has_c:
        c_lo, c_hi = log_range(max(linthresh, vmin), vmax + 1)
    total = (a_hi - a_lo) + (c_hi - c_lo) + (1 if has_b else 0)
    stride = max(total // (SYMLOG_NUMTICKS - 1), 1)
    decades: list[float] = []
    if has_a:
        decades.extend(-1 * (base ** (np.arange(a_lo, a_hi, stride)[::-1])))
    if has_b:
        decades.append(0.0)
    if has_c:
        decades.extend(base ** (np.arange(c_lo, c_hi, stride)))
    if len(subs) > 1 or subs[0] != 1.0:
        locs: list[float] = []
        for decade in decades:
            if decade == 0:
                locs.append(decade)
            else:
                locs.extend(float(sub) * decade for sub in subs)
        return tuple(float(v) for v in locs)
    return tuple(float(v) for v in decades)


def symlog_tick_label(value: float, base: float = 10.0) -> str:
    """Matplotlib's LogFormatterSciNotation symlog major label, in Unicode.

    ``0``, decades ``10²``/``-10²`` (``log_tick_label``) and, for the non-decade
    endpoints of a linear-only view, ``1.5×10⁰``.
    """
    if value == 0.0:
        return "0"
    fx = math.log(abs(value)) / math.log(base)
    if math.isclose(fx, round(fx)):
        return log_tick_label(value, base)
    exponent = math.floor(fx)
    coeff: float = base ** (fx - exponent)
    if math.isclose(coeff, round(coeff)):
        coeff = round(coeff)
    base_text = "%d" % base if base % 1 == 0.0 else "%s" % base
    sign = "-" if value < 0 else ""
    return f"{sign}{coeff:g}\u00d7{base_text}{str(exponent).translate(_SUPERSCRIPTS)}"


def _in_view(
    values: Sequence[float] | np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    start: float,
    end: float,
    scale: AxisScale,
) -> tuple[float, ...]:
    """Values whose scaled position is inside the view, rtol 1e-10 (Matplotlib draw)."""
    if not len(values):
        return ()
    lo, hi = sorted(float(v) for v in scale.forward(np.array([start, end], dtype=float)))
    tolerance = 1e-10 * max(hi - lo, 1e-300)
    scaled = scale.forward(np.asarray(values, dtype=float))
    return tuple(
        float(v)
        for v, sv in zip(values, scaled)
        if math.isfinite(float(sv)) and lo - tolerance <= float(sv) <= hi + tolerance
    )


def _resolve_auto_symlog(start: float, end: float, scale: AxisScale) -> ResolvedTicks:
    """GSP-SCENE-034: Matplotlib 3.11 symlog majors drawn in the view, with labels."""
    vmin, vmax = sorted((start, end))
    values = _in_view(symlog_tick_values(vmin, vmax, scale), vmin, vmax, scale)
    labels = tuple(symlog_tick_label(v, scale.base) for v in values)
    return ResolvedTicks(
        values=values, labels=labels, step=None, source=TickSpecKind.AUTO_SYMLOG_V1
    )


def auto_minor_divisions(major_step: float, divisions: int | None) -> int:
    """AutoMinorLocator's division count; None is ``n='auto'``."""
    if divisions is not None:
        return divisions
    mantissa = 10 ** (np.log10(major_step) % 1)
    return 5 if np.isclose(mantissa, [1, 2.5, 5, 10]).any() else 4


def resolve_minor_ticks(
    minor: MinorTickSpec,
    majors: tuple[float, ...],
    data_range: tuple[float, float],
    *,
    scale: AxisScale | None = None,
) -> tuple[float, ...]:
    """GSP-SCENE-034 minor ticks drawn in the view, as Matplotlib 3.11 draws them.

    ``majors`` are the axis's major tick locations (an explicit list as given). Minor
    ticks within 1e-5 of the scaled view span of a major are removed
    (``Axis.get_minorticklocs``); the rest are kept when inside the view.
    """
    scale = scale or AxisScale()
    start, end = _finite_range(data_range)
    vmin, vmax = sorted((start, end))
    if minor.kind is MinorTickKind.EXPLICIT:
        locs: tuple[float, ...] = minor.values
    elif minor.kind is MinorTickKind.AUTO_SYMLOG_V1:
        if scale.kind is not AxisScaleKind.SYMLOG:
            raise ValueError("auto-symlog-v1 minor ticks require a symlog axis scale")
        locs = symlog_tick_values(vmin, vmax, scale, minor.subs)
    else:
        if scale.kind is not AxisScaleKind.LINEAR:
            raise ValueError("auto-linear-v1 minor ticks require a linear axis scale")
        unique = np.unique(np.asarray(majors, dtype=float))
        if len(unique) < 2:
            return ()
        step = float(unique[1] - unique[0])
        minor_step = step / auto_minor_divisions(step, minor.divisions)
        t0 = float(unique[0])
        tmin = round((vmin - t0) / minor_step)
        tmax = round((vmax - t0) / minor_step) + 1
        locs = tuple(float(v) for v in np.arange(tmin, tmax) * minor_step + t0)
    if not locs:
        return ()
    minor_scaled = scale.forward(np.asarray(locs, dtype=float))
    if majors:
        lo, hi = sorted(float(v) for v in scale.forward(np.array([vmin, vmax], dtype=float)))
        major_scaled = scale.forward(np.asarray(majors, dtype=float))
        mask = np.isclose(
            minor_scaled[:, None], major_scaled[None, :], atol=(hi - lo) * 1e-5, rtol=0
        ).any(axis=1)
        locs = tuple(v for v, hidden in zip(locs, mask) if not hidden)
    return _in_view(locs, vmin, vmax, scale)


def multiple_tick_values(base: float, offset: float, vmin: float, vmax: float) -> tuple[float, ...]:
    """Matplotlib 3.11 ``MultipleLocator(base, offset).tick_values(vmin, vmax)`` (ticks 3a).

    ``_Edge_integer(base, 0).ge`` with its 1e-10 closeness tolerance, then
    ``vmin - step + arange(n + 3) * step + offset`` in numpy's evaluation order.
    """
    if vmax < vmin:
        vmin, vmax = vmax, vmin
    step = float(base)
    vmin -= offset
    vmax -= offset
    d, m = divmod(vmin, step)
    if not abs(m / step - 0) < 1e-10:
        d += 1
    vmin = d * step
    n = (vmax - vmin + 0.001 * step) // step
    count = int(n) + 3
    return tuple(((vmin - step) + float(i) * step) + offset for i in range(count))


def drawn_in_view(values: tuple[float, ...], vmin: float, vmax: float) -> tuple[float, ...]:
    """The values Matplotlib draws in a linear view (``_interval_contains_close``)."""
    lo, hi = sorted((vmin, vmax))
    rtol = (hi - lo) * 1e-10
    return tuple(v for v in values if lo - rtol <= v <= hi + rtol)
