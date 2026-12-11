"""Deterministic reference tick resolution for semantic axis guides."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .guides import AxisDimension, TickSpec, TickSpecKind
from .scales import AxisScale, AxisScaleKind


@dataclass(frozen=True, slots=True)
class ResolvedTicks:
    """Resolved tick values and labels for one axis guide."""

    values: tuple[float, ...]
    labels: tuple[str, ...]
    step: float | None
    source: TickSpecKind
    # GSP-SCENE-030: unlabelled minor tick positions inside the range.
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
    start, end = _finite_range(data_range)
    if tick_spec.kind == TickSpecKind.AUTO_LOG_V1:
        if scale is None or scale.kind != AxisScaleKind.LOG:
            raise ValueError("auto-log-v1 ticks require a log axis scale")
        return _resolve_auto_log(tick_spec, start, end, scale.base, tick_space)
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


def _format_tick(value: float, step: float | None) -> str:
    if value == 0:
        return "0"
    if step is None:
        return f"{value:g}"
    magnitude = abs(value)
    order = math.floor(math.log10(magnitude)) if magnitude > 0 else 0
    if abs(order) >= 3:
        return f"{value:.0e}"
    decimals = max(0, -math.floor(math.log10(step)))
    return f"{value:.{decimals}f}"


def _log_b(value, base: float):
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
        return base ** float(exponent)
    except OverflowError:
        return math.inf


def _log_ticks_in_range(values, efmin: float, efmax: float, base: float) -> tuple[float, ...]:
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
