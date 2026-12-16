"""Semantic guide protocol models for axes and panel text."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

from .axis_converters import AxisConverter
from .calendar import CalendarTickSpecV1
from .dashes import StrokeDash, validate_optional_stroke_dash
from .ids import validate_id
from .text_markup import TextMarkup, markup_field


GUIDE_LABEL_POSITION_CAPABILITY = "guide.label_position.v1"


class GuideLabelPosition(str, Enum):
    """Physical position along a 2D axis or colorbar, independent of scale direction."""

    START = "start"
    CENTER = "center"
    END = "end"


class AxisDimension(str, Enum):
    """Supported 2D axis dimensions."""

    X = "x"
    Y = "y"


class AxisSide(str, Enum):
    """2D axis sides: X guides take the bottom or top, Y guides the left or right.

    ``TOP`` and ``RIGHT`` are ARCH-AXES-2 sides (GSP-SCENE-053, ``guide.axis.sides.v1``).
    """

    BOTTOM = "bottom"
    LEFT = "left"
    TOP = "top"
    RIGHT = "right"


class TickSpecKind(str, Enum):
    """Tick authority for an axis guide."""

    CALENDAR_V1 = "calendar-v1"
    NONE = "none"
    EXPLICIT = "explicit"
    AUTO_LINEAR_NICE_V0 = "auto-linear-nice-v0"
    # GSP-SCENE-030: automatic decade ticks on a log axis (Matplotlib 3.11 LogLocator).
    AUTO_LOG_V1 = "auto-log-v1"
    # GSP-SCENE-034: automatic ticks on a symlog axis (Matplotlib 3.11
    # SymmetricalLogLocator with LogFormatterSciNotation labels).
    AUTO_SYMLOG_V1 = "auto-symlog-v1"
    # Matrix guides (DESIGN-r2): Matplotlib MaxNLocator(nbins=9, steps=[1, 2, 5, 10],
    # integer=True) with plain ScalarFormatter labels, on a linear primary axis.
    # Parameter-free; a provider without the private capability
    # ticks.auto-maxn-integer-v1 refuses it, and a view outside its domain draws no
    # major ticks (publication fails closed).
    AUTO_MAXN_INTEGER_V1 = "auto-maxn-integer-v1"
    # Ticks slice 3a: Matplotlib MultipleLocator(base, offset) majors, optionally with
    # MultipleLocator(minor_base) minors, labelled by a TickLabelFormat. Carries the
    # producer's drawn reading as a witness; private capability ticks.auto-multiple-v1.
    AUTO_MULTIPLE_V1 = "auto-multiple-v1"
    BACKEND_ADAPTED = "backend-adapted"


class MinorTickKind(str, Enum):
    """GSP-SCENE-034: how an axis guide places its unlabelled minor ticks."""

    # Matplotlib 3.11 AutoMinorLocator(n): the major step divided into n parts.
    AUTO_LINEAR_V1 = "auto-linear-v1"
    # Matplotlib 3.11 SymmetricalLogLocator(subs): subs times each major decade.
    AUTO_SYMLOG_V1 = "auto-symlog-v1"
    # Matplotlib FixedLocator: static DATA positions.
    EXPLICIT = "explicit"


# Matrix guides: the native committed-tick state holds at most this many ticks and
# label bytes (DVZ_AXIS_MAX_MAJOR_STATE, DVZ_AXIS_MAJOR_LABEL_SIZE incl. NUL).
MAX_MAXN_TICKS = 32
MAXN_LABEL_BYTES = 32

# Ticks slice 3a: label format limits (native DVZ_AXIS_TickPolicy label fields).
MAX_LABEL_DECIMALS = 15
MAX_LABEL_SYMBOL_BYTES = 7
MAX_MULTIPLE_MINOR_TICKS = 128


class TickLabelFormatKind(str, Enum):
    """Ticks slice 3a: bounded major tick label formats."""

    # Python format(x, ".Nf"), Matplotlib StrMethodFormatter("{x:.Nf}").
    FIXED_V1 = "fixed-v1"
    # Matplotlib PercentFormatter(xmax, decimals, symbol).
    PERCENT_V1 = "percent-v1"


@dataclass(frozen=True, slots=True)
class TickLabelFormat:
    """Ticks slice 3a: a major tick label format and its reference rule.

    ``fixed-v1`` takes 0..15 ``decimals``. ``percent-v1`` takes ``xmax`` (finite,
    nonzero), ``decimals`` (None for Matplotlib's automatic rule) and ``symbol``.
    ``ascii_minus`` keeps '-' (Matplotlib ``axes.unicode_minus`` False); otherwise every
    '-' of the label becomes U+2212, as ``Formatter.fix_minus`` does.
    """

    kind: TickLabelFormatKind
    decimals: int | None = 0
    xmax: float | None = None
    symbol: str = ""
    ascii_minus: bool = False

    @classmethod
    def fixed(cls, decimals: int, *, ascii_minus: bool = False) -> TickLabelFormat:
        return cls(TickLabelFormatKind.FIXED_V1, decimals=decimals, ascii_minus=ascii_minus)

    @classmethod
    def percent(
        cls,
        xmax: float,
        decimals: int | None = None,
        symbol: str = "%",
        *,
        ascii_minus: bool = False,
    ) -> TickLabelFormat:
        return cls(
            TickLabelFormatKind.PERCENT_V1,
            decimals=decimals,
            xmax=xmax,
            symbol=symbol,
            ascii_minus=ascii_minus,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TickLabelFormatKind):
            try:
                object.__setattr__(self, "kind", TickLabelFormatKind(self.kind))
            except ValueError as exc:
                raise ValueError(f"TickLabelFormat kind {self.kind!r} is unknown") from exc
        if not isinstance(self.ascii_minus, bool):
            raise TypeError("TickLabelFormat ascii_minus must be a bool")
        decimals = self.decimals
        if decimals is not None and (
            isinstance(decimals, bool)
            or not isinstance(decimals, int)
            or not 0 <= decimals <= MAX_LABEL_DECIMALS
        ):
            raise ValueError(f"TickLabelFormat decimals must be None or 0..{MAX_LABEL_DECIMALS}")
        if type(self.symbol) is not str:
            raise TypeError("TickLabelFormat symbol must be a string")
        if self.kind is TickLabelFormatKind.FIXED_V1:
            if decimals is None or self.xmax is not None or self.symbol:
                raise ValueError("fixed-v1 TickLabelFormat takes decimals only")
            return
        xmax = self.xmax
        if isinstance(xmax, bool) or not isinstance(xmax, (int, float)):
            raise TypeError("percent-v1 TickLabelFormat xmax must be a real number")
        if not math.isfinite(xmax) or xmax == 0:
            raise ValueError("percent-v1 TickLabelFormat xmax must be finite and nonzero")
        object.__setattr__(self, "xmax", float(xmax))
        if "\0" in self.symbol or len(self.symbol.encode("utf-8")) > MAX_LABEL_SYMBOL_BYTES:
            raise ValueError(
                f"percent-v1 TickLabelFormat symbol must be at most {MAX_LABEL_SYMBOL_BYTES} "
                "UTF-8 bytes without NUL"
            )

    def resolved_decimals(self, vmin: float, vmax: float) -> int:
        """Decimal places for a view (Matplotlib 3.11 PercentFormatter.format_pct)."""
        if self.decimals is not None:
            return self.decimals
        assert self.xmax is not None
        scaled_range = 100.0 * (abs(vmax - vmin) / self.xmax)
        if scaled_range <= 0:
            return 0
        decimals = math.ceil(2.0 - math.log10(2.0 * scaled_range))
        return min(5, max(0, decimals))

    def format(self, x: float, vmin: float, vmax: float) -> str:
        """The label Matplotlib's formatter gives ``x`` in the view [vmin, vmax]."""
        if self.kind is TickLabelFormatKind.FIXED_V1:
            text = format(float(x), f".{self.decimals}f")
        else:
            assert self.xmax is not None
            value = 100.0 * (float(x) / self.xmax)
            text = f"{value:0.{self.resolved_decimals(vmin, vmax)}f}" + self.symbol
        return text if self.ascii_minus else text.replace("-", "\N{MINUS SIGN}")


# GSP-SCENE-034 limits: at most this many explicit minor values and symlog subs.
MAX_EXPLICIT_MINOR_TICKS = 128
MAX_MINOR_TICK_SUBS = 16
MAX_MINOR_TICK_DIVISIONS = 100


@dataclass(frozen=True, slots=True)
class MinorTickSpec:
    """GSP-SCENE-034 minor ticks of an axis guide (unlabelled).

    ``auto-linear-v1`` divides the major step into ``divisions`` parts (None is
    Matplotlib's ``n='auto'``: 5 when the step mantissa is 1, 2.5, 5 or 10, else 4);
    ``auto-symlog-v1`` places ``subs`` times each decade of an ``auto-symlog-v1`` axis;
    ``explicit`` lists static DATA positions.
    """

    kind: MinorTickKind
    divisions: int | None = None
    subs: tuple[float, ...] = ()
    values: tuple[float, ...] = ()

    @classmethod
    def auto_linear(cls, divisions: int | None = None) -> MinorTickSpec:
        return cls(MinorTickKind.AUTO_LINEAR_V1, divisions=divisions)

    @classmethod
    def auto_symlog(cls, subs: tuple[float, ...]) -> MinorTickSpec:
        return cls(MinorTickKind.AUTO_SYMLOG_V1, subs=tuple(subs))

    @classmethod
    def explicit(cls, values: tuple[float, ...]) -> MinorTickSpec:
        return cls(MinorTickKind.EXPLICIT, values=tuple(values))

    def __post_init__(self) -> None:
        if not isinstance(self.kind, MinorTickKind):
            try:
                object.__setattr__(self, "kind", MinorTickKind(self.kind))
            except ValueError as exc:
                raise ValueError(f"MinorTickSpec kind {self.kind!r} is unknown") from exc
        for name in ("subs", "values"):
            values = tuple(getattr(self, name))
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
                raise TypeError(f"MinorTickSpec {name} must be real numbers")
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"MinorTickSpec {name} must be finite")
            object.__setattr__(self, name, tuple(float(v) for v in values))
        divisions = self.divisions
        if divisions is not None and (
            isinstance(divisions, bool)
            or not isinstance(divisions, int)
            or not 1 <= divisions <= MAX_MINOR_TICK_DIVISIONS
        ):
            raise ValueError(
                f"MinorTickSpec divisions must be None or 1..{MAX_MINOR_TICK_DIVISIONS}"
            )
        kind = self.kind
        if divisions is not None and kind is not MinorTickKind.AUTO_LINEAR_V1:
            raise ValueError("MinorTickSpec divisions apply to auto-linear-v1 only")
        if self.subs and kind is not MinorTickKind.AUTO_SYMLOG_V1:
            raise ValueError("MinorTickSpec subs apply to auto-symlog-v1 only")
        if self.values and kind is not MinorTickKind.EXPLICIT:
            raise ValueError("MinorTickSpec values apply to explicit minor ticks only")
        if kind is MinorTickKind.AUTO_SYMLOG_V1:
            if not 1 <= len(self.subs) <= MAX_MINOR_TICK_SUBS:
                raise ValueError(f"auto-symlog-v1 minor ticks need 1..{MAX_MINOR_TICK_SUBS} subs")
            if any(v <= 0.0 for v in self.subs):
                raise ValueError("auto-symlog-v1 minor tick subs must be positive")
            if self.subs == (1.0,):
                # Matplotlib's default subs=[1] coincide with the majors: no minor ticks.
                raise ValueError("auto-symlog-v1 minor ticks with subs (1,) place no minor tick")
        if kind is MinorTickKind.EXPLICIT and not 1 <= len(self.values) <= MAX_EXPLICIT_MINOR_TICKS:
            raise ValueError(f"explicit minor ticks need 1..{MAX_EXPLICIT_MINOR_TICKS} values")


class TitleAlignment(str, Enum):
    """Horizontal alignment of a panel title over the plot rectangle (GSP-SCENE-022)."""

    CENTER = "center"
    LEFT = "left"
    RIGHT = "right"


class GuideQueryPolicy(str, Enum):
    """Whether guide contributions participate in guide-scoped queries."""

    NON_QUERYABLE = "non-queryable"
    QUERYABLE = "queryable"


class PanelTextRole(str, Enum):
    """Panel-level text guide roles."""

    TITLE = "title"
    SUBTITLE = "subtitle"


class TickDirection(str, Enum):
    """GSP-SCENE-032: which side of the axis line tick marks extend to."""

    OUT = "out"
    IN = "in"
    INOUT = "inout"


AXIS_GUIDE_STYLE_COLOR_FIELDS = (
    "tick_rgba",
    "minor_tick_rgba",
    "grid_rgba",
    "spine_rgba",
    "tick_label_rgba",
    "axis_label_rgba",
    "minor_grid_rgba",
)


@dataclass(frozen=True, slots=True)
class AxisGuideStyle:
    """Logical-pixel style hints for axis guides."""

    axis_label_font_size_px: float | None = None
    tick_label_font_size_px: float | None = None
    tick_length_px: float | None = None
    tick_width_px: float | None = None
    tick_label_padding_px: float | None = None
    axis_label_padding_px: float | None = None
    grid_width_px: float | None = None
    guide_margin_px: float | None = None
    # GSP-SCENE-028: GSP-VIS-022 dash patterns for grid lines, the axis line (spine)
    # and tick marks; None keeps them solid.
    grid_dash: StrokeDash | None = None
    spine_dash: StrokeDash | None = None
    tick_dash: StrokeDash | None = None
    # GSP-SCENE-032: tick marks extend outside the plot (Matplotlib's default), inside
    # it, or across the axis line; major and minor ticks alike.
    tick_direction: TickDirection = TickDirection.OUT
    # GSP-SCENE-035: minor tick mark sizes, and major/minor tick mark colours (straight
    # RGBA in [0, 1]); None keeps the backend theme.
    minor_tick_length_px: float | None = None
    minor_tick_width_px: float | None = None
    tick_rgba: tuple[float, float, float, float] | None = None
    minor_tick_rgba: tuple[float, float, float, float] | None = None
    # GSP-SCENE-035: grid line and axis line (spine) colours and the spine width.
    grid_rgba: tuple[float, float, float, float] | None = None
    spine_rgba: tuple[float, float, float, float] | None = None
    spine_width_px: float | None = None
    # GSP-SCENE-036: tick label and axis label text colours, and the minor grid style
    # (drawn only when AxisGuide.minor_grid_visible); None keeps the backend theme.
    tick_label_rgba: tuple[float, float, float, float] | None = None
    axis_label_rgba: tuple[float, float, float, float] | None = None
    minor_grid_rgba: tuple[float, float, float, float] | None = None
    minor_grid_width_px: float | None = None
    minor_grid_dash: StrokeDash | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tick_direction, TickDirection):
            raise TypeError("AxisGuideStyle tick_direction must be a TickDirection")
        for name in AXIS_GUIDE_STYLE_COLOR_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            value = tuple(value)
            if len(value) != 4 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
            ):
                raise TypeError(f"AxisGuideStyle {name} must be four real numbers")
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in value):
                raise ValueError(f"AxisGuideStyle {name} values must be in [0, 1]")
            object.__setattr__(self, name, tuple(float(v) for v in value))
        for name in ("grid_dash", "spine_dash", "tick_dash", "minor_grid_dash"):
            validate_optional_stroke_dash(f"AxisGuideStyle {name}", getattr(self, name))
        for field_name in (
            "axis_label_font_size_px",
            "tick_label_font_size_px",
            "tick_length_px",
            "tick_width_px",
            "tick_label_padding_px",
            "axis_label_padding_px",
            "grid_width_px",
            "guide_margin_px",
            "minor_tick_length_px",
            "minor_tick_width_px",
            "spine_width_px",
            "minor_grid_width_px",
        ):
            _validate_optional_nonnegative(field_name, getattr(self, field_name))


@dataclass(frozen=True, slots=True)
class PanelTextGuideStyle:
    """Logical-pixel style hints for panel text guides."""

    title_font_size_px: float | None = None
    guide_margin_px: float | None = None
    # GSP-SCENE-036: straight RGBA title text colour; None keeps the backend theme.
    title_rgba: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        _validate_optional_nonnegative("title_font_size_px", self.title_font_size_px)
        _validate_optional_nonnegative("guide_margin_px", self.guide_margin_px)
        if self.title_rgba is not None:
            color = tuple(self.title_rgba)
            if len(color) != 4 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in color
            ):
                raise TypeError("PanelTextGuideStyle title_rgba must be four real numbers")
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in color):
                raise ValueError("PanelTextGuideStyle title_rgba components must be in [0, 1]")
            object.__setattr__(self, "title_rgba", tuple(float(v) for v in color))


@dataclass(frozen=True, slots=True)
class TickSpec:
    """Semantic tick specification for an axis guide.

    For ``auto-log-v1`` (GSP-SCENE-030), ``target_count`` is Matplotlib's ``numticks``:
    None requests the automatic count from the axis length, an integer fixes it.
    ``minor_visible`` draws the kind's unlabelled minor ticks; only ``auto-log-v1``
    defines them. Other kinds take GSP-SCENE-034 ``minor`` ticks: ``auto-linear-v1``
    with automatic linear or explicit majors, ``auto-symlog-v1`` with ``auto-symlog-v1``
    majors, ``explicit`` with any kind that has majors. For ``auto-symlog-v1`` majors,
    ``target_count`` is None (Matplotlib's ``numticks=15``).
    """

    kind: TickSpecKind = TickSpecKind.AUTO_LINEAR_NICE_V0
    explicit_values: tuple[float, ...] = ()
    explicit_labels: tuple[str, ...] | None = None
    target_count: int | None = 7
    minor_visible: bool = False
    minor: MinorTickSpec | None = None
    calendar: CalendarTickSpecV1 | None = None
    # auto-maxn-integer-v1 only: the producer's own reading of the source view (values
    # and label text), a verification witness, never a generation parameter. A provider
    # compares its committed native ticks with it, byte for byte, before every readback.
    source_values: tuple[float, ...] = ()
    source_labels: tuple[str, ...] = ()
    # Ticks slice 3a: label format of auto-multiple-v1 (required) or automatic linear
    # (auto-linear-nice-v0) majors; MultipleLocator parameters of auto-multiple-v1; and
    # the drawn minors witness when ``multiple_minor_base`` is set.
    label_format: TickLabelFormat | None = None
    multiple_base: float | None = None
    multiple_offset: float = 0.0
    multiple_minor_base: float | None = None
    source_minor_values: tuple[float, ...] = ()

    @classmethod
    def auto_multiple(
        cls,
        base: float,
        offset: float,
        label_format: TickLabelFormat,
        source_values: tuple[float, ...],
        source_labels: tuple[str, ...],
        *,
        minor_base: float | None = None,
        source_minor_values: tuple[float, ...] = (),
    ) -> TickSpec:
        """Ticks slice 3a: MultipleLocator majors (and minors) with a label format."""
        return cls(
            kind=TickSpecKind.AUTO_MULTIPLE_V1,
            target_count=None,
            source_values=tuple(source_values),
            source_labels=tuple(source_labels),
            label_format=label_format,
            multiple_base=base,
            multiple_offset=offset,
            multiple_minor_base=minor_base,
            source_minor_values=tuple(source_minor_values),
        )

    @classmethod
    def calendar_spec(cls, descriptor: CalendarTickSpecV1) -> TickSpec:
        """Detached, regenerable UTC calendar authority."""
        return cls(kind=TickSpecKind.CALENDAR_V1, target_count=None, calendar=descriptor)

    @classmethod
    def auto_symlog(cls, *, minor: MinorTickSpec | None = None) -> TickSpec:
        """GSP-SCENE-034 automatic symlog ticks (Matplotlib's SymmetricalLogLocator)."""
        return cls(kind=TickSpecKind.AUTO_SYMLOG_V1, target_count=None, minor=minor)

    @classmethod
    def auto_maxn_integer(
        cls, source_values: tuple[float, ...], source_labels: tuple[str, ...]
    ) -> TickSpec:
        """Matrix-guide integer ticks (Matplotlib's matshow/spy MaxNLocator)."""
        return cls(
            kind=TickSpecKind.AUTO_MAXN_INTEGER_V1,
            target_count=None,
            source_values=tuple(source_values),
            source_labels=tuple(source_labels),
        )

    @classmethod
    def auto_log(cls, *, numticks: int | None = None, minor_visible: bool = True) -> TickSpec:
        """GSP-SCENE-030 automatic log ticks; Matplotlib's defaults unless overridden."""
        return cls(
            kind=TickSpecKind.AUTO_LOG_V1, target_count=numticks, minor_visible=minor_visible
        )

    def _check_multiple(self) -> None:
        """Ticks slice 3a fields: label format, MultipleLocator parameters, witnesses."""
        fmt = self.label_format
        if fmt is not None and not isinstance(fmt, TickLabelFormat):
            raise TypeError("TickSpec label_format must be a TickLabelFormat")
        minors = tuple(self.source_minor_values)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in minors):
            raise TypeError("TickSpec source_minor_values must be real numbers")
        if not all(math.isfinite(v) for v in minors):
            raise ValueError("TickSpec source_minor_values must be finite")
        object.__setattr__(self, "source_minor_values", tuple(float(v) for v in minors))
        for name in ("multiple_base", "multiple_minor_base"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"TickSpec {name} must be a real number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"TickSpec {name} must be finite and positive")
            object.__setattr__(self, name, float(value))
        offset = self.multiple_offset
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            raise TypeError("TickSpec multiple_offset must be a real number")
        if not math.isfinite(offset):
            raise ValueError("TickSpec multiple_offset must be finite")
        object.__setattr__(self, "multiple_offset", float(offset))
        if self.kind == TickSpecKind.AUTO_MULTIPLE_V1:
            values, labels = self.source_values, self.source_labels
            if fmt is None or self.multiple_base is None:
                raise ValueError("auto-multiple-v1 TickSpec needs a base and a label format")
            if not 1 <= len(values) <= MAX_MAXN_TICKS or len(labels) != len(values):
                raise ValueError(
                    f"auto-multiple-v1 TickSpec needs 1..{MAX_MAXN_TICKS} drawn source values "
                    "with one label each"
                )
            if list(values) != sorted(set(values)):
                raise ValueError("auto-multiple-v1 source_values must strictly increase")
            if any(len(label.encode("utf-8")) >= MAXN_LABEL_BYTES for label in labels):
                raise ValueError(
                    f"auto-multiple-v1 labels must be shorter than {MAXN_LABEL_BYTES} bytes"
                )
            if self.multiple_minor_base is None and self.source_minor_values:
                raise ValueError("auto-multiple-v1 source_minor_values need multiple_minor_base")
            if len(self.source_minor_values) > MAX_MULTIPLE_MINOR_TICKS or list(
                self.source_minor_values
            ) != sorted(set(self.source_minor_values)):
                raise ValueError(
                    f"auto-multiple-v1 source_minor_values must strictly increase, at most "
                    f"{MAX_MULTIPLE_MINOR_TICKS}"
                )
            if (
                self.explicit_values
                or self.explicit_labels is not None
                or self.target_count is not None
                or self.minor is not None
                or self.minor_visible
            ):
                raise ValueError(
                    "auto-multiple-v1 TickSpec takes no explicit values or labels, target_count "
                    "None and no other minor ticks"
                )
            return
        if (
            self.multiple_base is not None
            or self.multiple_minor_base is not None
            or self.multiple_offset != 0.0
            or self.source_minor_values
        ):
            raise ValueError("multiple_* fields and source_minor_values need auto-multiple-v1")
        if fmt is not None and (
            self.kind != TickSpecKind.AUTO_LINEAR_NICE_V0
            or self.minor is not None
            or self.minor_visible
        ):
            raise ValueError(
                "TickSpec label_format applies to auto-multiple-v1 or to automatic linear "
                "ticks without minor ticks"
            )

    def __post_init__(self) -> None:
        if type(self.kind) is str and self.kind == TickSpecKind.CALENDAR_V1.value:
            object.__setattr__(self, "kind", TickSpecKind.CALENDAR_V1)
        if self.kind == TickSpecKind.CALENDAR_V1:
            if type(self.calendar) is not CalendarTickSpecV1:
                raise TypeError("calendar-v1 ticks require CalendarTickSpecV1")
            if (
                self.explicit_values
                or self.explicit_labels is not None
                or self.target_count is not None
                or self.minor is not None
                or self.minor_visible
            ):
                raise ValueError(
                    "calendar-v1 takes only calendar authority, no explicit or minor ticks"
                )
        elif self.calendar is not None:
            raise ValueError("calendar authority requires calendar-v1 tick kind")
        if not isinstance(self.minor_visible, bool):
            raise TypeError("TickSpec minor_visible must be a bool")
        if self.minor_visible and self.kind != TickSpecKind.AUTO_LOG_V1:
            raise ValueError("minor_visible is defined for auto-log-v1 ticks only")
        if self.minor is not None:
            if not isinstance(self.minor, MinorTickSpec):
                raise TypeError("TickSpec minor must be a MinorTickSpec")
            allowed = {
                MinorTickKind.AUTO_LINEAR_V1: (
                    TickSpecKind.AUTO_LINEAR_NICE_V0,
                    TickSpecKind.EXPLICIT,
                ),
                MinorTickKind.AUTO_SYMLOG_V1: (TickSpecKind.AUTO_SYMLOG_V1,),
                MinorTickKind.EXPLICIT: (
                    TickSpecKind.AUTO_LINEAR_NICE_V0,
                    TickSpecKind.EXPLICIT,
                    TickSpecKind.AUTO_LOG_V1,
                    TickSpecKind.AUTO_SYMLOG_V1,
                ),
            }[self.minor.kind]
            if self.kind not in allowed:
                raise ValueError(
                    f"{self.minor.kind.value} minor ticks are not defined for "
                    f"{self.kind.value} major ticks"
                )
            if self.minor_visible:
                raise ValueError("TickSpec takes minor_visible or minor, not both")
        if self.kind in (TickSpecKind.AUTO_LOG_V1, TickSpecKind.AUTO_SYMLOG_V1) and (
            self.explicit_values
        ):
            raise ValueError(f"{self.kind.value} TickSpec takes no explicit values")
        if self.kind == TickSpecKind.AUTO_SYMLOG_V1 and self.target_count is not None:
            raise ValueError("auto-symlog-v1 TickSpec target_count must be None (numticks 15)")
        values = tuple(self.source_values)
        labels = tuple(self.source_labels)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise TypeError("TickSpec source_values must be real numbers")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("TickSpec source_values must be finite")
        if any(type(label) is not str for label in labels):
            raise TypeError("TickSpec source_labels must be strings")
        object.__setattr__(self, "source_values", tuple(float(v) for v in values))
        object.__setattr__(self, "source_labels", labels)
        self._check_multiple()
        if self.kind == TickSpecKind.AUTO_MULTIPLE_V1:
            pass
        elif self.kind == TickSpecKind.AUTO_MAXN_INTEGER_V1:
            if not 1 <= len(values) <= MAX_MAXN_TICKS or len(labels) != len(values):
                raise ValueError(
                    f"auto-maxn-integer-v1 TickSpec needs 1..{MAX_MAXN_TICKS} source values "
                    "with one label each"
                )
            if list(self.source_values) != sorted(set(self.source_values)):
                raise ValueError("auto-maxn-integer-v1 source_values must strictly increase")
            if any(len(label.encode("utf-8")) >= MAXN_LABEL_BYTES for label in labels):
                raise ValueError(
                    f"auto-maxn-integer-v1 labels must be shorter than {MAXN_LABEL_BYTES} bytes"
                )
        elif values or labels:
            raise ValueError("source_values and source_labels apply to auto-maxn-integer-v1 only")
        if self.kind == TickSpecKind.AUTO_MAXN_INTEGER_V1 and (
            self.explicit_values
            or self.explicit_labels is not None
            or self.target_count is not None
            or self.minor is not None
            or self.minor_visible
        ):
            raise ValueError(
                "auto-maxn-integer-v1 TickSpec is parameter-free: no explicit values or "
                "labels, target_count None and no minor ticks"
            )
        if self.kind == TickSpecKind.EXPLICIT:
            if not self.explicit_values:
                raise ValueError("explicit TickSpec requires explicit_values")
            if self.explicit_labels is not None and len(self.explicit_labels) != len(
                self.explicit_values
            ):
                raise ValueError("explicit tick labels must match explicit tick values")
        if self.target_count is not None and self.target_count <= 0:
            raise ValueError("target_count must be positive")


@dataclass(frozen=True, slots=True)
class AxisGuide:
    """Semantic axis guide intent attached to a View2D."""

    id: str
    view_id: str
    dimension: AxisDimension
    side: AxisSide
    visible: bool = True
    label_text: str | None = None
    spine_visible: bool = True
    grid_visible: bool = False
    tick_spec: TickSpec = field(default_factory=TickSpec)
    query_policy: GuideQueryPolicy = GuideQueryPolicy.NON_QUERYABLE
    style: AxisGuideStyle = field(default_factory=AxisGuideStyle)
    # GSP-SCENE-020: tick marks and tick labels can be hidden independently while the
    # axis, spine, axis label and grid stay; hidden tick labels reserve no space.
    tick_marks_visible: bool = True
    tick_labels_visible: bool = True
    # GSP-SCENE-025: x tick labels rotated counter-clockwise by this angle; each
    # rotated label's bounding box hangs below the tick with the edge chosen by
    # ``rotated_tick_label_anchor`` on the tick (Matplotlib rotation_mode "xtick").
    tick_label_rotation_rad: float = 0.0
    # GSP-SCENE-036: grid lines at the minor tick positions, styled by the minor_grid_*
    # style fields; needs minor ticks in tick_spec (``minor`` or auto-log minors).
    minor_grid_visible: bool = False
    # GSP-SCENE-037: place the grid lines in the panel's GSP-SCENE-031 painter order,
    # after every attachment with z_order <= grid_z_order; None keeps them below all.
    grid_z_order: int | None = None
    # ARCH-AXES-2 (GSP-VIEW-021, GSP-SCENE-054): the twin AxisDomain this guide shows, or
    # with ``converter``, the parent domain of a secondary axis (None: the primary range).
    domain_id: str | None = None
    converter: AxisConverter | None = None
    # PLAN-MATH-1 M4 (GSP-SCENE-056): markup of ``label_text``; tick labels stay plain.
    label_markup: TextMarkup = TextMarkup.PLAIN
    label_position: GuideLabelPosition = GuideLabelPosition.CENTER
    # Matrix guides (DESIGN-r2 R5): draw this guide's major tick marks, and/or its
    # spine, on the opposite side of the same dimension from the same committed ticks
    # (Matplotlib tick2line with tick1line, or the opposite spine). The opposite side
    # then belongs to this guide: no other guide of the view may sit there. Private
    # capability guide.mirror-tick-marks-v1.
    mirror_tick_marks: bool = False
    mirror_spine_visible: bool = False
    # GSP-SCENE-025: center each rotated label's bounding box on its tick at any angle
    # (Matplotlib rotation_mode "default", ha="center") instead of the xtick edge rule.
    tick_label_rotation_centered: bool = False

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.view_id)
        for name in ("mirror_tick_marks", "mirror_spine_visible"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"AxisGuide {name} must be a bool")
        if self.tick_spec.kind is TickSpecKind.AUTO_MAXN_INTEGER_V1 and (
            self.domain_id is not None or self.converter is not None
        ):
            raise ValueError("auto-maxn-integer-v1 ticks apply to primary guides only")
        if (
            self.tick_spec.kind is TickSpecKind.AUTO_MULTIPLE_V1
            or self.tick_spec.label_format is not None
        ) and (self.domain_id is not None or self.converter is not None):
            raise ValueError(
                "auto-multiple-v1 ticks and label formats apply to primary guides only"
            )
        if self.mirror_tick_marks and not (self.visible and self.tick_marks_visible):
            raise ValueError("AxisGuide mirror_tick_marks needs visible tick marks")
        if (self.mirror_tick_marks or self.mirror_spine_visible) and (
            self.minor_grid_visible
            or self.tick_spec.minor is not None
            or self.tick_spec.minor_visible
            or self.domain_id is not None
            or self.converter is not None
        ):
            raise ValueError(
                "AxisGuide mirror marks apply to primary guides without minor ticks or grid"
            )
        if self.grid_z_order is not None and (
            isinstance(self.grid_z_order, bool) or not isinstance(self.grid_z_order, int)
        ):
            raise TypeError("AxisGuide grid_z_order must be an integer or None")
        if not isinstance(self.minor_grid_visible, bool):
            raise TypeError("AxisGuide minor_grid_visible must be a bool")
        if (
            self.minor_grid_visible
            and self.tick_spec.minor is None
            and not self.tick_spec.minor_visible
        ):
            raise ValueError("AxisGuide minor_grid_visible needs minor ticks in tick_spec")
        object.__setattr__(self, "label_position", GuideLabelPosition(self.label_position))
        object.__setattr__(
            self,
            "label_markup",
            markup_field(self.label_markup, self.label_text, field_name="AxisGuide label_text"),
        )
        if self.domain_id is not None:
            validate_id(self.domain_id)
        if self.converter is not None and not isinstance(self.converter, AxisConverter):
            raise TypeError("AxisGuide converter must be an AxisConverter or None")
        rotation = self.tick_label_rotation_rad
        if isinstance(rotation, bool) or not isinstance(rotation, (int, float)):
            raise TypeError("AxisGuide tick_label_rotation_rad must be a real number")
        if not math.isfinite(rotation):
            raise ValueError("AxisGuide tick_label_rotation_rad must be finite")
        object.__setattr__(self, "tick_label_rotation_rad", float(rotation))
        if rotation and self.dimension != AxisDimension.X:
            raise ValueError("rotated tick labels are supported on x guides only")
        if not isinstance(self.tick_label_rotation_centered, bool):
            raise TypeError("AxisGuide tick_label_rotation_centered must be a bool")
        if self.tick_label_rotation_centered and not rotation:
            raise ValueError("AxisGuide tick_label_rotation_centered needs rotated tick labels")
        if not isinstance(self.style, AxisGuideStyle):
            raise TypeError("AxisGuide style must be an AxisGuideStyle")
        for name in ("tick_marks_visible", "tick_labels_visible"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"AxisGuide {name} must be a bool")
        allowed = (
            (AxisSide.BOTTOM, AxisSide.TOP)
            if self.dimension == AxisDimension.X
            else (AxisSide.LEFT, AxisSide.RIGHT)
        )
        if self.side not in allowed:
            raise ValueError(
                f"GSP_GUIDE_SIDE_INVALID: a {AxisDimension(self.dimension).value} axis guide "
                f"sits on the {' or '.join(side.value for side in allowed)} side"
            )


@dataclass(frozen=True, slots=True)
class PanelTextGuide:
    """Semantic panel-level text guide such as a title."""

    id: str
    panel_id: str
    role: PanelTextRole
    text: str
    query_policy: GuideQueryPolicy = GuideQueryPolicy.NON_QUERYABLE
    style: PanelTextGuideStyle = field(default_factory=PanelTextGuideStyle)
    alignment: TitleAlignment = TitleAlignment.CENTER
    # PLAN-MATH-1 M4 (GSP-SCENE-056): how ``text`` is read; PLAIN draws it literally.
    markup: TextMarkup = TextMarkup.PLAIN

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.panel_id)
        if not isinstance(self.alignment, TitleAlignment):
            object.__setattr__(self, "alignment", TitleAlignment(self.alignment))
        if not isinstance(self.style, PanelTextGuideStyle):
            raise TypeError("PanelTextGuide style must be a PanelTextGuideStyle")
        if not self.text:
            raise ValueError("panel text guide text must not be empty")
        object.__setattr__(
            self, "markup", markup_field(self.markup, self.text, field_name="PanelTextGuide text")
        )


def _validate_optional_nonnegative(field_name: str, value: float | None) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    if value < 0.0:
        raise ValueError(f"{field_name} must be non-negative")


def rotated_tick_label_anchor(rotation_rad: float, *, top: bool = False) -> str:
    """Edge of a rotated x tick label's bounding box placed on its tick.

    Matplotlib's rotation_mode "xtick" rule (``Text._ha_for_angle`` with the label
    above (top=True) or below the axis): ``"center"``, ``"left"`` or ``"right"``.
    """
    angle = math.degrees(rotation_rad) % 360.0
    if (
        angle <= 10
        or 85 <= angle <= 95
        or angle >= 350
        or 170 <= angle <= 190
        or 265 <= angle <= 275
    ):
        return "center"
    if 10 < angle < 85 or 190 < angle < 265:
        return "left" if top else "right"
    return "right" if top else "left"
