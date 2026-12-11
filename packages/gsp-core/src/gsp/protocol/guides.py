"""Semantic guide protocol models for axes and panel text."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

from .dashes import StrokeDash, validate_optional_stroke_dash
from .ids import validate_id


class AxisDimension(str, Enum):
    """Supported 2D axis dimensions."""

    X = "x"
    Y = "y"


class AxisSide(str, Enum):
    """Supported 2D axis sides for the first guide slice."""

    BOTTOM = "bottom"
    LEFT = "left"


class TickSpecKind(str, Enum):
    """Tick authority for an axis guide."""

    NONE = "none"
    EXPLICIT = "explicit"
    AUTO_LINEAR_NICE_V0 = "auto-linear-nice-v0"
    # GSP-SCENE-030: automatic decade ticks on a log axis (Matplotlib 3.11 LogLocator).
    AUTO_LOG_V1 = "auto-log-v1"
    BACKEND_ADAPTED = "backend-adapted"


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

    def __post_init__(self) -> None:
        if not isinstance(self.tick_direction, TickDirection):
            raise TypeError("AxisGuideStyle tick_direction must be a TickDirection")
        for name in ("grid_dash", "spine_dash", "tick_dash"):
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
        ):
            _validate_optional_nonnegative(field_name, getattr(self, field_name))


@dataclass(frozen=True, slots=True)
class PanelTextGuideStyle:
    """Logical-pixel style hints for panel text guides."""

    title_font_size_px: float | None = None
    guide_margin_px: float | None = None

    def __post_init__(self) -> None:
        _validate_optional_nonnegative("title_font_size_px", self.title_font_size_px)
        _validate_optional_nonnegative("guide_margin_px", self.guide_margin_px)


@dataclass(frozen=True, slots=True)
class TickSpec:
    """Semantic tick specification for an axis guide.

    For ``auto-log-v1`` (GSP-SCENE-030), ``target_count`` is Matplotlib's ``numticks``:
    None requests the automatic count from the axis length, an integer fixes it.
    ``minor_visible`` draws the kind's unlabelled minor ticks; only ``auto-log-v1``
    defines minor ticks in this version.
    """

    kind: TickSpecKind = TickSpecKind.AUTO_LINEAR_NICE_V0
    explicit_values: tuple[float, ...] = ()
    explicit_labels: tuple[str, ...] | None = None
    target_count: int | None = 7
    minor_visible: bool = False

    @classmethod
    def auto_log(cls, *, numticks: int | None = None, minor_visible: bool = True) -> TickSpec:
        """GSP-SCENE-030 automatic log ticks; Matplotlib's defaults unless overridden."""
        return cls(
            kind=TickSpecKind.AUTO_LOG_V1, target_count=numticks, minor_visible=minor_visible
        )

    def __post_init__(self) -> None:
        if not isinstance(self.minor_visible, bool):
            raise TypeError("TickSpec minor_visible must be a bool")
        if self.minor_visible and self.kind != TickSpecKind.AUTO_LOG_V1:
            raise ValueError("minor ticks are defined for auto-log-v1 ticks only")
        if self.kind == TickSpecKind.AUTO_LOG_V1 and self.explicit_values:
            raise ValueError("auto-log-v1 TickSpec takes no explicit values")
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

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.view_id)
        rotation = self.tick_label_rotation_rad
        if isinstance(rotation, bool) or not isinstance(rotation, (int, float)):
            raise TypeError("AxisGuide tick_label_rotation_rad must be a real number")
        if not math.isfinite(rotation):
            raise ValueError("AxisGuide tick_label_rotation_rad must be finite")
        object.__setattr__(self, "tick_label_rotation_rad", float(rotation))
        if rotation and self.dimension != AxisDimension.X:
            raise ValueError("rotated tick labels are supported on x guides only")
        if not isinstance(self.style, AxisGuideStyle):
            raise TypeError("AxisGuide style must be an AxisGuideStyle")
        for name in ("tick_marks_visible", "tick_labels_visible"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"AxisGuide {name} must be a bool")
        if self.dimension == AxisDimension.X and self.side != AxisSide.BOTTOM:
            raise ValueError("the first axis guide slice supports x guides on the bottom side only")
        if self.dimension == AxisDimension.Y and self.side != AxisSide.LEFT:
            raise ValueError("the first axis guide slice supports y guides on the left side only")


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

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.panel_id)
        if not isinstance(self.alignment, TitleAlignment):
            object.__setattr__(self, "alignment", TitleAlignment(self.alignment))
        if not isinstance(self.style, PanelTextGuideStyle):
            raise TypeError("PanelTextGuide style must be a PanelTextGuideStyle")
        if not self.text:
            raise ValueError("panel text guide text must not be empty")


def _validate_optional_nonnegative(field_name: str, value: float | None) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    if value < 0.0:
        raise ValueError(f"{field_name} must be non-negative")


def rotated_tick_label_anchor(rotation_rad: float) -> str:
    """Edge of a rotated bottom x tick label's bounding box placed on its tick.

    Matplotlib's rotation_mode "xtick" rule (``Text._ha_for_angle`` with the label
    hanging below the axis): ``"center"``, ``"left"`` or ``"right"``.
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
        return "right"
    return "left"
