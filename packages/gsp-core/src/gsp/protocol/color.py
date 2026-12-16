"""S026 color mapping and colorbar protocol models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import hashlib
import math
from typing import Any
from numbers import Real

import numpy as np
import numpy.typing as npt

from .guides import GuideLabelPosition
from .ids import validate_id
from .ownership import freeze_array_fields
from .text_markup import TextMarkup, markup_field


ScalarArray = npt.NDArray[np.float32] | npt.NDArray[np.float64]
RGBA8 = tuple[int, int, int, int]
MAX_LISTED_PALETTE_ROWS = 65536
COLOR_SCALE_SCHEMA_V1 = "gsp.color-scale@0.1"
COLOR_SCALE_SCHEMA_V2 = "gsp.color-scale@0.2"
COLOR_PLAN_CAPABILITY = "gsp.color-plan@0.2"
COLORBAR_TITLE_DIRECTION_CAPABILITY = "guide.colorbar_title_direction.v1"


class ColorMapKind(str, Enum):
    """Color map reference kind."""

    NAMED = "named"


class ColorMapId(str, Enum):
    """Canonical S026 named colormaps."""

    GRAY = "gray"
    VIRIDIS = "viridis"
    MAGMA = "magma"
    PLASMA = "plasma"
    INFERNO = "inferno"
    CIVIDIS = "cividis"


class NormalizeKind(str, Enum):
    """S026 normalization kind."""

    LINEAR = "linear"
    BOUNDARY = "boundary"
    LOG = "log"
    POWER = "power"
    SYMLOG = "symlog"
    TWO_SLOPE = "two_slope"


class ColorbarExtend(str, Enum):
    """Independent normalization or guide extension sides."""

    NEITHER = "neither"
    MIN = "min"
    MAX = "max"
    BOTH = "both"


class ColorbarBodyKind(str, Enum):
    CONTINUOUS = "continuous"
    BINS = "bins"
    BANDS = "bands"


class ColorbarSpacing(str, Enum):
    UNIFORM = "uniform"
    PROPORTIONAL = "proportional"


class ColorbarAxisTransform(str, Enum):
    """Guide position of a data value; NORM follows the linked scale's normalization."""

    LINEAR = "linear"
    LOG = "log"
    NORM = "norm"


class ScalarInvalidReason(IntEnum):
    VALID = 0
    MASKED = 1
    NONFINITE = 2
    NONPOSITIVE = 3


class ColorbarEndShape(str, Enum):
    TRIANGLE = "triangle"
    RECTANGLE = "rectangle"


class GuideEndLength(str, Enum):
    FIXED = "fixed"
    AUTO_UNIFORM = "auto_uniform"
    AUTO_DATA = "auto_data"
    AUTO_GUIDE = "auto_guide"


@dataclass(frozen=True, slots=True)
class GuideEnds:
    side: ColorbarExtend = ColorbarExtend.NEITHER
    shape: ColorbarEndShape = ColorbarEndShape.TRIANGLE
    low_fraction: float = 0.05
    high_fraction: float = 0.05
    length_policy: GuideEndLength = GuideEndLength.FIXED

    def __post_init__(self) -> None:
        if not isinstance(self.side, ColorbarExtend) or not isinstance(
            self.shape, ColorbarEndShape
        ):
            raise TypeError("guide end side and shape must be typed enums")
        if not isinstance(self.length_policy, GuideEndLength):
            raise TypeError("length_policy must be GuideEndLength")
        for name in ("low_fraction", "high_fraction"):
            value = getattr(self, name)
            if (
                not isinstance(value, Real)
                or isinstance(value, (bool, np.bool_))
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise ValueError("guide end fractions must be positive finite numbers")


class ScalarColorSlot(str, Enum):
    """Visual color slots that may carry scalar color encodings."""

    IMAGE = "image"
    COLOR = "color"
    FILL = "fill"
    FACE_COLOR = "face_color"


class ScalarColorDomain(str, Enum):
    """Item domain for scalar color values."""

    TEXEL = "texel"
    ITEM = "item"
    VERTEX = "vertex"
    FACE = "face"


class ColorbarTitleDirection(str, Enum):
    """Reading direction of a title, independent of scale inversion."""

    FORWARD = "forward"
    REVERSE = "reverse"


class ColorbarOrientation(str, Enum):
    """Semantic colorbar orientation."""

    VERTICAL = "vertical"
    HORIZONTAL = "horizontal"


class ColorbarPlacement(str, Enum):
    """Semantic colorbar placement side."""

    RIGHT = "right"
    LEFT = "left"
    BOTTOM = "bottom"
    TOP = "top"


class ScalarRangeClass(str, Enum):
    """Scalar range class after linear normalization."""

    UNDER = "under"
    IN_RANGE = "in_range"
    OVER = "over"


@dataclass(frozen=True, slots=True)
class ColorMapRef:
    """Reference to a canonical GSP colormap."""

    id: ColorMapId
    kind: ColorMapKind = ColorMapKind.NAMED

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ColorMapKind):
            raise TypeError("kind must be a ColorMapKind")
        if self.kind is not ColorMapKind.NAMED:
            raise ValueError("S026 accepts named colormaps only")
        if not isinstance(self.id, ColorMapId):
            raise TypeError("id must be a ColorMapId")


@dataclass(frozen=True, slots=True, eq=False)
class ListedPalette:
    """Owned straight RGBA8 rows with indexed lookup; labels are descriptive."""

    rgba8: npt.NDArray[np.uint8]
    label: str | None = None
    _content_id: str = field(init=False, repr=False, default="")

    def __post_init__(self) -> None:
        if not isinstance(self.rgba8, np.ndarray) or self.rgba8.dtype != np.uint8:
            raise TypeError("rgba8 must be a uint8 array")
        if self.rgba8.ndim != 2 or self.rgba8.shape[1] != 4:
            raise ValueError("rgba8 must have shape (N, 4)")
        if not 1 <= self.rgba8.shape[0] <= MAX_LISTED_PALETTE_ROWS:
            raise ValueError(f"palette row count must be in [1, {MAX_LISTED_PALETTE_ROWS}]")
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("label must be a string")
        freeze_array_fields(self)
        payload = self.rgba8.shape[0].to_bytes(8, "big") + self.rgba8.tobytes()
        object.__setattr__(
            self, "_content_id", "listed:sha256:" + hashlib.sha256(payload).hexdigest()
        )

    @property
    def content_id(self) -> str:
        """Content identity includes row count and every channel, never the label."""
        return self._content_id

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ListedPalette):
            return NotImplemented
        return self.rgba8.shape == other.rgba8.shape and np.array_equal(self.rgba8, other.rgba8)

    def __hash__(self) -> int:
        return hash(self._content_id)


def _validate_rgba8(name: str, value: RGBA8 | None) -> None:
    if value is not None and (
        not isinstance(value, tuple)
        or len(value) != 4
        or any(type(channel) is not int or not 0 <= channel <= 255 for channel in value)
    ):
        raise ValueError(f"{name} must be an RGBA8 tuple")


@dataclass(frozen=True, slots=True)
class ExtremeColors:
    """Unclipped extremes; absent values resolve to end rows and transparent bad."""

    under: RGBA8 | None = None
    over: RGBA8 | None = None
    bad: RGBA8 | None = None

    def __post_init__(self) -> None:
        for name in ("under", "over", "bad"):
            _validate_rgba8(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class LinearNormalize:
    """Explicit linear scalar normalization with clipping."""

    vmin: float
    vmax: float
    clip: bool = True
    kind: NormalizeKind = NormalizeKind.LINEAR

    def __post_init__(self) -> None:
        if not isinstance(self.kind, NormalizeKind):
            raise TypeError("kind must be a NormalizeKind")
        if self.kind is not NormalizeKind.LINEAR:
            raise ValueError("S026 accepts linear normalization only")
        if any(
            not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            for value in (self.vmin, self.vmax)
        ):
            raise TypeError("vmin and vmax must be real numbers")
        if not np.isfinite(self.vmin) or not np.isfinite(self.vmax):
            raise ValueError("vmin and vmax must be finite")
        if self.vmin >= self.vmax:
            raise ValueError("vmin must be less than vmax")
        if not np.isfinite(float(self.vmax) - float(self.vmin)):
            raise ValueError("normalization span must be finite in binary64")
        if type(self.clip) is not bool:
            raise TypeError("clip must be a bool")


@dataclass(frozen=True, slots=True)
class LogNormalize:
    """Stock log10 mapping; clipping determines the nonpositive policy."""

    vmin: float
    vmax: float
    clip: bool = False
    kind: NormalizeKind = NormalizeKind.LOG

    def __post_init__(self) -> None:
        LinearNormalize(self.vmin, self.vmax, self.clip)
        if self.kind is not NormalizeKind.LOG:
            raise TypeError("kind must be NormalizeKind.LOG")
        if self.vmin <= 0 or self.vmax <= 0:
            raise ValueError("log normalization limits must be strictly positive")
        if not np.log10(self.vmin) < np.log10(self.vmax):
            raise ValueError("log normalization domain collapses in binary64")


def _validate_positive_parameter(name: str, value: object) -> None:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True, slots=True)
class PowerNormalize:
    """Power law over the linear coordinate, continued linearly below vmin."""

    vmin: float
    vmax: float
    gamma: float
    clip: bool = False
    kind: NormalizeKind = NormalizeKind.POWER

    def __post_init__(self) -> None:
        LinearNormalize(self.vmin, self.vmax, self.clip)
        if self.kind is not NormalizeKind.POWER:
            raise TypeError("kind must be NormalizeKind.POWER")
        _validate_positive_parameter("gamma", self.gamma)


@dataclass(frozen=True, slots=True)
class SymLogNormalize:
    """Signed logarithmic mapping, linear on ``[-linthresh, linthresh]``.

    ``linscale`` is the number of decades (in ``base``) given to each linear half.
    """

    vmin: float
    vmax: float
    linthresh: float
    linscale: float = 1.0
    base: float = 10.0
    clip: bool = False
    kind: NormalizeKind = NormalizeKind.SYMLOG

    def __post_init__(self) -> None:
        LinearNormalize(self.vmin, self.vmax, self.clip)
        if self.kind is not NormalizeKind.SYMLOG:
            raise TypeError("kind must be NormalizeKind.SYMLOG")
        for name in ("linthresh", "linscale", "base"):
            _validate_positive_parameter(name, getattr(self, name))
        if self.base <= 1:
            raise ValueError("base must be greater than 1")


@dataclass(frozen=True, slots=True)
class TwoSlopeNormalize:
    """Two linear halves meeting at ``vcenter``, which maps to 0.5."""

    vmin: float
    vcenter: float
    vmax: float
    clip: bool = False
    kind: NormalizeKind = NormalizeKind.TWO_SLOPE

    def __post_init__(self) -> None:
        LinearNormalize(self.vmin, self.vmax, self.clip)
        if self.kind is not NormalizeKind.TWO_SLOPE:
            raise TypeError("kind must be NormalizeKind.TWO_SLOPE")
        # Each half must itself be a valid linear domain.
        LinearNormalize(self.vmin, self.vcenter)
        LinearNormalize(self.vcenter, self.vmax)


def _validate_edges(edges: ScalarArray) -> None:
    _validate_scalar_values(edges, field_name="edges")
    if edges.ndim != 1 or not 2 <= len(edges) <= MAX_LISTED_PALETTE_ROWS + 1:
        raise ValueError("edges must be a bounded 1D array with at least two values")
    if np.any(edges[1:] <= edges[:-1]):
        raise ValueError("edges must be strictly increasing")
    if not np.isfinite(float(edges[-1]) - float(edges[0])):
        raise ValueError("edge span must be finite in binary64")


@dataclass(frozen=True, slots=True, eq=False)
class BoundaryNormalize:
    """Half-open scalar bins with source-resolved per-bin table indices."""

    edges: ScalarArray
    indices: npt.NDArray[np.int64]
    clip: bool = False
    extend: ColorbarExtend = ColorbarExtend.NEITHER
    kind: NormalizeKind = NormalizeKind.BOUNDARY

    def __post_init__(self) -> None:
        _validate_edges(self.edges)
        if not isinstance(self.indices, np.ndarray) or self.indices.dtype.kind not in "iu":
            raise TypeError("indices must be an integer array")
        if self.indices.ndim != 1 or len(self.indices) != len(self.edges) - 1:
            raise ValueError("one index is required per bin")
        if np.any(self.indices < 0) or np.any(self.indices >= MAX_LISTED_PALETTE_ROWS):
            raise ValueError("bin indices must be bounded and nonnegative")
        if type(self.clip) is not bool:
            raise TypeError("clip must be a bool")
        if not isinstance(self.extend, ColorbarExtend) or self.kind is not NormalizeKind.BOUNDARY:
            raise TypeError("invalid boundary normalization variant")
        if self.clip and self.extend is not ColorbarExtend.NEITHER:
            raise ValueError("clipping cannot be combined with normalization extensions")
        freeze_array_fields(self)

    @property
    def vmin(self) -> float:
        return float(self.edges[0])

    @property
    def vmax(self) -> float:
        return float(self.edges[-1])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BoundaryNormalize) and self._key() == other._key()

    def _key(self) -> tuple[object, ...]:
        return (tuple(self.edges.tolist()), tuple(self.indices.tolist()), self.clip, self.extend)

    def __hash__(self) -> int:
        return hash(self._key())


@dataclass(frozen=True, slots=True)
class ContourBandEnd:
    side: str
    representative: float

    def __post_init__(self) -> None:
        if (
            self.side not in ("low", "high")
            or not isinstance(self.representative, Real)
            or isinstance(self.representative, (bool, np.bool_))
            or not np.isfinite(self.representative)
        ):
            raise ValueError("contour end requires low/high side and a finite representative")


@dataclass(frozen=True, slots=True, eq=False)
class ContourBands:
    """Original contour intervals, shared independently of a scale's domain."""

    id: str
    edges: ScalarArray
    representatives: ScalarArray
    low: ContourBandEnd | None = None
    high: ContourBandEnd | None = None

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_edges(self.edges)
        _validate_scalar_values(self.representatives, field_name="representatives")
        if self.representatives.ndim != 1 or len(self.representatives) != len(self.edges) - 1:
            raise ValueError("one representative required per contour interval")
        if np.any(self.representatives < self.edges[:-1]) or np.any(
            self.representatives > self.edges[1:]
        ):
            raise ValueError("representatives must lie inside their original intervals")
        for side, endpoint, direction in (("low", self.edges[0], -1), ("high", self.edges[-1], 1)):
            end = getattr(self, side)
            if end is not None and (
                not isinstance(end, ContourBandEnd)
                or end.side != side
                or direction * (end.representative - endpoint) <= 0
            ):
                raise ValueError("contour end must match its side and lie outside the body")
        freeze_array_fields(self)

    def representative(self, ordinal: int) -> float:
        count = len(self.representatives)
        if ordinal == -1 and self.low is not None:
            return self.low.representative
        if ordinal == count and self.high is not None:
            return self.high.representative
        if type(ordinal) is not int or not 0 <= ordinal < count:
            raise ValueError("unknown contour band ordinal")
        return float(self.representatives[ordinal])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ContourBands) and self._key() == other._key()

    def _key(self) -> tuple[object, ...]:
        return (
            self.id,
            tuple(self.edges.tolist()),
            tuple(self.representatives.tolist()),
            self.low,
            self.high,
        )

    def __hash__(self) -> int:
        return hash(self._key())

    def to_dict(self) -> dict[str, object]:
        from .color_codec import contour_bands_to_dict

        return contour_bands_to_dict(self)

    @classmethod
    def from_dict(cls, payload: object) -> ContourBands:
        from .color_codec import contour_bands_from_dict

        return contour_bands_from_dict(payload)


@dataclass(frozen=True, slots=True)
class ColorbarBody:
    kind: ColorbarBodyKind = ColorbarBodyKind.CONTINUOUS
    bands_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ColorbarBodyKind):
            raise TypeError("kind must be ColorbarBodyKind")
        if self.kind is ColorbarBodyKind.BANDS:
            if self.bands_id is None:
                raise TypeError("protocol id must be a string")
            validate_id(self.bands_id)
        elif self.bands_id is not None:
            raise ValueError("only a contour body references bands")


TransformedNormalize = PowerNormalize | SymLogNormalize | TwoSlopeNormalize
Normalization = LinearNormalize | BoundaryNormalize | LogNormalize | TransformedNormalize


@dataclass(frozen=True, slots=True)
class ColorScale:
    """Shared scalar-to-color mapping resource."""

    id: str
    colormap: ColorMapRef | ListedPalette
    normalize: Normalization
    description: str | None = None
    extremes: ExtremeColors = field(default_factory=ExtremeColors)

    def __post_init__(self) -> None:
        validate_id(self.id)
        if not isinstance(self.colormap, (ColorMapRef, ListedPalette)):
            raise TypeError("colormap must be a ColorMapRef or ListedPalette")
        if not isinstance(self.normalize, Normalization):
            raise TypeError("normalize must be a supported normalization record")
        if isinstance(self.normalize, BoundaryNormalize):
            count = len(self.colormap.rgba8) if isinstance(self.colormap, ListedPalette) else 256
            reserved = int(
                self.normalize.extend in (ColorbarExtend.MIN, ColorbarExtend.BOTH)
            ) + int(self.normalize.extend in (ColorbarExtend.MAX, ColorbarExtend.BOTH))
            if (
                np.any(self.normalize.indices >= count)
                or len(self.normalize.indices) + reserved > count
            ):
                raise ValueError("boundary regions or indices exceed palette size")
        if self.description is not None and not isinstance(self.description, str):
            raise TypeError("description must be a string")
        if not isinstance(self.extremes, ExtremeColors):
            raise TypeError("extremes must be ExtremeColors")

    def to_dict(self) -> dict[str, object]:
        """Versioned JSON record; legacy mappings keep their original field defaults."""
        from .color_codec import color_scale_to_dict

        return color_scale_to_dict(self)

    @classmethod
    def from_dict(
        cls,
        payload: object,
        *,
        supported_schemas: tuple[str, ...] = (COLOR_SCALE_SCHEMA_V1, COLOR_SCALE_SCHEMA_V2),
    ) -> ColorScale:
        """Read only declared supported revisions, rejecting unknown fields."""
        from .color_codec import color_scale_from_dict

        return color_scale_from_dict(payload, supported_schemas=supported_schemas)


@dataclass(frozen=True, slots=True)
class ScalarColorEncoding:
    """Slot-specific scalar values linked to a color scale."""

    slot: ScalarColorSlot
    values: ScalarArray
    color_scale_id: str
    alpha: float = 1.0
    domain: ScalarColorDomain | None = None
    bands_id: str | None = None
    band_ordinals: npt.NDArray[np.int64] | None = None
    valid: npt.NDArray[np.bool_] | None = None
    invalid_reasons: npt.NDArray[np.uint8] | None = None
    source_cell_ids: npt.NDArray[np.int64] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.slot, ScalarColorSlot):
            raise TypeError("slot must be a ScalarColorSlot")
        validate_id(self.color_scale_id)
        _validate_scalar_values(self.values, field_name="values")
        validate_scalar_validity(self.values, self.valid, self.invalid_reasons)
        if self.source_cell_ids is not None:
            if (
                not isinstance(self.source_cell_ids, np.ndarray)
                or self.source_cell_ids.dtype.kind not in "iu"
            ):
                raise TypeError("source_cell_ids must be an integer array")
            if (
                self.source_cell_ids.ndim != 1
                or len(self.source_cell_ids) == 0
                or np.any(self.source_cell_ids < 0)
            ):
                raise ValueError("source_cell_ids must be nonempty 1D nonnegative ordinals")
        if not np.isfinite(self.alpha):
            raise ValueError("alpha must be finite")
        if self.alpha < 0.0 or self.alpha > 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.domain is not None and not isinstance(self.domain, ScalarColorDomain):
            raise TypeError("domain must be a ScalarColorDomain")
        if (self.bands_id is None) != (self.band_ordinals is None):
            raise ValueError("bands_id and band_ordinals must be supplied together")
        if self.bands_id is not None:
            validate_id(self.bands_id)
            if (
                not isinstance(self.band_ordinals, np.ndarray)
                or self.band_ordinals.dtype.kind not in "iu"
            ):
                raise TypeError("band_ordinals must be an integer array")
            if self.band_ordinals.ndim != 1 or len(self.band_ordinals) == 0:
                raise ValueError("band_ordinals must be a nonempty 1D array")
        freeze_array_fields(self)


@dataclass(frozen=True, slots=True)
class ColorbarGuideStyle:
    """Canvas-pixel colorbar style hints shared by backend lowerings."""

    ramp_width_px: float = 36.0
    tick_length_px: float = 6.0
    label_gap_px: float = 6.0
    min_length_px: float = 160.0
    length_fraction: float = 0.62
    minor_tick_length_px: float = 3.0
    minor_tick_width_px: float = 0.8
    minor_tick_label_size_px: float = 8.0

    def __post_init__(self) -> None:
        _validate_positive_finite("ramp_width_px", self.ramp_width_px)
        _validate_positive_finite("tick_length_px", self.tick_length_px)
        _validate_positive_finite("label_gap_px", self.label_gap_px)
        _validate_positive_finite("min_length_px", self.min_length_px)
        _validate_positive_finite("length_fraction", self.length_fraction)
        if self.length_fraction > 1.0:
            raise ValueError("length_fraction must be <= 1")
        for name in ("minor_tick_length_px", "minor_tick_width_px"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError("minor tick dimensions must be finite and nonnegative")
        _validate_positive_finite("minor_tick_label_size_px", self.minor_tick_label_size_px)


@dataclass(frozen=True, slots=True)
class ColorbarGuide:
    """Semantic guide representing a color scale in a panel."""

    id: str
    panel_id: str
    color_scale_id: str
    linked_visual_ids: tuple[str, ...] = ()
    orientation: ColorbarOrientation = ColorbarOrientation.VERTICAL
    placement: ColorbarPlacement | None = None
    label: str = ""
    ticks: tuple[float, ...] = ()
    tick_labels: tuple[str, ...] | None = None
    style: ColorbarGuideStyle = field(default_factory=ColorbarGuideStyle)
    # PLAN-MATH-1 M4 (GSP-SCENE-056): markup of ``label`` (the colour-bar title); tick labels
    # stay plain.
    label_markup: TextMarkup = TextMarkup.PLAIN
    label_position: GuideLabelPosition = GuideLabelPosition.CENTER
    body: ColorbarBody = field(default_factory=ColorbarBody)
    spacing: ColorbarSpacing = ColorbarSpacing.UNIFORM
    axis_transform: ColorbarAxisTransform = ColorbarAxisTransform.LINEAR
    inverted: bool = False
    ends: GuideEnds = field(default_factory=GuideEnds)
    anchor_fraction: float = 0.5
    auto_ticks: bool = True
    tick_label_markups: tuple[TextMarkup, ...] | None = None
    minor_ticks: tuple[float, ...] = ()
    minor_tick_labels: tuple[str, ...] | None = None
    minor_tick_label_markups: tuple[TextMarkup, ...] | None = None
    title_direction: ColorbarTitleDirection = ColorbarTitleDirection.FORWARD

    def __post_init__(self) -> None:
        for name in (
            "linked_visual_ids",
            "ticks",
            "tick_labels",
            "minor_ticks",
            "minor_tick_labels",
            "tick_label_markups",
            "minor_tick_label_markups",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        validate_id(self.id)
        validate_id(self.panel_id)
        validate_id(self.color_scale_id)
        for visual_id in self.linked_visual_ids:
            validate_id(visual_id)
        if not isinstance(self.orientation, ColorbarOrientation):
            raise TypeError("orientation must be a ColorbarOrientation")
        placement = self.placement or _default_colorbar_placement(self.orientation)
        if not isinstance(placement, ColorbarPlacement):
            raise TypeError("placement must be a ColorbarPlacement")
        _validate_colorbar_placement(self.orientation, placement)
        object.__setattr__(self, "placement", placement)
        if not isinstance(self.label, str):
            raise TypeError("label must be a string")
        object.__setattr__(self, "label_position", GuideLabelPosition(self.label_position))
        direction = ColorbarTitleDirection(self.title_direction)
        if (
            direction is ColorbarTitleDirection.REVERSE
            and self.orientation is not ColorbarOrientation.VERTICAL
        ):
            raise ValueError("reverse colorbar titles require a vertical bar")
        object.__setattr__(self, "title_direction", direction)
        object.__setattr__(
            self,
            "label_markup",
            markup_field(self.label_markup, self.label, field_name="ColorbarGuide label"),
        )
        if not isinstance(self.style, ColorbarGuideStyle):
            raise TypeError("style must be a ColorbarGuideStyle")
        if not isinstance(self.body, ColorbarBody):
            raise TypeError("body must be ColorbarBody")
        if not isinstance(self.spacing, ColorbarSpacing):
            raise TypeError("spacing must be ColorbarSpacing")
        if not isinstance(self.axis_transform, ColorbarAxisTransform):
            raise TypeError("axis_transform must be ColorbarAxisTransform")
        if (
            self.axis_transform is ColorbarAxisTransform.NORM
            and self.body.kind is not ColorbarBodyKind.CONTINUOUS
        ):
            raise ValueError("a normalization axis requires a continuous body")
        if type(self.inverted) is not bool:
            raise TypeError("inverted must be a bool")
        if type(self.auto_ticks) is not bool:
            raise TypeError("auto_ticks must be a bool")
        if not isinstance(self.ends, GuideEnds):
            raise TypeError("ends must be GuideEnds")
        if not np.isfinite(self.anchor_fraction) or not 0 <= self.anchor_fraction <= 1:
            raise ValueError("anchor_fraction must be in [0, 1]")
        if any(not np.isfinite(tick) for tick in self.ticks):
            raise ValueError("ticks must be finite")
        if len(self.ticks) > MAX_LISTED_PALETTE_ROWS:
            raise ValueError("too many colorbar ticks")
        if self.tick_labels is not None:
            if len(self.tick_labels) != len(self.ticks):
                raise ValueError("tick_labels length must match ticks")
            if any(not isinstance(label, str) for label in self.tick_labels):
                raise TypeError("tick_labels entries must be strings")
        if len(self.minor_ticks) > MAX_LISTED_PALETTE_ROWS or any(
            not np.isfinite(v) for v in self.minor_ticks
        ):
            raise ValueError("minor ticks must be finite and bounded")
        if self.minor_tick_labels is not None and (
            len(self.minor_tick_labels) != len(self.minor_ticks)
            or any(not isinstance(v, str) for v in self.minor_tick_labels)
        ):
            raise ValueError("minor labels must match minor tick values")
        for field_name, ticks, labels in (
            ("tick_label_markups", self.ticks, self.tick_labels),
            ("minor_tick_label_markups", self.minor_ticks, self.minor_tick_labels),
        ):
            modes = getattr(self, field_name)
            if modes is not None:
                if len(modes) != len(ticks):
                    raise ValueError("tick markup count must match explicit tick values")
                texts = (
                    labels if labels is not None else tuple(format(float(v), ".6g") for v in ticks)
                )
                object.__setattr__(
                    self,
                    field_name,
                    tuple(
                        markup_field(mode, text, field_name=field_name)
                        for mode, text in zip(modes, texts)
                    ),
                )

    def to_dict(self) -> dict[str, object]:
        from .color_codec import colorbar_to_dict

        return colorbar_to_dict(self)

    @classmethod
    def from_dict(
        cls,
        payload: object,
        *,
        supported_schemas: tuple[str, ...] = (
            "gsp.colorbar@0.1",
            "gsp.colorbar@0.2",
            "gsp.colorbar@0.3",
        ),
    ) -> ColorbarGuide:
        from .color_codec import colorbar_from_dict

        return colorbar_from_dict(payload, supported_schemas=supported_schemas)


def validate_scalar_validity(
    values: npt.NDArray[Any],
    valid: npt.NDArray[np.bool_] | None,
    reasons: npt.NDArray[np.uint8] | None,
) -> None:
    """Validate an owned explicit mask, keeping nonfinite source provenance separate."""
    if valid is not None:
        if np.ma.is_masked(valid):
            raise ValueError("valid cannot itself contain masked values")
        if not isinstance(valid, np.ndarray) or valid.dtype != np.bool_:
            raise TypeError("valid must be a boolean array")
        if valid.shape != values.shape:
            raise ValueError("valid shape must match scalar values")
    if reasons is not None:
        if np.ma.is_masked(reasons):
            raise ValueError("invalid_reasons cannot contain masked values")
        if valid is None:
            raise ValueError("invalid_reasons requires explicit validity")
        if not isinstance(reasons, np.ndarray) or reasons.dtype != np.uint8:
            raise TypeError("invalid_reasons must be a uint8 array")
        if reasons.shape != values.shape or np.any(reasons > ScalarInvalidReason.NONPOSITIVE):
            raise ValueError("invalid reason shape or code")
        if np.any((reasons == ScalarInvalidReason.VALID) != valid):
            raise ValueError("invalid reasons must agree with validity")
        if np.any((reasons == ScalarInvalidReason.NONPOSITIVE) & (values > 0)):
            raise ValueError("nonpositive reason requires a nonpositive source")


def _validate_scalar_values(values: ScalarArray, *, field_name: str) -> None:
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{field_name} must be a NumPy array")
    if np.ma.is_masked(values):
        raise ValueError(f"{field_name} must not contain masked values")
    if values.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"{field_name} must be float32 or float64")
    if values.ndim < 1:
        raise ValueError(f"{field_name} must have at least one dimension")
    if values.size == 0:
        raise ValueError(f"{field_name} must not be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{field_name} must be finite")


def _validate_positive_finite(field_name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be positive and finite")


def _default_colorbar_placement(
    orientation: ColorbarOrientation,
) -> ColorbarPlacement:
    if orientation is ColorbarOrientation.VERTICAL:
        return ColorbarPlacement.RIGHT
    return ColorbarPlacement.BOTTOM


def _validate_colorbar_placement(
    orientation: ColorbarOrientation, placement: ColorbarPlacement
) -> None:
    if orientation is ColorbarOrientation.VERTICAL and placement not in (
        ColorbarPlacement.RIGHT,
        ColorbarPlacement.LEFT,
    ):
        raise ValueError("vertical colorbars must be placed right or left")
    if orientation is ColorbarOrientation.HORIZONTAL and placement not in (
        ColorbarPlacement.BOTTOM,
        ColorbarPlacement.TOP,
    ):
        raise ValueError("horizontal colorbars must be placed bottom or top")


def validate_scalar_encoding_shape(
    encoding: ScalarColorEncoding,
    *,
    slot: ScalarColorSlot,
    shape: tuple[int, ...],
    domain: ScalarColorDomain,
) -> None:
    """Validate a scalar color encoding against a visual slot and item shape."""
    if encoding.slot is not slot:
        raise ValueError(f"scalar encoding slot must be {slot.value}")
    if encoding.values.shape != shape:
        raise ValueError(f"scalar encoding values must have shape {shape}")
    if encoding.domain is not None and encoding.domain is not domain:
        raise ValueError(f"scalar encoding domain must be {domain.value}")
    if encoding.source_cell_ids is not None and domain is not ScalarColorDomain.VERTEX:
        raise ValueError("source_cell_ids require a triangle vertex encoding")
