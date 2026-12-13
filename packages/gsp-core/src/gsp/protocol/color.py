"""S026 color mapping and colorbar protocol models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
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
class ColorScale:
    """Shared scalar-to-color mapping resource."""

    id: str
    colormap: ColorMapRef | ListedPalette
    normalize: LinearNormalize
    description: str | None = None
    extremes: ExtremeColors = field(default_factory=ExtremeColors)

    def __post_init__(self) -> None:
        validate_id(self.id)
        if not isinstance(self.colormap, (ColorMapRef, ListedPalette)):
            raise TypeError("colormap must be a ColorMapRef or ListedPalette")
        if not isinstance(self.normalize, LinearNormalize):
            raise TypeError("normalize must be a LinearNormalize")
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

    def __post_init__(self) -> None:
        if not isinstance(self.slot, ScalarColorSlot):
            raise TypeError("slot must be a ScalarColorSlot")
        validate_id(self.color_scale_id)
        _validate_scalar_values(self.values, field_name="values")
        if not np.isfinite(self.alpha):
            raise ValueError("alpha must be finite")
        if self.alpha < 0.0 or self.alpha > 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.domain is not None and not isinstance(self.domain, ScalarColorDomain):
            raise TypeError("domain must be a ScalarColorDomain")
        freeze_array_fields(self)


@dataclass(frozen=True, slots=True)
class ColorbarGuideStyle:
    """Canvas-pixel colorbar style hints shared by backend lowerings."""

    ramp_width_px: float = 36.0
    tick_length_px: float = 6.0
    label_gap_px: float = 6.0
    min_length_px: float = 160.0
    length_fraction: float = 0.62

    def __post_init__(self) -> None:
        _validate_positive_finite("ramp_width_px", self.ramp_width_px)
        _validate_positive_finite("tick_length_px", self.tick_length_px)
        _validate_positive_finite("label_gap_px", self.label_gap_px)
        _validate_positive_finite("min_length_px", self.min_length_px)
        _validate_positive_finite("length_fraction", self.length_fraction)
        if self.length_fraction > 1.0:
            raise ValueError("length_fraction must be <= 1")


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

    def __post_init__(self) -> None:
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
        object.__setattr__(
            self,
            "label_markup",
            markup_field(self.label_markup, self.label, field_name="ColorbarGuide label"),
        )
        if not isinstance(self.style, ColorbarGuideStyle):
            raise TypeError("style must be a ColorbarGuideStyle")
        if any(not np.isfinite(tick) for tick in self.ticks):
            raise ValueError("ticks must be finite")
        if self.tick_labels is not None:
            if len(self.tick_labels) != len(self.ticks):
                raise ValueError("tick_labels length must match ticks")
            if any(not isinstance(label, str) for label in self.tick_labels):
                raise TypeError("tick_labels entries must be strings")


def _validate_scalar_values(values: ScalarArray, *, field_name: str) -> None:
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
