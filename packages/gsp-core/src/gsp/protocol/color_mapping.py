"""Shared S026 scalar color mapping utilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING
import numpy as np
import numpy.typing as npt

from .color import (
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ExtremeColors,
    ListedPalette,
    ScalarRangeClass,
)
from .ownership import immutable_array

if TYPE_CHECKING:
    from .query import ScalarColorQueryPayload, ScalarColorQueryV2


@dataclass(frozen=True, slots=True)
class ScalarColorResult:
    """One canonical scalar-to-RGBA mapping result."""

    source_value: float
    normalized_value_raw: float
    normalized_value_clipped: float
    range_class: ScalarRangeClass
    lut_index: int | None
    displayed_rgba: tuple[float, float, float, float]
    special_color: str | None = None


def resolve_color_scale(
    color_scales: Mapping[str, ColorScale] | None, color_scale_id: str
) -> ColorScale:
    """Return a color scale by id, with a protocol-oriented error."""
    if color_scales is None or color_scale_id not in color_scales:
        raise ValueError(f"missing color scale: {color_scale_id}")
    return color_scales[color_scale_id]


@lru_cache(maxsize=None)
def canonical_lut(colormap_id: ColorMapId) -> npt.NDArray[np.uint8]:
    """Return the canonical 256-entry RGBA uint8 LUT for an S026 colormap."""
    resource = resources.files(__package__).joinpath("_colormaps.npz")
    with resource.open("rb") as stream, np.load(stream) as archive:
        lut = np.asarray(archive[colormap_id.value], dtype=np.uint8).copy()
    if lut.shape != (256, 4):
        raise RuntimeError(f"invalid canonical colormap data for {colormap_id.value}")
    return immutable_array(lut)


def palette_lut(scale: ColorScale) -> npt.NDArray[np.uint8]:
    """Return immutable indexed RGBA8 rows for either palette variant."""
    if isinstance(scale.colormap, ListedPalette):
        return scale.colormap.rgba8
    return canonical_lut(scale.colormap.id)


def palette_id(scale: ColorScale) -> str:
    """Stable palette identity; descriptive names cannot alias listed contents."""
    if isinstance(scale.colormap, ListedPalette):
        return scale.colormap.content_id
    return scale.colormap.id.value


def color_scale_key(scale: ColorScale) -> tuple[object, ...]:
    """Hashable mapping cache key including normalization and extreme colors."""
    norm = scale.normalize
    return (palette_id(scale), norm.kind, norm.vmin, norm.vmax, norm.clip, scale.extremes)


def requires_color_plan(scale: ColorScale) -> bool:
    """Whether a legacy S026 reader must reject this scale before allocation."""
    return (
        not isinstance(scale.colormap, ColorMapRef)
        or not scale.normalize.clip
        or scale.extremes != ExtremeColors()
    )


def _validate_alpha(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")


def map_scalar_value(value: float, scale: ColorScale, *, alpha: float = 1.0) -> ScalarColorResult:
    """Map a finite scalar with indexed lookup and explicit unclipped specials."""
    _validate_alpha(alpha)
    source = float(value)
    if not np.isfinite(source):
        raise ValueError("scalar must be finite")
    normalize = scale.normalize
    raw = (source - normalize.vmin) / (normalize.vmax - normalize.vmin)
    if not np.isfinite(raw):
        raise ValueError("normalized coordinate must be finite in binary64")
    clipped = float(np.clip(raw, 0.0, 1.0))
    if raw < 0.0:
        range_class = ScalarRangeClass.UNDER
    elif raw > 1.0:
        range_class = ScalarRangeClass.OVER
    else:
        range_class = ScalarRangeClass.IN_RANGE
    lut = palette_lut(scale)
    lut_index: int | None = int(min(len(lut) - 1, np.floor(clipped * len(lut))))
    special = None
    if not normalize.clip and range_class is not ScalarRangeClass.IN_RANGE:
        special = range_class.value
        override = getattr(scale.extremes, special)
        rgba = np.asarray(override if override is not None else lut[lut_index], dtype=np.float64)
        lut_index = None
    else:
        rgba = lut[lut_index].astype(np.float64)
    rgba /= 255.0
    rgba[3] *= float(alpha)
    return ScalarColorResult(
        source_value=source,
        normalized_value_raw=float(raw),
        normalized_value_clipped=clipped,
        range_class=range_class,
        lut_index=lut_index,
        displayed_rgba=(float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])),
        special_color=special,
    )


def map_scalar_values(
    values: npt.ArrayLike, scale: ColorScale, *, alpha: float = 1.0
) -> npt.NDArray[np.float64]:
    """Map scalar arrays with the exact same row and special-color semantics."""
    _validate_alpha(alpha)
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("scalar values must be finite")
    normalize = scale.normalize
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw = (array - normalize.vmin) / (normalize.vmax - normalize.vmin)
    if not np.isfinite(raw).all():
        raise ValueError("normalized coordinates must be finite in binary64")
    clipped = np.clip(raw, 0.0, 1.0)
    lut = palette_lut(scale)
    indices = np.minimum(len(lut) - 1, np.floor(clipped * len(lut))).astype(np.intp)
    rgba = lut[indices].astype(np.float64)
    if not normalize.clip:
        under = scale.extremes.under if scale.extremes.under is not None else lut[0]
        over = scale.extremes.over if scale.extremes.over is not None else lut[-1]
        rgba = np.where((raw < 0)[..., None], under, rgba)
        rgba = np.where((raw > 1)[..., None], over, rgba)
    rgba /= 255.0
    rgba[..., 3] *= float(alpha)
    return rgba


def scalar_query_payload(
    scale: ColorScale,
    mapped: ScalarColorResult,
    *,
    visual_id: str,
    item_kind: str,
    color_slot: str,
    item_id: int | None = None,
    texel: tuple[int, int] | None = None,
    face_index: int | None = None,
    scene_revision: int = 0,
) -> ScalarColorQueryPayload | ScalarColorQueryV2:
    """Build the compatible query revision from the same semantic mapping result."""
    from .query import ScalarColorQueryPayload, ScalarColorQueryV2

    common = dict(
        visual_id=visual_id,
        item_kind=item_kind,
        color_slot=color_slot,
        color_scale_id=scale.id,
        source_value=mapped.source_value,
        normalized_value_raw=mapped.normalized_value_raw,
        normalized_value_clipped=mapped.normalized_value_clipped,
        range_class=mapped.range_class,
        lut_index=mapped.lut_index,
        displayed_rgba=mapped.displayed_rgba,
        item_id=item_id,
        texel=texel,
        face_index=face_index,
    )
    if requires_color_plan(scale):
        return ScalarColorQueryV2(
            **common,
            palette_id=palette_id(scale),
            palette_size=len(palette_lut(scale)),
            scene_revision=scene_revision,
            special_color=mapped.special_color,
        )
    return ScalarColorQueryPayload(**common, colormap_id=palette_id(scale))


def scalar_query_kind(payload: object) -> str | None:
    """Return the extension payload kind, rejecting unrecognized payload records."""
    from .query import (
        SCALAR_COLOR_QUERY_PAYLOAD_KIND,
        SCALAR_COLOR_QUERY_V2_KIND,
        ScalarColorQueryPayload,
        ScalarColorQueryV2,
    )

    if payload is None:
        return None
    if isinstance(payload, ScalarColorQueryV2):
        return SCALAR_COLOR_QUERY_V2_KIND
    if isinstance(payload, ScalarColorQueryPayload):
        return SCALAR_COLOR_QUERY_PAYLOAD_KIND
    raise TypeError("unrecognized scalar color query payload")
