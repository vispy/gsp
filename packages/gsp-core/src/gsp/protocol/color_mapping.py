"""Shared S026 scalar color mapping utilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING, TypedDict
import numpy as np
import numpy.typing as npt

from .color import (
    BoundaryNormalize,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ExtremeColors,
    LinearNormalize,
    ListedPalette,
    LogNormalize,
    PowerNormalize,
    ScalarRangeClass,
    ScalarInvalidReason,
    SymLogNormalize,
    TransformedNormalize,
    validate_scalar_validity,
)
from .ownership import immutable_array

if TYPE_CHECKING:
    from .color import ContourBands, ColorbarGuide, ScalarColorEncoding
    from .color_guides import ColorGuidePlan
    from .visuals import ImageVisual
    from ..scene import SceneVisual
    from .query import ScalarColorQueryPayload, ScalarColorQueryV2


@dataclass(frozen=True, slots=True)
class ScalarColorResult:
    """One canonical scalar-to-RGBA mapping result."""

    source_value: float | None
    normalized_value_raw: float | None
    normalized_value_clipped: float | None
    range_class: ScalarRangeClass | None
    lut_index: int | None
    displayed_rgba: tuple[float, float, float, float]
    special_color: str | None = None
    bin_index: int | None = None
    valid: bool = True
    invalid_reason: str | None = None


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
    return (palette_id(scale), norm, scale.extremes)


def requires_color_plan(scale: ColorScale) -> bool:
    """Whether a legacy S026 reader must reject this scale before allocation."""
    return (
        not isinstance(scale.colormap, ColorMapRef)
        or not isinstance(scale.normalize, LinearNormalize)
        or not scale.normalize.clip
        or scale.extremes != ExtremeColors()
    )


def _validate_alpha(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")


def map_scalar_value(
    value: float,
    scale: ColorScale,
    *,
    alpha: float = 1.0,
    valid: bool = True,
    invalid_reason: str | ScalarInvalidReason | None = None,
) -> ScalarColorResult:
    """Map a finite scalar with indexed lookup and explicit unclipped specials."""
    _validate_alpha(alpha)
    source = float(value)
    if not np.isfinite(source):
        raise ValueError("scalar must be finite")
    if type(valid) is not bool:
        raise TypeError("valid must be a bool")
    if valid and invalid_reason not in (None, ScalarInvalidReason.VALID):
        raise ValueError("valid source cannot carry an invalid reason")
    if not valid:
        if isinstance(invalid_reason, ScalarInvalidReason):
            invalid_reason = invalid_reason.name.lower()
        reason = invalid_reason or "masked"
        if reason not in ("masked", "nonfinite", "nonpositive"):
            raise ValueError("unknown invalid reason")
        if reason == "nonpositive" and source > 0:
            raise ValueError("nonpositive reason requires a nonpositive source")
        rgba = np.asarray(scale.extremes.bad or (0, 0, 0, 0), dtype=np.float64) / 255
        rgba[3] *= alpha
        return ScalarColorResult(
            None if reason == "nonfinite" else source,
            None,
            None,
            None,
            None,
            (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])),
            "bad",
            valid=False,
            invalid_reason=reason,
        )
    normalize = scale.normalize
    if isinstance(normalize, BoundaryNormalize):
        return _map_boundary_value(source, scale, alpha=alpha)
    if isinstance(normalize, LogNormalize):
        if source <= 0 and not normalize.clip:
            return map_scalar_value(
                source, scale, alpha=alpha, valid=False, invalid_reason="nonpositive"
            )
        raw = (
            None
            if source <= 0
            else float(
                (np.log10(source) - np.log10(normalize.vmin))
                / (np.log10(normalize.vmax) - np.log10(normalize.vmin))
            )
        )
    elif isinstance(normalize, TransformedNormalize):
        raw = float(transformed_coordinates(normalize, [source])[0])
    else:
        raw = (source - normalize.vmin) / (normalize.vmax - normalize.vmin)
    if raw is not None and not np.isfinite(raw):
        raise ValueError("normalized coordinate must be finite in binary64")
    if source == normalize.vmin:
        raw = 0.0
    elif source == normalize.vmax:
        raw = 1.0
    clipped = 0.0 if raw is None else float(np.clip(raw, 0.0, 1.0))
    if source < normalize.vmin:
        range_class = ScalarRangeClass.UNDER
    elif source > normalize.vmax:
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
        normalized_value_raw=None if raw is None else float(raw),
        normalized_value_clipped=clipped,
        range_class=range_class,
        lut_index=lut_index,
        displayed_rgba=(float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])),
        special_color=special,
    )


def map_scalar_values(
    values: npt.ArrayLike,
    scale: ColorScale,
    *,
    alpha: float = 1.0,
    valid: npt.NDArray[np.bool_] | None = None,
    invalid_reasons: npt.NDArray[np.uint8] | None = None,
) -> npt.NDArray[np.float64]:
    """Map scalar arrays with the exact same row and special-color semantics."""
    _validate_alpha(alpha)
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("scalar values must be finite")
    validate_scalar_validity(array, valid, invalid_reasons)
    if valid is not None:
        safe = np.where(valid, array, scale.normalize.vmin)
        rgba = map_scalar_values(safe, scale, alpha=alpha)
        bad = np.asarray(scale.extremes.bad or (0, 0, 0, 0), dtype=np.float64) / 255
        bad[3] *= alpha
        return np.where(valid[..., None], rgba, bad)
    normalize = scale.normalize
    if isinstance(normalize, BoundaryNormalize):
        return _map_boundary_values(array, scale, alpha=alpha)
    if isinstance(normalize, LogNormalize):
        return _map_log_values(array, scale, alpha=alpha)
    if isinstance(normalize, TransformedNormalize):
        raw = transformed_coordinates(normalize, array)
        below, above = array < normalize.vmin, array > normalize.vmax
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            raw = (array - normalize.vmin) / (normalize.vmax - normalize.vmin)
        below, above = raw < 0, raw > 1
    if not np.isfinite(raw).all():
        raise ValueError("normalized coordinates must be finite in binary64")
    clipped = np.clip(raw, 0.0, 1.0)
    lut = palette_lut(scale)
    indices = np.minimum(len(lut) - 1, np.floor(clipped * len(lut))).astype(np.intp)
    rgba = lut[indices].astype(np.float64)
    if not normalize.clip:
        under = scale.extremes.under if scale.extremes.under is not None else lut[0]
        over = scale.extremes.over if scale.extremes.over is not None else lut[-1]
        rgba = np.where(below[..., None], under, rgba)
        rgba = np.where(above[..., None], over, rgba)
    rgba /= 255.0
    rgba[..., 3] *= float(alpha)
    return rgba


class _QueryFields(TypedDict):
    visual_id: str
    item_kind: str
    color_slot: str
    color_scale_id: str
    source_value: float | None
    normalized_value_raw: float | None
    normalized_value_clipped: float | None
    range_class: ScalarRangeClass | None
    lut_index: int | None
    displayed_rgba: tuple[float, float, float, float]
    item_id: int | None
    texel: tuple[int, int] | None
    face_index: int | None


class _FaceFields(TypedDict, total=False):
    face_index: int
    bands_id: str
    band_ordinal: int
    representative_value: float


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
    bands_id: str | None = None,
    band_ordinal: int | None = None,
    representative_value: float | None = None,
    force_v2: bool = False,
) -> ScalarColorQueryPayload | ScalarColorQueryV2:
    """Build the compatible query revision from the same semantic mapping result."""
    from .query import ScalarColorQueryPayload, ScalarColorQueryV2

    if type(force_v2) is not bool:
        raise TypeError("force_v2 must be a bool")
    common = _QueryFields(
        visual_id=visual_id,
        item_kind=item_kind,
        color_slot=color_slot,
        color_scale_id=scale.id,
        source_value=None if bands_id is not None else mapped.source_value,
        normalized_value_raw=mapped.normalized_value_raw,
        normalized_value_clipped=mapped.normalized_value_clipped,
        range_class=mapped.range_class,
        lut_index=mapped.lut_index,
        displayed_rgba=mapped.displayed_rgba,
        item_id=item_id,
        texel=texel,
        face_index=face_index,
    )
    if requires_color_plan(scale) or bands_id is not None or not mapped.valid or force_v2:
        return ScalarColorQueryV2(
            **common,
            palette_id=palette_id(scale),
            palette_size=len(palette_lut(scale)),
            scene_revision=scene_revision,
            special_color=mapped.special_color,
            bin_index=mapped.bin_index,
            band_id=bands_id,
            band_ordinal=band_ordinal,
            representative_value=representative_value,
            valid=mapped.valid,
            invalid_reason=mapped.invalid_reason,
        )
    if (
        mapped.source_value is None
        or mapped.normalized_value_raw is None
        or mapped.normalized_value_clipped is None
        or mapped.range_class is None
        or mapped.lut_index is None
    ):
        raise ValueError("legacy scalar query requires a complete mapping")
    return ScalarColorQueryPayload(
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
        colormap_id=palette_id(scale),
    )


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


def _map_boundary_value(source: float, scale: ColorScale, *, alpha: float) -> ScalarColorResult:
    norm = scale.normalize
    assert isinstance(norm, BoundaryNormalize)
    lut = palette_lut(scale)
    ordinal = int(np.searchsorted(norm.edges, source, side="right")) - 1
    cls = (
        ScalarRangeClass.UNDER
        if source < norm.vmin
        else ScalarRangeClass.OVER
        if source >= norm.vmax
        else ScalarRangeClass.IN_RANGE
    )
    special = None
    if cls is not ScalarRangeClass.IN_RANGE and not norm.clip:
        special = cls.value
        color = getattr(scale.extremes, special)
        if color is None:
            color = lut[0 if cls is ScalarRangeClass.UNDER else -1]
        index = None
        band = None
    else:
        # Matplotlib clipped final edges select the final palette row, independently
        # of the ordinary band's resolved index (notably for a single region).
        band = min(len(norm.indices) - 1, max(0, ordinal))
        index = len(lut) - 1 if cls is ScalarRangeClass.OVER else int(norm.indices[band])
        color = lut[index]
    rgba = np.asarray(color, dtype=np.float64) / 255
    rgba[3] *= alpha
    return ScalarColorResult(
        source,
        None,
        None,
        cls,
        index,
        (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])),
        special,
        band,
    )


def _map_boundary_values(
    array: npt.NDArray[np.float64], scale: ColorScale, *, alpha: float
) -> npt.NDArray[np.float64]:
    norm = scale.normalize
    assert isinstance(norm, BoundaryNormalize)
    lut = palette_lut(scale)
    ordinals = np.searchsorted(norm.edges, array, side="right") - 1
    bands = np.clip(ordinals, 0, len(norm.indices) - 1)
    indices = norm.indices[bands].astype(np.intp)
    under, over = array < norm.vmin, array >= norm.vmax
    if norm.clip:
        indices = np.where(over, len(lut) - 1, indices)
    rgba = lut[indices].astype(np.float64)
    if not norm.clip:
        rgba = np.where(
            under[..., None],
            scale.extremes.under if scale.extremes.under is not None else lut[0],
            rgba,
        )
        rgba = np.where(
            over[..., None],
            scale.extremes.over if scale.extremes.over is not None else lut[-1],
            rgba,
        )
    rgba /= 255
    rgba[..., 3] *= alpha
    return rgba


def guide_plan(
    scale: ColorScale, guide: ColorbarGuide, *, bands: ContourBands | None = None
) -> ColorGuidePlan:
    """Resolve the shared immutable guide plan (lazy import avoids a module cycle)."""
    from .color_guides import guide_plan as resolve

    return resolve(scale, guide, bands=bands)


def inspect_scalar_color(
    visual: SceneVisual,
    color_scales: Mapping[str, ColorScale],
    *,
    index: int | tuple[int, int],
    bands: Mapping[str, ContourBands] | None = None,
    scene_revision: int = 0,
) -> ScalarColorQueryPayload | ScalarColorQueryV2:
    """Inspect an explicit source address; this performs no coordinate picking.

    Image addresses are (row, column), matching existing scalar texel query IDs.
    Paths and points use original item ordinals; flat triangle lists use triangle
    ordinals after indexing, retaining the original public triangle identity.
    """
    from .visuals import (
        ImageVisual,
        PrimitiveVisual,
        PrimitiveTopology,
        PathVisual,
        PointVisual,
        MarkerVisual,
        MeshVisual,
    )

    if isinstance(visual, ImageVisual):
        if visual.color_scale_id is None or visual.image.ndim != 2:
            raise ValueError("inspection requires a linked scalar image")
        if (
            not isinstance(index, tuple)
            or len(index) != 2
            or any(type(i) is not int or i < 0 for i in index)
        ):
            raise ValueError("image index must be a nonnegative (row, column) pair")
        if index[0] >= visual.image.shape[0] or index[1] >= visual.image.shape[1]:
            raise ValueError("image source address outside image")
        scale = resolve_color_scale(color_scales, visual.color_scale_id)
        return scalar_query_payload(
            scale,
            map_scalar_value(
                float(visual.image[index]),
                scale,
                valid=True if visual.valid is None else bool(visual.valid[index]),
                invalid_reason=None
                if visual.invalid_reasons is None
                else ScalarInvalidReason(int(visual.invalid_reasons[index])),
            ),
            visual_id=visual.id,
            item_kind="texel",
            color_slot="image",
            texel=index,
            scene_revision=scene_revision,
            force_v2=image_requires_color_plan(visual),
        )
    if type(index) is not int or index < 0:
        raise ValueError("source index must be a nonnegative integer")
    encoding = getattr(visual, "color_encoding", None)
    if isinstance(visual, MarkerVisual):
        encoding = visual.fill_color_encoding
    elif isinstance(visual, MeshVisual):
        encoding = visual.face_color_encoding
    if encoding is None or not isinstance(
        visual, (PathVisual, PointVisual, MarkerVisual, MeshVisual, PrimitiveVisual)
    ):
        raise ValueError("visual has no inspectable scalar encoding")
    scale = resolve_color_scale(color_scales, encoding.color_scale_id)
    kwargs: _FaceFields = {}
    source_index = index
    item_id = index
    item_kind = "path" if isinstance(visual, PathVisual) else "item"
    if isinstance(visual, PrimitiveVisual):
        if visual.topology is not PrimitiveTopology.TRIANGLE_LIST:
            raise ValueError("inspection requires flat triangle-list geometry")
        triangles = visual.resolved_vertex_indices().reshape(-1, 3)
        if index >= len(triangles):
            raise ValueError("triangle source address outside geometry")
        triple = encoding.values[triangles[index]]
        source_index = int(triangles[index, 0])
        if encoding.valid is not None and not np.all(
            encoding.valid[triangles[index]] == encoding.valid[source_index]
        ):
            raise ValueError("flat triangle validity must agree across its vertices")
        if encoding.invalid_reasons is not None and not np.all(
            encoding.invalid_reasons[triangles[index]] == encoding.invalid_reasons[source_index]
        ):
            raise ValueError("flat triangle invalid reasons must agree across vertices")
        if not np.all(triple == triple[0]):
            raise ValueError("triangle source inspection cannot invent an interpolated field value")
        source = float(triple[0])
        item_kind = "triangle"
        kwargs["face_index"] = index
        if encoding.source_cell_ids is not None:
            item_id = int(encoding.source_cell_ids[index])
            item_kind = "cell"
        if encoding.bands_id is not None:
            if bands is None or encoding.bands_id not in bands:
                raise ValueError("missing contour bands for inspection")
            if bands[encoding.bands_id].id != encoding.bands_id or index >= len(
                encoding.band_ordinals
            ):
                raise ValueError("inconsistent contour resource or triangle ordinals")
            ordinal = int(encoding.band_ordinals[index])
            representative = bands[encoding.bands_id].representative(ordinal)
            if source != float(np.asarray(representative, dtype=encoding.values.dtype)):
                raise ValueError("triangle does not repeat its contour representative")
            source = representative
            kwargs["bands_id"] = encoding.bands_id
            kwargs["band_ordinal"] = ordinal
            kwargs["representative_value"] = representative
    else:
        if index >= len(encoding.values):
            raise ValueError("source address outside scalar encoding")
        source = float(encoding.values[index])
        if isinstance(visual, MeshVisual):
            item_kind = "face"
            kwargs["face_index"] = index
    return scalar_query_payload(
        scale,
        map_scalar_value(
            source,
            scale,
            alpha=encoding.alpha,
            valid=True if encoding.valid is None else bool(encoding.valid[source_index]),
            invalid_reason=None
            if encoding.invalid_reasons is None
            else ScalarInvalidReason(int(encoding.invalid_reasons[source_index])),
        ),
        visual_id=visual.id,
        item_kind=item_kind,
        color_slot=encoding.slot,
        item_id=item_id,
        scene_revision=scene_revision,
        force_v2=encoding_requires_color_plan(encoding),
        **kwargs,
    )


def encoding_requires_color_plan(encoding: ScalarColorEncoding | None) -> bool:
    return encoding is not None and (
        encoding.bands_id is not None
        or encoding.valid is not None
        or encoding.invalid_reasons is not None
        or encoding.source_cell_ids is not None
    )


def image_requires_color_plan(image: ImageVisual) -> bool:
    return image.valid is not None or image.invalid_reasons is not None


def guide_requires_color_plan(guide: ColorbarGuide) -> bool:
    from .color import (
        ColorbarBody,
        ColorbarSpacing,
        ColorbarAxisTransform,
        GuideEnds,
        ColorbarGuideStyle,
    )

    return (
        guide.body != ColorbarBody()
        or guide.spacing is not ColorbarSpacing.UNIFORM
        or guide.axis_transform is not ColorbarAxisTransform.LINEAR
        or guide.inverted
        or guide.ends != GuideEnds()
        or guide.anchor_fraction != 0.5
        or not guide.auto_ticks
        or guide.tick_label_markups is not None
        or bool(guide.minor_ticks)
        or guide.minor_tick_labels is not None
        or guide.minor_tick_label_markups is not None
        or any(
            getattr(guide.style, name) != getattr(ColorbarGuideStyle(), name)
            for name in ("minor_tick_length_px", "minor_tick_width_px", "minor_tick_label_size_px")
        )
    )


def _map_log_values(
    array: npt.NDArray[np.float64], scale: ColorScale, *, alpha: float
) -> npt.NDArray[np.float64]:
    norm = scale.normalize
    assert isinstance(norm, LogNormalize)
    safe = np.where(array > 0, array, norm.vmin)
    raw = (np.log10(safe) - np.log10(norm.vmin)) / (np.log10(norm.vmax) - np.log10(norm.vmin))
    raw = np.where(array == norm.vmin, 0.0, np.where(array == norm.vmax, 1.0, raw))
    lut = palette_lut(scale)
    indices = np.minimum(len(lut) - 1, np.floor(np.clip(raw, 0, 1) * len(lut))).astype(np.intp)
    rgba = lut[indices].astype(np.float64)
    if not norm.clip:
        rgba = np.where(
            (array < norm.vmin)[..., None],
            scale.extremes.under if scale.extremes.under is not None else lut[0],
            rgba,
        )
        rgba = np.where(
            (array > norm.vmax)[..., None],
            scale.extremes.over if scale.extremes.over is not None else lut[-1],
            rgba,
        )
        rgba = np.where((array <= 0)[..., None], scale.extremes.bad or (0, 0, 0, 0), rgba)
    rgba /= 255
    rgba[..., 3] *= alpha
    return rgba


def _symlog_forward(
    norm: SymLogNormalize, values: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Signed log coordinate before rescaling to the domain, in Matplotlib's order."""
    linear = norm.linscale / (1.0 - 1.0 / norm.base)
    log_base = np.log(norm.base)
    magnitude = np.abs(values)
    inside = magnitude <= norm.linthresh
    logs = np.log(np.where(inside, norm.linthresh, magnitude)) / log_base
    outer = np.sign(values) * norm.linthresh * (linear - np.log(norm.linthresh) / log_base + logs)
    return np.where(inside, values * linear, outer)


def transformed_coordinates(
    norm: TransformedNormalize, values: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Unclipped normalized coordinates; in-domain values stay within [0, 1].

    Exterior values continue each formula. Overflow is left nonfinite for the caller.
    """
    array = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if isinstance(norm, PowerNormalize):
            raw = (array - norm.vmin) / (norm.vmax - norm.vmin)
            raw = np.where(raw > 0, np.power(np.maximum(raw, 0.0), norm.gamma), raw)
        elif isinstance(norm, SymLogNormalize):
            low, high = _symlog_forward(norm, np.array([norm.vmin, norm.vmax], dtype=np.float64))
            raw = (_symlog_forward(norm, array) - low) / (high - low)
        else:
            raw = np.interp(array, [norm.vmin, norm.vcenter, norm.vmax], [0.0, 0.5, 1.0])
            below = 0.5 * (array - norm.vmin) / (norm.vcenter - norm.vmin)
            above = 1.0 + 0.5 * (array - norm.vmax) / (norm.vmax - norm.vcenter)
            raw = np.where(array < norm.vmin, below, np.where(array > norm.vmax, above, raw))
    inside = (array >= norm.vmin) & (array <= norm.vmax)
    return np.where(inside, np.clip(raw, 0.0, 1.0), raw)


def _transformed_inverse(
    norm: TransformedNormalize, t: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Data values of coordinates already checked to lie in [0, 1]."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if isinstance(norm, PowerNormalize):
            result = np.power(t, 1.0 / norm.gamma) * (norm.vmax - norm.vmin) + norm.vmin
        elif isinstance(norm, SymLogNormalize):
            low, high = _symlog_forward(norm, np.array([norm.vmin, norm.vmax], dtype=np.float64))
            rescaled = t * (high - low) + low
            linear = norm.linscale / (1.0 - 1.0 / norm.base)
            magnitude = np.abs(rescaled)
            inside = magnitude <= norm.linthresh * linear
            exponent = np.where(inside, 0.0, magnitude / norm.linthresh - linear)
            outer = np.sign(rescaled) * norm.linthresh * np.exp(exponent * np.log(norm.base))
            result = np.where(inside, rescaled / linear, outer)
        else:
            result = np.interp(t, [0.0, 0.5, 1.0], [norm.vmin, norm.vcenter, norm.vmax])
    # Interior rounding must not place a reading outside the declared domain.
    return np.clip(result, norm.vmin, norm.vmax)


def inverse_normalize(scale: ColorScale, coordinates: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Invert ordinary continuous row coordinates, snapping the exact endpoints."""
    norm = scale.normalize
    if isinstance(norm, BoundaryNormalize):
        raise ValueError("indexed bins have no continuous inverse")
    t = np.asarray(coordinates, dtype=np.float64)
    if not np.isfinite(t).all() or np.any(t < 0) or np.any(t > 1):
        raise ValueError("normalized coordinates must be finite and inside [0,1]")
    if isinstance(norm, LogNormalize):
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.power(
                10.0, np.log10(norm.vmin) + t * (np.log10(norm.vmax) - np.log10(norm.vmin))
            )
    elif isinstance(norm, TransformedNormalize):
        result = _transformed_inverse(norm, t)
    else:
        result = norm.vmin + t * (norm.vmax - norm.vmin)
    result = np.where(t == 0, norm.vmin, np.where(t == 1, norm.vmax, result))
    if not np.isfinite(result).all():
        raise ValueError("inverse normalization is not representable in binary64")
    return result
