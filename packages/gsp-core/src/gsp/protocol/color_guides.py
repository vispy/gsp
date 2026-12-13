"""Backend-independent flat guide cells and data-coordinate reference mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .color import (
    BoundaryNormalize,
    ColorbarAxisTransform,
    ColorbarBodyKind,
    ColorbarGuide,
    ColorbarSpacing,
    ColorScale,
    ContourBands,
)
from .color_mapping import map_scalar_values, palette_lut
from .ownership import freeze_array_fields


@dataclass(frozen=True, slots=True)
class ColorGuidePlan:
    """Immutable canonical fractions; inversion is applied once by the consumer."""

    edges: npt.NDArray[np.float64]
    colors: npt.NDArray[np.uint8]
    ticks: npt.NDArray[np.float64]
    positions: npt.NDArray[np.float64]
    labels: tuple[str, ...]
    markup: npt.NDArray[np.uint8]
    minor_positions: npt.NDArray[np.float64]
    low_fraction: float = 0
    high_fraction: float = 0
    low_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    high_color: tuple[int, int, int, int] = (255, 255, 255, 255)
    rectangular: bool = False
    inverted: bool = False

    def __post_init__(self) -> None:
        freeze_array_fields(self)


def _body_edges(
    scale: ColorScale, guide: ColorbarGuide, bands: ContourBands | None
) -> npt.NDArray[np.float64]:
    if guide.color_scale_id != scale.id:
        raise ValueError("guide and scale identities differ")
    kind = guide.body.kind
    if kind is ColorbarBodyKind.BANDS:
        if bands is None or bands.id != guide.body.bands_id:
            raise ValueError("guide requires its exact contour bands resource")
        return np.asarray(bands.edges, dtype=np.float64)
    if bands is not None:
        raise ValueError("bands supplied for a non-contour guide")
    if kind is ColorbarBodyKind.BINS:
        if not isinstance(scale.normalize, BoundaryNormalize):
            raise ValueError("bin guide requires BoundaryNormalize")
        return np.asarray(scale.normalize.edges, dtype=np.float64)
    if isinstance(scale.normalize, BoundaryNormalize):
        raise ValueError("boundary normalization requires an explicit bin or band guide body")
    return np.linspace(scale.normalize.vmin, scale.normalize.vmax, len(palette_lut(scale)) + 1)


def guide_fraction(
    scale: ColorScale,
    guide: ColorbarGuide,
    values: npt.ArrayLike,
    *,
    bands: ContourBands | None = None,
    apply_inversion: bool = True,
) -> npt.NDArray[np.float64]:
    """Map body data positions; ticks outside the body are explicit errors."""
    edges = _body_edges(scale, guide, bands)
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < edges[0]) or np.any(values > edges[-1]):
        raise ValueError("guide coordinates must be finite and inside the body")
    if guide.axis_transform is ColorbarAxisTransform.LOG:
        if edges[0] <= 0:
            raise ValueError("log guide requires positive body bounds")
        transformed, points = np.log10(edges), np.log10(values)
    else:
        transformed, points = edges, values
    if not np.isfinite(transformed).all() or np.any(np.diff(transformed) <= 0):
        raise ValueError("guide transform collapses adjacent boundaries")
    if (
        guide.body.kind is not ColorbarBodyKind.CONTINUOUS
        and guide.spacing is ColorbarSpacing.UNIFORM
    ):
        result = np.interp(points, transformed, np.linspace(0, 1, len(edges)))
    else:
        result = (points - transformed[0]) / (transformed[-1] - transformed[0])
    return 1 - result if guide.inverted and apply_inversion else np.asarray(result)


def guide_plan(
    scale: ColorScale, guide: ColorbarGuide, *, bands: ContourBands | None = None
) -> ColorGuidePlan:
    """Resolve flat body cells and deterministic major labels without a backend."""
    body_edges = _body_edges(scale, guide, bands)
    if guide.body.kind is ColorbarBodyKind.BINS:
        colors = palette_lut(scale)[scale.normalize.indices]
    elif guide.body.kind is ColorbarBodyKind.BANDS:
        assert bands is not None
        colors = np.rint(map_scalar_values(bands.representatives, scale) * 255).astype(np.uint8)
    else:
        colors = palette_lut(scale)
    if guide.ticks:
        ticks = np.asarray(guide.ticks, dtype=np.float64)
    elif guide.body.kind is ColorbarBodyKind.CONTINUOUS:
        if guide.axis_transform is ColorbarAxisTransform.LOG:
            if body_edges[0] <= 0:
                raise ValueError("log guide requires positive body bounds")
            ticks = np.geomspace(body_edges[0], body_edges[-1], 5)
        else:
            ticks = np.linspace(body_edges[0], body_edges[-1], 5)
    else:
        ticks = body_edges[
            np.unique(np.linspace(0, len(body_edges) - 1, min(11, len(body_edges))).astype(np.intp))
        ]
    labels = (
        guide.tick_labels
        if guide.tick_labels is not None
        else tuple(format(float(value), ".6g") for value in ticks)
    )
    if len(labels) != len(ticks):
        raise ValueError("explicit tick labels require matching resolved ticks")
    lut = palette_lut(scale)
    return ColorGuidePlan(
        edges=guide_fraction(scale, guide, body_edges, bands=bands, apply_inversion=False),
        colors=colors,
        ticks=ticks,
        positions=guide_fraction(scale, guide, ticks, bands=bands, apply_inversion=False),
        labels=labels,
        markup=np.zeros(len(ticks), dtype=np.uint8),
        minor_positions=np.empty(0, dtype=np.float64),
        low_color=tuple(
            scale.extremes.under if scale.extremes.under is not None else map(int, lut[0])
        ),
        high_color=tuple(
            scale.extremes.over if scale.extremes.over is not None else map(int, lut[-1])
        ),
        inverted=guide.inverted,
    )
