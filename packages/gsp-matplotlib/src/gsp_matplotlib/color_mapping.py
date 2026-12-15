"""Reference scalar color mapping utilities for the Matplotlib backend."""

from __future__ import annotations

import matplotlib
import numpy as np

from gsp.protocol import ColorScale
from gsp.protocol.color_mapping import (
    ScalarColorResult,
    canonical_lut,
    map_scalar_value,
    map_scalar_values,
    palette_lut,
    palette_id,
    resolve_color_scale,
)


UnitRGBA = tuple[float, float, float, float]


def unit_rgba(row: tuple[int, int, int, int]) -> UnitRGBA:
    """Convert one RGBA8 row to unit floats (same IEEE division as array / 255)."""
    r, g, b, a = row
    return (r / 255.0, g / 255.0, b / 255.0, a / 255.0)


def listed_with_extremes(
    colors: matplotlib.colors.ListedColormap,
    *,
    under: UnitRGBA | None = None,
    over: UnitRGBA | None = None,
    bad: UnitRGBA | None = None,
) -> matplotlib.colors.ListedColormap:
    """Return ``colors.with_extremes`` keeping the concrete listed table type."""
    extended = colors.with_extremes(under=under, over=over, bad=bad)
    if not isinstance(extended, matplotlib.colors.ListedColormap):
        raise TypeError("Matplotlib changed ListedColormap.with_extremes")
    return extended


def listed_colormap_for_scale(scale: ColorScale) -> matplotlib.colors.ListedColormap:
    """Make an owned table with the scale's resolved special colors."""
    lut = palette_lut(scale).astype(np.float64) / 255.0
    colors = matplotlib.colors.ListedColormap(lut, name=f"gsp-{palette_id(scale)}")
    extremes = scale.extremes
    if extremes.under is None and extremes.over is None and extremes.bad is None:
        return colors
    return listed_with_extremes(
        colors,
        under=None if extremes.under is None else unit_rgba(extremes.under),
        over=None if extremes.over is None else unit_rgba(extremes.over),
        bad=None if extremes.bad is None else unit_rgba(extremes.bad),
    )


__all__ = [
    "ScalarColorResult",
    "canonical_lut",
    "listed_colormap_for_scale",
    "map_scalar_value",
    "map_scalar_values",
    "resolve_color_scale",
]
