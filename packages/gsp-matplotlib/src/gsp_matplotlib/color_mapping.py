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


def listed_colormap_for_scale(scale: ColorScale) -> matplotlib.colors.ListedColormap:
    """Make an owned table with the scale's resolved special colors."""
    lut = palette_lut(scale).astype(np.float64) / 255.0
    colors = matplotlib.colors.ListedColormap(lut, name=f"gsp-{palette_id(scale)}")
    specials = {
        name: np.asarray(row, dtype=np.float64) / 255.0
        for name in ("under", "over", "bad")
        if (row := getattr(scale.extremes, name)) is not None
    }
    return colors.with_extremes(**specials) if specials else colors


__all__ = [
    "ScalarColorResult",
    "canonical_lut",
    "listed_colormap_for_scale",
    "map_scalar_value",
    "map_scalar_values",
    "resolve_color_scale",
]
