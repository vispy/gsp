"""Stock Agg reference rectangles; no claim of native antialiasing parity."""

from __future__ import annotations

import math

import numpy as np
from gsp.protocol import PathCoverage, PathVisual
from gsp.protocol.path_paint import validate_path_paint
from matplotlib.axes import Axes
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from .guides import _px_to_points


def render_path_rectangles(axes: Axes, visual: PathVisual) -> tuple[PathPatch, ...]:
    """Paint one explicitly closed stock patch per independent operation."""
    if type(visual) is not PathVisual or visual.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE:
        raise ValueError("path rectangle reference requires explicit rectangle coverage")
    validate_path_paint(visual)
    if axes.name != "rectilinear" or axes.get_xscale() != "linear" or axes.get_yscale() != "linear":
        raise ValueError("path rectangle reference requires linear Cartesian axes")
    widths = [
        float(_px_to_points(axes, float(width)))
        for width in np.broadcast_to(visual.widths, (len(visual.paint_operations),))
    ]
    if any(not math.isfinite(width) or width <= 0 for width in widths):
        raise ValueError("path rectangle widths require finite positive points")
    colors = visual.colors
    if colors is None:
        raise ValueError("path rectangle reference requires direct colors")
    patches: list[PathPatch] = []
    try:
        for index, _operation in enumerate(visual.paint_operations):
            patch = PathPatch(
                Path(
                    visual.positions[index * 5 : index * 5 + 5],
                    [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
                ),
                facecolor="none",
                edgecolor=colors[index].astype(np.float64) / 255.0,
                linewidth=widths[index],
                capstyle="butt",
                joinstyle="miter",
            )
            patch.set_gid(visual.id)
            patches.append(patch)
            axes.add_patch(patch)
    except Exception:
        for patch in patches:
            if patch.axes is axes:
                patch.remove()
        raise
    return tuple(patches)
