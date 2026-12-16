"""Data-anchored screen-space triangles (``primitivevisual.pixel_offset.v1``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import PrimitiveVisual
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Transform

from .guides import _px_to_points
from .protocol_renderer import _rgba_for_matplotlib, _seam_free_triangle_paths


def render_marker_mesh(
    axes: Axes,
    visual: PrimitiveVisual,
    anchors: npt.NDArray[np.float64],
    anchor_transform: Transform,
) -> PathCollection:
    """Paint pixel triangles at resolved anchors; only the anchors follow the view."""
    if visual.offsets_px is None or visual.colors is None:
        raise ValueError("a marker mesh requires offsets_px and direct colors")
    triangles = np.asarray(visual.offsets_px, dtype=np.float64).reshape(-1, 3, 2)
    triangles = triangles * _px_to_points(axes, 1.0)
    anchors = anchors[::3]
    colors = np.broadcast_to(_rgba_for_matplotlib(visual.colors), (len(visual.positions), 4))[::3]
    paths, sources = _paths(triangles, anchors, colors)
    figure = axes.get_figure(root=True)
    assert figure is not None
    collection = PathCollection(
        paths,
        facecolors=colors[sources],
        edgecolors="none",
        linewidths=0.0,
        antialiaseds=False,  # As for other triangle fills: shared edges must not seam.
        offsets=anchors[sources],
        offset_transform=anchor_transform,
    )
    # Points to display pixels at the figure's current DPI.
    collection.set_transform(Affine2D().scale(1.0 / 72.0) + figure.dpi_scale_trans)
    collection.set_gid(visual.id)
    axes.add_collection(collection, autolim=False)
    return collection


def _paths(
    triangles: npt.NDArray[np.float64],
    anchors: npt.NDArray[np.float64],
    colors: npt.NDArray[Any],
) -> tuple[list[Path], list[int]]:
    """Return paths in paint order, each with the triangle giving its anchor and color.

    Agg blends the shared edges of translucent triangles twice, so consecutive triangles of
    one anchor and translucent color become their outline where that is exact.
    """
    changed = np.any(anchors[1:] != anchors[:-1], axis=1)
    changed |= np.any(colors[1:] != colors[:-1], axis=1)
    bounds = [0, *(np.flatnonzero(changed) + 1).tolist(), len(triangles)]
    outlines: dict[bytes, list[Path] | None] = {}  # Markers usually repeat a few shapes.
    paths: list[Path] = []
    sources: list[int] = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        run = triangles[start:stop]
        outline = None
        if stop - start > 1 and 0.0 < colors[start, 3] < 1.0:
            key = run.tobytes()
            if key not in outlines:
                merged = _seam_free_triangle_paths(run)
                outlines[key] = (
                    None
                    if merged is None
                    else [Path(vertices, codes) for vertices, codes in zip(*merged, strict=True)]
                )
            outline = outlines[key]
        if outline is None:
            paths.extend(Path(triangle) for triangle in run)
            sources.extend(range(start, stop))
        else:
            paths.extend(outline)
            sources.extend([start] * len(outline))
    return paths, sources
