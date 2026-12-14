"""Stock source-quad reference artists; no native depth or projection qualification."""

from __future__ import annotations

import math

import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from gsp.protocol import ResolvedCanvas, StrokeJoin, SurfaceQuadVisual


def render_surface_quad_visual(axes: Axes3D, visual: SurfaceQuadVisual) -> Poly3DCollection:
    """Add original rings without private triangulation, extra shading or autoscale.

    This is a painter-sorted stock Matplotlib reference. Its AA, self-depth and
    miter clipping differ from the native compound paint, reported on the artist.
    """
    if not isinstance(axes, Axes3D) or type(visual) is not SurfaceQuadVisual:
        raise TypeError("surface quad reference requires Axes3D and SurfaceQuadVisual")
    dpi = float(axes.figure.dpi)
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("surface quad reference requires finite positive current DPI")
    resolved = getattr(axes.figure, "_gsp_resolved_canvas", None)
    scale = resolved.framebuffer_per_canvas_px if isinstance(resolved, ResolvedCanvas) else 1.0
    widths = visual.widths_px * (scale * 72.0 / dpi)
    if not np.all(np.isfinite(widths)) or np.any((visual.widths_px > 0) & (widths <= 0)):
        raise ValueError("surface quad reference widths exceed finite point representation")
    edges = visual.edge_rgba8.astype(np.float64) / 255.0
    edges[visual.widths_px == 0, 3] = 0
    widths = np.where(edges[:, 3] == 0, 0.0, widths)
    collection = Poly3DCollection(
        visual.positions,
        closed=True,
        facecolors=visual.fill_rgba8.astype(np.float64) / 255.0,
        edgecolors=edges,
        linewidths=widths,
        shade=False,
        zsort="average",
    )
    collection.set_joinstyle(visual.join.value)
    collection.set_zorder(visual.order)
    collection.set_gid(visual.id)
    adaptations = ("matplotlib_surface_quad_painter_depth", "matplotlib_surface_quad_antialiasing")
    if visual.join is StrokeJoin.MITER:
        adaptations += ("matplotlib_surface_quad_stock_miter_limit",)
    collection._gsp_surface_quad_reference_adaptations = adaptations
    collection._gsp_surface_quad_polygon_ids = visual.polygon_ids
    collection._gsp_surface_quad_revision = visual.revision
    try:
        axes.add_collection3d(collection, autolim=False)
    except Exception:
        if collection.axes is axes:
            collection.remove()
        raise
    return collection
