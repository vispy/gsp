"""Stock source-quad reference artists; no native depth or projection qualification."""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from numpy.typing import NDArray
from gsp.protocol import (
    PerspectiveProjection3D,
    View3D,
    project_view3d_data_point,
    ResolvedCanvas,
    StrokeJoin,
    SurfaceQuadVisual,
)

# Dynamic third-party boundary: mpl_toolkits.mplot3d ships no type information.
# Axes3D subclasses Axes and Poly3DCollection subclasses PolyCollection.
_mplot3d: Any = importlib.import_module("mpl_toolkits.mplot3d")
_art3d: Any = importlib.import_module("mpl_toolkits.mplot3d.art3d")
Poly3DCollection = _art3d.Poly3DCollection


def render_surface_quad_visual(axes: Axes, visual: SurfaceQuadVisual) -> PolyCollection:
    """Add original rings without private triangulation, extra shading or autoscale.

    This is a painter-sorted stock Matplotlib reference. Its AA, self-depth and
    miter clipping differ from the native compound paint, reported on the artist.
    Returns the ``Poly3DCollection`` added to the ``Axes3D``.
    """
    if not isinstance(axes, _mplot3d.Axes3D) or type(visual) is not SurfaceQuadVisual:
        raise TypeError("surface quad reference requires Axes3D and SurfaceQuadVisual")
    widths, edges = _ring_style(axes, visual)
    collection: PolyCollection = Poly3DCollection(
        visual.positions,
        closed=True,
        facecolors=visual.fill_rgba8.astype(np.float64) / 255.0,
        edgecolors=edges,
        linewidths=widths,
        shade=False,
        zsort="average",
    )
    _annotate(collection, visual)
    setattr(collection, "_gsp_surface_quad_polygon_ids", visual.polygon_ids)
    setattr(collection, "_gsp_surface_quad_revision", visual.revision)
    try:
        getattr(axes, "add_collection3d")(collection, autolim=False)
    except Exception:
        if collection.axes is axes:
            collection.remove()
        raise
    return collection


def _ring_style(
    axes: Axes, visual: SurfaceQuadVisual
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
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
    return widths, edges


def _annotate(collection: PolyCollection, visual: SurfaceQuadVisual) -> None:
    collection.set_joinstyle(visual.join.value)
    collection.set_zorder(visual.order)
    collection.set_gid(visual.id)
    adaptations: tuple[str, ...] = (
        "matplotlib_surface_quad_painter_depth",
        "matplotlib_surface_quad_antialiasing",
    )
    if visual.join is StrokeJoin.MITER:
        adaptations += ("matplotlib_surface_quad_stock_miter_limit",)
    setattr(collection, "_gsp_surface_quad_reference_adaptations", adaptations)


def render_projected_surface_quad_visual(
    axes: Axes, visual: SurfaceQuadVisual, *, view3d: View3D
) -> PolyCollection:
    """Draw complete projected rings in stable painter order on the resolved plot."""
    from .protocol_renderer import _axes_pixel_aspect_ratio
    from .transforms import plot_ndc_to_axes_fraction

    if (
        not isinstance(axes, Axes)
        or isinstance(axes, _mplot3d.Axes3D)
        or type(view3d) is not View3D
        or type(visual) is not SurfaceQuadVisual
    ):
        raise TypeError("projected surface quad requires 2D Axes, SurfaceQuadVisual and View3D")
    aspect = _axes_pixel_aspect_ratio(axes)
    widths, edges = _ring_style(axes, visual)
    eye = np.asarray(view3d.camera.eye)
    forward = np.asarray(view3d.camera.basis().forward)
    near, far = view3d.projection.near_far
    perspective = isinstance(view3d.projection, PerspectiveProjection3D)
    rows = []
    for i, face in enumerate(visual.positions):
        world = (
            face
            if view3d.data_box is None
            else np.asarray([view3d.data_box.data_to_world(tuple(v)) for v in face])
        )
        depths = (world - eye) @ forward
        if not np.all(np.isfinite(depths)):
            raise ValueError("surface quad has nonfinite camera coordinates")
        if perspective and min(depths) <= 0 < max(depths):
            raise ValueError("surface quad crosses perspective camera")
        if max(depths) < near or min(depths) > far or (perspective and max(depths) <= 0):
            continue
        if min(depths) < near or max(depths) > far:
            raise ValueError("surface quad crosses near or far plane")
        ndc = np.asarray(
            [project_view3d_data_point(view3d, tuple(v), aspect_ratio=aspect) for v in face]
        )
        if not np.isfinite(ndc).all():
            raise ValueError("surface quad projection is not finite")
        rows.append((float(np.mean(ndc[:, 2])), i, plot_ndc_to_axes_fraction(ndc[:, :2])))
    rows.sort(key=lambda row: -row[0])
    order = np.array([row[1] for row in rows], dtype=np.intp)
    artist = PolyCollection(
        [row[2] for row in rows],
        closed=True,
        transform=axes.transAxes,
        facecolors=visual.fill_rgba8[order].astype(np.float64) / 255.0,
        edgecolors=edges[order],
        linewidths=widths[order],
        clip_on=True,
    )
    _annotate(artist, visual)
    setattr(artist, "_gsp_surface_quad_polygon_ids", tuple(visual.polygon_ids[i] for i in order))
    setattr(artist, "_gsp_item_indices", tuple(map(int, order)))
    setattr(artist, "_gsp_surface_quad_revision", visual.revision)
    try:
        axes.add_collection(artist, autolim=False)
    except Exception:
        if artist.axes is axes:
            artist.remove()
        raise
    return artist
