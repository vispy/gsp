"""Render normalized vector markers using Matplotlib's own path primitives."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
from gsp.protocol import MarkerSymbol
from matplotlib.collections import PathCollection
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, IdentityTransform


def _outline(symbol: MarkerSymbol) -> Path:
    if symbol.kind == "disc":
        return Path.circle(radius=0.5)
    if symbol.kind == "path":
        return Path(symbol.vertices, symbol.codes)
    if symbol.kind == "spokes":
        return Path(symbol.vertices, [Path.MOVETO, Path.LINETO] * (len(symbol.vertices) // 2))
    if symbol.kind in ("polyline", "open_polygon"):
        return Path(symbol.vertices)
    return Path((*symbol.vertices, symbol.vertices[0]), closed=True)


def draw_symbols(
    axes: Any,
    visual_id: str,
    symbol: MarkerSymbol,
    positions: np.ndarray,
    transform: Any,
    areas: np.ndarray,
    angles: np.ndarray,
    colors: np.ndarray,
    edge: np.ndarray,
    width: float,
) -> tuple[PathCollection, ...]:
    """Preserve item paint order, including both halves of a split disc."""
    path = _outline(symbol)
    halves = None
    if symbol.split in ("left", "right", "top", "bottom"):
        marker = MarkerStyle(
            "o", fillstyle=cast(Literal["left", "right", "top", "bottom"], symbol.split)
        )
        alternate = marker.get_alt_path()
        assert alternate is not None
        halves = (
            marker.get_path().transformed(marker.get_transform()),
            alternate.transformed(marker.get_alt_transform()),
        )
    # PathCollection cycles paths independently of offsets. Reuse a single
    # rotated template for a constant angle and interleave halves per item.
    templates = halves or (path,)
    count = len(templates)
    unique, index = np.unique(angles, return_inverse=True)
    rotated = [
        tuple(shape.transformed(Affine2D().rotate(float(angle))) for shape in templates)
        for angle in unique
    ]
    paths = (
        list(rotated[0])
        if len(unique) == 1
        else [shape for i in index for shape in rotated[int(i)]]
    )
    stroke = colors if symbol.edge_matches_face else np.asarray(edge).reshape(1, 4)
    faces = colors
    if halves is not None:
        faces = np.repeat(colors, count, axis=0)
        faces[1::2] = np.asarray(symbol.alternate_rgba) / 255.0
        stroke = np.repeat(stroke, count, axis=0)
        areas = np.repeat(areas, count)
        positions = np.repeat(positions, count, axis=0)
    art = PathCollection(
        paths,
        sizes=areas,
        offsets=positions,
        offset_transform=transform,
        facecolors="none" if symbol.kind in ("polyline", "spokes") else faces,
        edgecolors=stroke,
        linewidths=width,
        capstyle=symbol.cap,
        joinstyle=symbol.join,
    )
    art.set_gid(visual_id)
    art.set_transform(IdentityTransform())
    axes.add_collection(art)
    return (art,)
