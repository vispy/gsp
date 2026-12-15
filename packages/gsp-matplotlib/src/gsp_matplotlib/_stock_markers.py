"""Agg reference for immutable, ordered stock marker batches."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from gsp.protocol import StockMarkerBatchV1, StockMarkerProfile
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import IdentityTransform
from numpy.typing import NDArray

from .guides import _px_to_points


def _rows(colors: NDArray[np.uint8] | None) -> NDArray[np.float64] | None:
    return None if colors is None else colors.astype(np.float64) / 255.0


def _runs(
    sizes: NDArray[np.float64],
    faces: NDArray[np.float64] | NDArray[np.uint8] | None,
    edges: NDArray[np.float64] | NDArray[np.uint8] | None,
) -> Iterator[tuple[np.intp, np.intp]]:
    """Only collapse successive equal styles, preserving source-over order."""
    changed = sizes[1:] != sizes[:-1]
    for channel in (faces, edges):
        if channel is not None:
            changed |= np.any(channel[1:] != channel[:-1], axis=1)
    cuts = np.r_[0, np.flatnonzero(changed) + 1, len(sizes)]
    return zip(cuts[:-1], cuts[1:], strict=True)


# Bound individual Matplotlib artist objects independently of protocol row limits.
_MAX_STOCK_ARTISTS = 256


def preflight_stock_artists(visuals: Iterable[object]) -> None:
    count = 0
    for v in visuals:
        if type(v) is not StockMarkerBatchV1:
            continue
        if v.style.profile in (StockMarkerProfile.DISC, StockMarkerProfile.TRIANGLE_ROUND):
            count += 1
        else:
            count += sum(1 for _ in _runs(v.nominal_sizes_px, v.face_rgba8, v.edge_rgba8))
        if count > _MAX_STOCK_ARTISTS:
            raise ValueError("stock marker artist run budget exceeded")


def render_stock_markers(
    axes: Axes, visual: StockMarkerBatchV1
) -> tuple[PathCollection | Line2D, ...]:
    """Paint the offset-relative paths at their nominal diameter plus centered edge."""
    if type(visual) is not StockMarkerBatchV1:
        raise TypeError("expected StockMarkerBatchV1")
    if axes.name != "rectilinear" or axes.get_xscale() != "linear" or axes.get_yscale() != "linear":
        raise ValueError("stock markers require linear Cartesian axes")
    preflight_stock_artists((visual,))
    style = visual.style
    scale = _px_to_points(axes, 1.0)
    width = scale * style.stroke_width_px
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sizes = visual.nominal_sizes_px * scale
        areas = np.square(sizes)
    if (
        not np.all(np.isfinite(areas) & (areas > 0))
        or not np.isfinite(width)
        or (style.stroke_width_px > 0 and width <= 0)
    ):
        raise ValueError("stock marker size or width cannot be represented in points")
    faces = _rows(visual.face_rgba8)
    edges = _rows(visual.edge_rgba8)
    key = {StockMarkerProfile.DISC: "o", StockMarkerProfile.OPEN_PLUS: "+"}.get(
        style.profile, "^<v>"[style.quarter_turns]
    )
    artists: list[PathCollection | Line2D] = []
    try:
        if style.profile in (StockMarkerProfile.DISC, StockMarkerProfile.TRIANGLE_ROUND):
            if faces is None:
                raise ValueError("face must be absent exactly for open-plus")
            marker = MarkerStyle(key)
            path = marker.get_path().transformed(marker.get_transform())
            uniform = next(_runs(sizes, faces, edges))[1] == len(sizes)
            keep = slice(1) if uniform else slice(None)
            collection = PathCollection(
                [path],
                sizes=areas[keep],
                offsets=visual.positions,
                offset_transform=axes.transData,
                facecolors=faces[keep],
                edgecolors="none" if edges is None else edges[keep],
                linewidths=width,
                joinstyle="round",
                antialiaseds=True,
            )
            collection.set_transform(IdentityTransform())
            collection.set_gid(visual.id)
            artists.append(collection)
            axes.add_collection(collection, autolim=False)
        else:
            for index, end in _runs(sizes, faces, edges):
                points = visual.positions[index:end]
                line = Line2D(
                    points[:, 0],
                    points[:, 1],
                    linestyle="none",
                    marker=key,
                    markersize=sizes[index],
                    markeredgewidth=width,
                    markerfacecolor="none" if faces is None else tuple(faces[index]),
                    markeredgecolor="none" if edges is None else tuple(edges[index]),
                    antialiased=True,
                    transform=axes.transData,
                )
                line.set_gid(visual.id)
                artists.append(line)
                axes.add_artist(line)
    except Exception:
        for artist in artists:
            if artist.axes is axes:
                artist.remove()
        raise
    return tuple(artists)
