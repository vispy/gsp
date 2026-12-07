"""Conservative panel-wide painter scheduling for projected protocol geometry.

Preparation uses the ordinary renderers exactly once. Their prepared collections
are split only at painter-order boundaries, retaining transforms and logical sizes.
This is representative-depth ordering, with no visibility or depth-buffer claim.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass
from typing import Any

import matplotlib.artist
import matplotlib.axes
import matplotlib.collections
import numpy as np

from gsp.protocol import AffineTransform2DResource, ColorScale, View2D, View3D
from gsp.protocol.visuals import CoordinateSpace, VectorVisual

from ._sphere_reference import SphereReferenceCollection


@dataclass(frozen=True)
class _Element:
    owner: int
    item: int
    source_index: int
    layer: float
    depth: float
    collection: Any
    caps: tuple[matplotlib.artist.Artist, ...] = ()
    atomic: bool = False


def _take(values: Any, indices: list[int]) -> Any:
    """Slice per-item properties, preserving Matplotlib's singleton broadcasts."""
    array = np.asarray(values)
    return array[indices] if len(array) > 1 else array


def _collection_run(collection: Any, indices: list[int]) -> Any:
    result = copy(collection)
    if isinstance(collection, matplotlib.collections.PolyCollection):
        # Paths include the closing vertex already; avoid appending it again.
        result.set_verts([collection.get_paths()[i].vertices for i in indices], closed=False)
    elif isinstance(collection, matplotlib.collections.LineCollection):
        segments = collection.get_segments()
        result.set_segments([segments[i] for i in indices])
    else:
        result.set_offsets(np.asarray(collection.get_offsets())[indices])
        result.set_sizes(_take(collection.get_sizes(), indices))
        if isinstance(collection, SphereReferenceCollection):
            result._stamps = [collection._stamps[i] for i in indices]
    result.set_facecolors(_take(collection.get_facecolors(), indices))
    result.set_edgecolors(_take(collection.get_edgecolors(), indices))
    result.set_linewidths(_take(collection.get_linewidths(), indices))
    return result


@dataclass(frozen=True)
class _PathProperties:
    """One read of prepared properties per source, avoiding repeated array copies."""

    key: tuple[Any, ...]
    offsets: Any
    sizes: Any
    faces: Any
    edges: Any
    widths: Any


def _path_properties(collection: Any) -> _PathProperties | None:
    # Sphere stamps own independent raster artists; vectors require atomic caps.
    # Only ordinary scatter collections enter cross-owner batching.
    if type(collection) is not matplotlib.collections.PathCollection:
        return None
    prepared: Any = collection
    faces = prepared.get_facecolors()
    edges = prepared.get_edgecolors()
    key = (
        tuple(
            (
                np.asarray(path.vertices).tobytes(),
                None if path.codes is None else np.asarray(path.codes).tobytes(),
            )
            for path in prepared.get_paths()
        ),
        prepared.get_transform().get_matrix().tobytes(),
        id(prepared.get_offset_transform()),
        prepared.get_alpha(),
        prepared.get_antialiaseds().tobytes(),
        bool(len(faces)),
        bool(len(edges)),
    )
    return _PathProperties(
        key,
        np.asarray(prepared.get_offsets()),
        np.asarray(prepared.get_sizes()),
        faces,
        edges,
        np.asarray(prepared.get_linewidths()),
    )


def _path_run(run: list[_Element], properties: dict[int, _PathProperties]) -> Any:
    """Keep sorted item order while combining compatible source collections.

    The first owner's gid remains the conventional artist identifier; the complete
    deduplicated provenance is retained for panel cleanup and ownership inspection.
    """
    result = copy(run[0].collection)
    sources = [properties[e.owner] for e in run]

    def values(attribute: str) -> Any:
        first = getattr(sources[0], attribute)
        if len(first) == 0:
            return first
        return np.asarray(
            [
                getattr(source, attribute)[e.item if len(getattr(source, attribute)) > 1 else 0]
                for e, source in zip(run, sources, strict=True)
            ]
        )

    result.set_offsets(
        np.asarray([source.offsets[e.item] for e, source in zip(run, sources, strict=True)])
    )
    result.set_sizes(values("sizes"))
    result.set_facecolors(values("faces"))
    result.set_edgecolors(values("edges"))
    result.set_linewidths(values("widths"))
    result._gsp_visual_ids = tuple(dict.fromkeys(e.collection.get_gid() for e in run))
    return result


def render_projected_panel(
    axes: matplotlib.axes.Axes,
    visuals: Iterable[Any],
    *,
    view: View2D | None,
    view3d: View3D,
    color_scales: Mapping[str, ColorScale] | None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None,
    visual_z_orders: Mapping[str, int] | None,
) -> tuple[matplotlib.artist.Artist, ...]:
    from .protocol_renderer import _apply_plot_clip, _render_protocol_visual

    elements: list[_Element] = []
    path_properties: dict[int, _PathProperties] = {}
    overlays: list[tuple[float, int, tuple[matplotlib.artist.Artist, ...]]] = []
    for owner, visual in enumerate(visuals):
        rendered = _render_protocol_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            color_scales=color_scales,
            transform_resources=transform_resources,
        )
        artists = rendered if isinstance(rendered, tuple) else (rendered,)
        layer = float(
            visual_z_orders[visual.id]
            if visual_z_orders is not None
            else getattr(visual, "order", getattr(visual, "z_order", 0))
        )
        collection = artists[0] if artists else None
        depths = getattr(collection, "_gsp_depths", None)
        # NDC/screen annotations and explicitly depth-disabled meshes remain
        # outside geometric ordering, after geometry in their attachment layer.
        sortable = (
            depths is not None
            and visual.coordinate_space is CoordinateSpace.DATA
            and visual.positions.shape[1] == 3
        )
        for artist in artists:
            artist.remove()
        if not sortable or depths is None:
            overlays.append((layer, owner, artists))
            continue
        if not isinstance(visual, VectorVisual):
            prepared_path = _path_properties(collection)
            if prepared_path is not None:
                path_properties[owner] = prepared_path
        source_indices = getattr(collection, "_gsp_item_indices", np.arange(len(depths)))
        cap_count = (len(artists) - 1) // len(depths) if len(depths) else 0
        for item, depth in enumerate(depths):
            caps = artists[1 + item * cap_count : 1 + (item + 1) * cap_count]
            elements.append(
                _Element(
                    owner,
                    item,
                    int(source_indices[item]),
                    layer,
                    float(depth),
                    collection,
                    caps,
                    isinstance(visual, VectorVisual),
                )
            )

    elements.sort(key=lambda e: (e.layer, -e.depth, e.owner, e.source_index))
    # Equal zorders use axes insertion order. Keeping the original attachment
    # value also preserves ordering against artists owned by other panel systems.
    output: list[matplotlib.artist.Artist] = []

    def add(artist: matplotlib.artist.Artist, layer: float) -> None:
        artist.set_zorder(layer)
        if isinstance(artist, matplotlib.collections.Collection):
            axes.add_collection(artist)
        else:
            axes.add_artist(artist)
        _apply_plot_clip(axes, artist)
        output.append(artist)

    # Emit each layer's sorted geometry, followed by ordinary overlays in source
    # order. Consecutive compatible records are batched without regrouping.
    layers = sorted({e.layer for e in elements} | {layer for layer, _, _ in overlays})
    cursor = 0
    for layer in layers:
        while cursor < len(elements) and elements[cursor].layer == layer:
            first = elements[cursor]
            run = [first]
            path = path_properties.get(first.owner)
            cursor += 1
            if not first.atomic:
                while cursor < len(elements):
                    following = elements[cursor]
                    if following.layer != layer or following.atomic:
                        break
                    if following.owner != first.owner:
                        following_path = path_properties.get(following.owner)
                        if path is None or following_path is None or path.key != following_path.key:
                            break
                    run.append(following)
                    cursor += 1
            if path is not None:
                add(_path_run(run, path_properties), layer)
            else:
                add(_collection_run(first.collection, [e.item for e in run]), layer)
            for cap in first.caps:
                add(cap, layer)
        for overlay_layer, _, artists in overlays:
            if overlay_layer == layer:
                for artist in artists:
                    add(artist, layer)
    return tuple(output)
