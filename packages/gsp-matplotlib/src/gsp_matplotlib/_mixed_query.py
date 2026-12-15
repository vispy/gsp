"""Pixel-footprint queries for linear combinations of data and plot-fraction channels."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.transforms import Affine2D
from gsp.protocol import (
    PathVisual,
    PrimitiveVisual,
    QueryCoordinateSpace,
    QueryRequest,
    QueryResult,
    QueryStatus,
)
from . import _agg
from .guides import matplotlib_dashes
from .protocol_query import unsupported_query_result

if TYPE_CHECKING:
    from gsp.scene import Scene

    from .protocol_renderer import MatplotlibProtocolRenderResult


def mixed_query(
    scene: Scene,
    result: MatplotlibProtocolRenderResult,
    visual: PathVisual | PrimitiveVisual,
) -> Callable[[QueryRequest], QueryResult | None]:
    panel_id = scene.attachment_for_visual(visual.id).panel_id
    axes = result.axes_for_panel(panel_id)
    mapping = visual.coordinate_mapping
    transform = (
        axes.transData
        if mapping is None
        else (axes.get_xaxis_transform() if mapping.data_axis == 0 else axes.get_yaxis_transform())
    )
    path = isinstance(visual, PathVisual)
    patches = [p for p in axes.patches if p.get_gid() == visual.id] if path else []

    def query(request: QueryRequest) -> QueryResult | None:
        if request.coordinate_space is QueryCoordinateSpace.PANEL:
            target = result.layout_snapshot.render_target
            rect = result.layout_snapshot.panel(panel_id).panel_rect_px
            point = np.array(
                [
                    (request.coordinate[0] + rect.x)
                    * result.figure.bbox.width
                    / target.logical_width_px,
                    (target.logical_height_px - request.coordinate[1] - rect.y)
                    * result.figure.bbox.height
                    / target.logical_height_px,
                ]
            )
        elif request.coordinate_space is QueryCoordinateSpace.DATA:
            point = axes.transData.transform(request.coordinate)
        else:
            return unsupported_query_result(
                request, "mixed query requires DATA or PANEL coordinates"
            )
        if not axes.bbox.contains(*point):
            return None
        if visual.color_encoding is not None:
            return unsupported_query_result(request, "mixed scalar query unavailable")

        def hit(index: int | np.integer[Any]) -> QueryResult:
            x, y = map(float, transform.inverted().transform(point))
            pair = (x, y)
            return QueryResult(
                request.id,
                QueryStatus.HIT,
                True,
                request.coordinate,
                visual_id=visual.id,
                visual_family="path" if path else "primitive",
                item_id=int(index),
                visual_coordinate=pair,
                coordinate_mapping=mapping,
                data_coordinate=pair if mapping is None else None,
            )

        if isinstance(visual, PathVisual):
            if len(patches) != len(visual.path_lengths):
                return unsupported_query_result(request, "mixed path identity unavailable")
            shift = Affine2D().translate(*(-np.floor(point)))
            for index in reversed(range(len(patches))):
                patch = patches[index]
                renderer = _agg.new_renderer(1, 1, axes.figure.dpi)
                gc = renderer.new_gc()
                gc.set_linewidth(patch.get_linewidth())
                gc.set_capstyle(patch.get_capstyle())
                gc.set_joinstyle(patch.get_joinstyle())
                gc.set_foreground(patch.get_edgecolor(), isRGBA=True)
                if visual.dash is not None:
                    gc.set_dashes(*matplotlib_dashes(axes, visual.dash))
                tr = patch.get_transform()
                _agg.draw_path(
                    renderer,
                    gc,
                    tr.transform_path_non_affine(patch.get_path()),
                    tr.get_affine() + shift,
                )
                gc.restore()
                if not _agg.renderer_rgba(renderer)[0, 0, 3]:
                    continue
                vertices = patch.get_transform().transform(patch.get_path().vertices)
                vectors = np.diff(vertices, axis=0)
                squares = np.einsum("ij,ij->i", vectors, vectors)
                valid = squares > 0
                if not valid.any():
                    continue
                t = np.divide(
                    np.einsum("ij,ij->i", point - vertices[:-1], vectors),
                    squares,
                    out=np.zeros_like(squares),
                    where=valid,
                )
                distance = np.linalg.norm(
                    vertices[:-1] + np.clip(t, 0, 1)[:, None] * vectors - point, axis=1
                )
                distance[~valid] = np.inf
                first = sum(n - 1 for n in visual.path_lengths[:index])
                return hit(first + np.argmin(distance))
            return None
        if visual.colors is None:
            raise ValueError("mixed spans require uniform direct color")
        indices = visual.resolved_vertex_indices().reshape(-1, 3)
        rgba = np.broadcast_to(visual.colors, (len(visual.positions), 4))
        for end in range(len(indices), 0, -16384):
            start = max(0, end - 16384)
            subset = indices[start:end]
            xy = transform.transform(visual.positions[subset.ravel()]).reshape(-1, 3, 2)
            v = xy - point
            w = np.roll(v, -1, axis=1)
            cross = v[:, :, 0] * w[:, :, 1] - w[:, :, 0] * v[:, :, 1]
            inside = (
                (np.all(cross >= 0, axis=1) | np.all(cross <= 0, axis=1))
                & (cross.sum(axis=1) != 0)
                & np.any(rgba[subset, 3] > 0, axis=1)
            )
            if np.any(inside):
                return hit(start + np.flatnonzero(inside)[-1])
        return None

    return query
