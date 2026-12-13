"""Resolve a scalar subpath using the actual Agg stroke at the requested pixel."""

from __future__ import annotations

from gsp.protocol import ScalarInvalidReason

from collections.abc import Callable

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.transforms import Affine2D
from gsp import Scene
from gsp.protocol import (
    PathVisual,
    PrimitiveVisual,
    QueryCoordinateSpace,
    QueryRequest,
    QueryResult,
    QueryStatus,
)
from gsp.protocol.color_mapping import map_scalar_value, scalar_query_kind, scalar_query_payload

from .protocol_renderer import MatplotlibProtocolRenderResult


def scalar_path_query(
    scene: Scene, result: MatplotlibProtocolRenderResult, visual: PathVisual
) -> Callable[[QueryRequest], QueryResult | None]:
    """Apply the artist's geometry, cap, join, dash and ordering in a one-pixel Agg target."""
    axes = result.axes_for_panel(scene.attachment_for_visual(visual.id).panel_id)
    patches = [patch for patch in axes.patches if patch.get_gid() == visual.id]
    encoding = visual.color_encoding
    assert encoding is not None
    scale = next(item for item in scene.color_scales if item.id == encoding.color_scale_id)

    def query(request: QueryRequest) -> QueryResult | None:
        x, y = axes.transData.transform(request.coordinate)
        if not axes.bbox.contains(x, y):
            return None
        if len(patches) != len(visual.path_lengths):
            return QueryResult(
                request.id,
                QueryStatus.UNSUPPORTED,
                False,
                request.coordinate,
                diagnostic="scalar path artist identity unavailable",
            )
        renderer = RendererAgg(1, 1, axes.figure.dpi)
        shift = Affine2D().translate(-np.floor(x), -np.floor(y))
        for index in reversed(range(len(patches))):
            patch = patches[index]
            gc = renderer.new_gc()
            gc.set_linewidth(patch.get_linewidth())
            gc.set_capstyle(patch.get_capstyle())
            gc.set_joinstyle(patch.get_joinstyle())
            gc.set_foreground(patch.get_edgecolor(), isRGBA=True)
            if visual.dash is not None:
                from .guides import matplotlib_dashes

                gc.set_dashes(*matplotlib_dashes(axes, visual.dash))
            renderer.draw_path(gc, patch.get_path(), patch.get_transform() + shift)
            gc.restore()
            if not np.asarray(renderer.buffer_rgba())[0, 0, 3]:
                continue
            mapped = map_scalar_value(
                encoding.values[index],
                scale,
                alpha=encoding.alpha,
                valid=True if encoding.valid is None else bool(encoding.valid[index]),
                invalid_reason=None
                if encoding.invalid_reasons is None
                else ScalarInvalidReason(int(encoding.invalid_reasons[index])),
            )
            payload = scalar_query_payload(
                scale,
                mapped,
                force_v2=encoding.valid is not None or encoding.invalid_reasons is not None,
                visual_id=visual.id,
                item_kind="path",
                color_slot=encoding.slot,
                item_id=index,
            )
            return QueryResult(
                request.id,
                QueryStatus.HIT,
                True,
                request.coordinate,
                visual_id=visual.id,
                visual_family="path",
                item_id=index,
                value=mapped.source_value,
                displayed_rgba=mapped.displayed_rgba,
                extension_payload_kind=scalar_query_kind(payload),
                extension_payload=payload,
            )
        return None

    return query


def scalar_triangle_query(
    scene: Scene, result: MatplotlibProtocolRenderResult, visual: PrimitiveVisual
) -> Callable[[QueryRequest], QueryResult | None]:
    """Resolve source triangles in draw order, leaving holes and transparent faces empty."""
    from gsp.protocol.color_mapping import inspect_scalar_color

    axes = result.axes_for_panel(scene.attachment_for_visual(visual.id).panel_id)
    scales = {scale.id: scale for scale in scene.color_scales}
    bands = {band.id: band for band in scene.contour_bands}

    def query(request: QueryRequest) -> QueryResult | None:
        if request.coordinate_space is not QueryCoordinateSpace.DATA:
            return QueryResult(
                request.id,
                QueryStatus.UNSUPPORTED,
                False,
                request.coordinate,
                diagnostic="scalar triangles require data coordinates",
            )
        point = axes.transData.transform(request.coordinate)
        if not axes.bbox.contains(*point):
            return None
        triangles = visual.resolved_vertex_indices().reshape(-1, 3)
        # Bound temporary screen-space buffers even for million-vertex meshes.
        for stop in range(len(triangles), 0, -16384):
            start = max(0, stop - 16384)
            xy = axes.transData.transform(visual.positions[triangles[start:stop].ravel()]).reshape(
                -1, 3, 2
            )
            v = xy - point
            w = np.roll(v, -1, axis=1)
            cross = v[:, :, 0] * w[:, :, 1] - w[:, :, 0] * v[:, :, 1]
            inside = (np.all(cross >= 0, axis=1) | np.all(cross <= 0, axis=1)) & (
                cross.sum(axis=1) != 0
            )
            for local in np.flatnonzero(inside)[::-1]:
                index = start + int(local)
                try:
                    hit = inspect_scalar_color(visual, scales, index=index, bands=bands)
                except ValueError as exc:
                    return QueryResult(
                        request.id,
                        QueryStatus.UNSUPPORTED,
                        False,
                        request.coordinate,
                        diagnostic=str(exc),
                    )
                if hit.displayed_rgba[3] == 0:
                    continue
                return QueryResult(
                    request.id,
                    QueryStatus.HIT,
                    True,
                    request.coordinate,
                    visual_id=visual.id,
                    visual_family="primitive",
                    item_id=hit.item_id,
                    value=hit.source_value,
                    displayed_rgba=hit.displayed_rgba,
                    extension_payload_kind=scalar_query_kind(hit),
                    extension_payload=hit,
                )
        return None

    return query
