"""Public point and marker queries in their native screen-space footprint."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib.collections
import numpy as np
import numpy.typing as npt
from gsp.protocol.color_mapping import scalar_query_kind

from gsp import Scene
from gsp.protocol import (
    MarkerVisual,
    PointVisual,
    QueryCoordinateSpace,
    QueryRequest,
    QueryResult,
    QueryStatus,
    View2D,
    VisualFamily,
)

from .protocol_query import (
    _marker_hit,
    _point_color_query_payload,
    _point_query_value,
    _transform_or_existing_payload,
    unsupported_query_result,
)
from .protocol_renderer import (
    MatplotlibProtocolRenderResult,
    _marker_fill_colors,
    _pixel_to_point,
)
from .transforms import transformed_positions


def _display_point(
    result: MatplotlibProtocolRenderResult, axes: Any, request: QueryRequest
) -> npt.NDArray[np.float64]:
    """Resolve a DATA or PANEL request to Matplotlib display pixels."""
    if request.coordinate_space is not QueryCoordinateSpace.PANEL:
        return np.asarray(axes.transData.transform(request.coordinate), dtype=np.float64)
    target = result.layout_snapshot.render_target
    x, y = request.coordinate
    return np.array(
        [
            x * result.figure.bbox.width / target.logical_width_px,
            (target.logical_height_px - y) * result.figure.bbox.height / target.logical_height_px,
        ]
    )


def native_point_query(
    scene: Scene,
    result: MatplotlibProtocolRenderResult,
    visual: PointVisual,
    view: View2D | None,
) -> Callable[[QueryRequest], QueryResult | None]:
    """Build a query evaluator sharing the existing native marker geometry."""
    attachment = scene.attachment_for_visual(visual.id)
    axes = result.axes_for_panel(attachment.panel_id)
    artist = next(
        collection
        for collection in axes.collections
        if isinstance(collection, matplotlib.collections.PathCollection)
        and collection.get_gid() == visual.id
    )
    transforms = {item.id: item for item in scene.transforms}
    scales = {item.id: item for item in scene.color_scales}

    def query(request: QueryRequest) -> QueryResult | None:
        display = _display_point(result, axes, request)
        # Native PLOT clipping excludes markers outside the axes viewport.
        if not axes.bbox.contains(*display):
            return None
        offsets = artist.get_offset_transform().transform(artist.get_offsets())
        distances = np.linalg.norm(offsets - display, axis=1)
        areas = np.resize(artist.get_sizes(), len(offsets))
        widths = np.resize(artist.get_linewidth(), len(offsets))
        # Scatter scales its circle path by sqrt(area); the path diameter is one.
        # Include the stroke centered on that path boundary.
        radii = (np.sqrt(areas) + widths) * result.figure.dpi / 144.0
        eligible = np.flatnonzero((areas > 0) & (distances <= radii))
        if not len(eligible):
            return None
        index = int(eligible[np.argmin(distances[eligible])])
        positions = transformed_positions(visual.positions, visual.transform, transforms)
        point = tuple(float(value) for value in positions[index])
        source = tuple(float(value) for value in visual.positions[index, :2])
        rgba, payload = _point_color_query_payload(visual, index, color_scales=scales)
        kind, extension = _transform_or_existing_payload(
            visual,
            request,
            (point[0], point[1]),
            (source[0], source[1]),
            view,
            existing_kind=scalar_query_kind(payload),
            existing_payload=payload,
        )
        return QueryResult(
            request_id=request.id,
            status=QueryStatus.HIT,
            hit=True,
            panel_coordinate=request.coordinate,
            visual_id=visual.id,
            visual_family=VisualFamily.POINT,
            item_id=index,
            visual_coordinate=(point[0], point[1]),
            data_coordinate=(point[0], point[1]),
            displayed_rgba=rgba,
            value=_point_query_value(visual, index),
            extension_payload_kind=kind,
            extension_payload=extension,
        )

    return query


def native_marker_query(
    scene: Scene,
    result: MatplotlibProtocolRenderResult,
    visual: MarkerVisual,
    view: View2D | None,
) -> Callable[[QueryRequest], QueryResult | None]:
    """Build a circular marker query around the drawn anchors.

    The radius is half the nominal pixel diameter, whatever the shape, so hollow centers
    hit. The last painted eligible row wins, even when another anchor is nearer.
    """
    axes: Any = result.axes_for_panel(scene.attachment_for_visual(visual.id).panel_id)
    transforms = {item.id: item for item in scene.transforms}
    scales = {item.id: item for item in scene.color_scales}

    def query(request: QueryRequest) -> QueryResult | None:
        count = len(visual.positions)
        display = _display_point(result, axes, request)
        if not count or not axes.bbox.contains(*display):
            return None
        artists = [
            item
            for item in axes.collections
            if isinstance(item, matplotlib.collections.PathCollection)
            and item.get_gid() == visual.id
        ]
        # A split symbol draws two halves at each anchor.
        halves = 2 if visual.symbol is not None and visual.symbol.split != "none" else 1
        offsets = [np.asarray(item.get_offsets()) for item in artists]
        if sum(len(rows) for rows in offsets) != count * halves:
            return unsupported_query_result(request, "marker query: drawn geometry is unavailable")
        anchors = (offsets[0] if len(offsets) == 1 else np.concatenate(offsets))[::halves]
        distances = np.linalg.norm(
            artists[0].get_offset_transform().transform(anchors) - display, axis=1
        )
        diameters = np.broadcast_to(np.asarray(visual.sizes, np.float64).reshape(-1), count)
        radii = diameters * _pixel_to_point(axes) * result.figure.dpi / 144.0
        painted = _painted(visual, _marker_fill_colors(visual, color_scales=scales)[:, 3])
        eligible = np.flatnonzero((radii > 0) & painted & (distances <= radii))
        if not len(eligible):
            return None
        return _marker_hit(
            request,
            visual,
            int(eligible[-1]),
            color_scales=scales,
            view=view,
            transform_resources=transforms,
        )

    return query


def _painted(visual: MarkerVisual, fill_alpha: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """Rows with a visible fill or stroke; fully transparent markers are not hit."""
    symbol = visual.symbol
    stroked = visual.stroke_width > 0
    face: npt.NDArray[np.bool_] = fill_alpha > 0
    edge: npt.NDArray[np.bool_] = np.full(
        len(face), stroked and int(visual.stroke_color[3]) > 0, dtype=np.bool_
    )
    if symbol is not None:
        if symbol.edge_matches_face:
            edge = face & stroked
        if symbol.kind in ("polyline", "spokes"):
            return edge
        if symbol.alternate_rgba is not None:
            face = face | (symbol.alternate_rgba[3] > 0)
    return np.asarray(face | edge, dtype=np.bool_)
