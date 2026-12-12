"""ARCH-POLAR-1 P6 in the Matplotlib reference: item queries on a projected (polar) panel.

SHARED_FOUNDATIONS F2: items are hit on the drawn geometry (the Matplotlib marker and point
paths at their projected display offsets, the resampled image through the inverse) and a hit
reports ``data_coordinate`` as the exact float64 ``(theta, r)`` of the hit pixel, with inverse
status ``EXACT``. ``visual_coordinate`` stays the item's own declared position.

Points outside the drawn region (angle range, hole, spine) miss: data artists are clipped to
it. Polar guide geometry is not queryable (as natively: generated roles are skipped), so only
the DATA scope is answered. Families the reference does not hit-test on a projected panel are
refused by name with ``GSP_POLAR_QUERY_UNSUPPORTED``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.collections
import matplotlib.transforms
import numpy as np
from gsp import Scene
from gsp.protocol import (
    TRANSFORM_QUERY_PAYLOAD_KIND,
    ColorScale,
    CoordinateSpace,
    ImageOrigin,
    ImageVisual,
    InverseStatus,
    LogicalPixelRect,
    MarkerVisual,
    PointVisual,
    PolarGuideDiagnosticCode,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryRequest,
    QueryResult,
    QueryScope,
    QueryStatus,
    TransformQueryPayload,
    View2D,
    VisualFamily,
    plane_to_plot_px,
    projected_readout,
    projected_region_contains,
    view_project,
)

from .protocol_query import (
    _image_color_query_payload,
    _marker_color_query_payload,
    _marker_query_value,
    _point_color_query_payload,
    _point_query_value,
    _python_value,
    _with_request_snapshots,
    unsupported_query_result,
)

_UNSUPPORTED = PolarGuideDiagnosticCode.QUERY_UNSUPPORTED.value


def _result(request: QueryRequest, status: QueryStatus) -> QueryResult:
    return QueryResult(
        request_id=request.id,
        status=status,
        hit=False,
        panel_coordinate=request.coordinate,
        layout_snapshot_id=request.layout_snapshot_id,
        view_snapshot_id=request.view_snapshot_id,
    )


def _refusal(scene: Scene, request: QueryRequest, view: View2D) -> str | None:
    if request.scope is not QueryScope.DATA:
        return (
            f"{_UNSUPPORTED}: scope {request.scope.value!r} on projected view {view.id!r} "
            "(polar guide geometry is not queryable; use the DATA scope)"
        )
    if request.requested_extension_payload_kinds:
        return (
            f"{_UNSUPPORTED}: extension payloads "
            f"{request.requested_extension_payload_kinds} on projected view {view.id!r}"
        )
    refused = tuple(
        f"{type(visual).__name__} {visual.id!r}"
        for visual in scene.visuals_for_panel(request.panel_id)
        if not isinstance(visual, (PointVisual, MarkerVisual, ImageVisual))
        or (isinstance(visual, ImageVisual) and visual.coordinate_space is not CoordinateSpace.DATA)
    )
    if refused:
        return (
            f"{_UNSUPPORTED}: the reference does not hit-test {', '.join(refused)} on "
            f"projected view {view.id!r}"
        )
    return None


def query_projected_panel(
    request: QueryRequest,
    scene: Scene,
    axes: Any,
    view: View2D,
    plot: LogicalPixelRect,
    canvas_size: tuple[float, float],
    *,
    panel_bounds: tuple[float, float, float, float],
    color_scales: Mapping[str, ColorScale],
) -> QueryResult:
    """Answer one query on a projected panel (DATA ``(theta, r)`` or PANEL pixel request)."""
    refusal = _refusal(scene, request, view)
    if refusal is not None:
        return unsupported_query_result(request, refusal)
    if request.coordinate_space is QueryCoordinateSpace.PANEL:
        xy = np.array([request.coordinate], dtype=np.float64)
        left, right, top, bottom = panel_bounds
        x, y = request.coordinate
        if not (
            min(left, right) <= x <= max(left, right) and min(top, bottom) <= y <= max(top, bottom)
        ):
            return _result(request, QueryStatus.OUTSIDE_PANEL)
    else:
        data = np.array([request.coordinate], dtype=np.float64)
        if not np.all(np.isfinite(data)):
            return _result(request, QueryStatus.MISS)
        xy = plane_to_plot_px(view, plot, view_project(view, data))
    readout = projected_readout(view, plot, xy)
    if not (np.all(np.isfinite(readout)) and bool(projected_region_contains(view, readout)[0])):
        return _result(request, QueryStatus.MISS)
    pixel = (float(xy[0, 0]), float(xy[0, 1]))
    data_coord = (float(readout[0, 0]), float(readout[0, 1]))
    width, height = canvas_size
    figure = axes.figure
    display = np.array(
        [
            pixel[0] * float(figure.bbox.width) / width,
            (height - pixel[1]) * float(figure.bbox.height) / height,
        ]
    )
    ndc = (
        2.0 * (pixel[0] - plot.x) / plot.width - 1.0,
        1.0 - 2.0 * (pixel[1] - plot.y) / plot.height,
    )

    def payload(visual: Any, declared: tuple[float, float]) -> TransformQueryPayload:
        return TransformQueryPayload(
            visual_id=visual.id,
            panel_xy=pixel,
            plot_ndc=ndc,
            declared_coordinate_space=visual.coordinate_space.value,
            declared_space_coord=declared,
            source_coord=declared,
            data_coord=data_coord,
            inverse_status=InverseStatus.EXACT,
            view_id=view.id,
        )

    visuals = scene.visuals_for_panel(request.panel_id)
    order = sorted(
        enumerate(visuals),
        key=lambda item: (scene.attachment_for_visual(item[1].id).z_order, item[0]),
        reverse=True,
    )
    hits: list[QueryResult] = []
    for _, visual in order:
        if isinstance(visual, ImageVisual):
            hit = _image_hit(request, visual, data_coord, color_scales, payload)
        else:
            assert isinstance(visual, (PointVisual, MarkerVisual))  # _refusal admits no others
            hit = _item_hit(request, axes, visual, display, data_coord, color_scales, payload)
        if hit is not None:
            hits.append(_with_request_snapshots(hit, request))
            if request.hit_policy is not QueryHitPolicy.ALL:
                return hits[0]
    if not hits:
        return _result(request, QueryStatus.MISS)
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.HIT,
        hit=True,
        panel_coordinate=request.coordinate,
        hits=tuple(hit.hits[0] for hit in hits),
        layout_snapshot_id=request.layout_snapshot_id,
        view_snapshot_id=request.view_snapshot_id,
    )


def _drawn_items(axes: Any, visual: PointVisual | MarkerVisual) -> list[tuple[Any, int]]:
    """``(collection, offset index)`` per item: one scatter for points, one per marker."""
    collections = [
        item
        for item in axes.collections
        if isinstance(item, matplotlib.collections.PathCollection) and item.get_gid() == visual.id
    ]
    if isinstance(visual, PointVisual):
        return [(collections[0], index) for index in range(len(visual.positions))]
    return [(collection, 0) for collection in collections]


def _contains(collection: Any, index: int, display: np.ndarray) -> tuple[bool, float]:
    offset = collection.get_offset_transform().transform(
        collection.get_offsets()[index : index + 1]
    )[0]
    transforms = collection.get_transforms()
    paths = collection.get_paths()
    if not len(transforms) or not len(paths):
        return False, float("inf")
    matrix = transforms[index % len(transforms)]
    sizes = collection.get_sizes()
    if len(sizes) and float(sizes[index % len(sizes)]) <= 0.0:
        return False, float("inf")
    affine = matplotlib.transforms.Affine2D(matrix).translate(*offset)
    path = paths[index % len(paths)]
    widths = np.atleast_1d(collection.get_linewidth())
    edge = float(widths[index % len(widths)]) * collection.figure.dpi / 72.0 / 2.0
    edges = np.atleast_2d(collection.get_edgecolor())
    if not len(edges) or float(edges[index % len(edges)][3]) == 0.0:
        edge = 0.0
    point = (float(display[0]), float(display[1]))
    inside = path.contains_point(point, transform=affine) or (
        edge > 0.0
        and (
            path.contains_point(point, transform=affine, radius=edge)
            or path.contains_point(point, transform=affine, radius=-edge)
        )
    )
    return bool(inside), float(np.linalg.norm(display - offset))


def _item_hit(
    request: QueryRequest,
    axes: Any,
    visual: PointVisual | MarkerVisual,
    display: np.ndarray,
    data_coord: tuple[float, float],
    color_scales: Mapping[str, ColorScale],
    payload: Any,
) -> QueryResult | None:
    best: tuple[float, int] | None = None
    for item, (collection, offset_index) in enumerate(_drawn_items(axes, visual)):
        inside, distance = _contains(collection, offset_index, display)
        if inside and (best is None or distance < best[0]):
            best = (distance, item)
    if best is None:
        return None
    index = best[1]
    source = (float(visual.positions[index, 0]), float(visual.positions[index, 1]))
    if isinstance(visual, PointVisual):
        rgba, _ = _point_color_query_payload(visual, index, color_scales=color_scales)
        family: VisualFamily | str = VisualFamily.POINT
        value = _point_query_value(visual, index)
    else:
        rgba, _ = _marker_color_query_payload(visual, index, color_scales=color_scales)
        family = "marker"
        value = _marker_query_value(visual, index)
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.HIT,
        hit=True,
        panel_coordinate=request.coordinate,
        visual_id=visual.id,
        visual_family=family,
        item_id=index,
        visual_coordinate=source,
        data_coordinate=data_coord,
        displayed_rgba=rgba,
        value=value,
        extension_payload_kind=TRANSFORM_QUERY_PAYLOAD_KIND,
        extension_payload=payload(visual, source),
    )


def _image_hit(
    request: QueryRequest,
    visual: ImageVisual,
    data_coord: tuple[float, float],
    color_scales: Mapping[str, ColorScale],
    payload: Any,
) -> QueryResult | None:
    left, right, bottom, top = visual.extent
    height, width = visual.image.shape[:2]
    if width <= 0 or height <= 0:
        return None
    u = (data_coord[0] - left) / (right - left)
    v_extent = (data_coord[1] - bottom) / (top - bottom)
    v = 1.0 - v_extent if visual.origin is ImageOrigin.UPPER else v_extent
    if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
        return None
    col = int(np.clip(np.floor(u * width), 0, width - 1))
    row = int(np.clip(np.floor(v * height), 0, height - 1))
    value = visual.image[row, col]
    rgba, _ = _image_color_query_payload(visual, value, row, col, color_scales=color_scales)
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.HIT,
        hit=True,
        panel_coordinate=request.coordinate,
        visual_id=visual.id,
        visual_family=VisualFamily.IMAGE,
        texel=(row, col),
        visual_coordinate=(float(u), float(v)),
        data_coordinate=data_coord,
        displayed_rgba=rgba,
        value=_python_value(value),
        extension_payload_kind=TRANSFORM_QUERY_PAYLOAD_KIND,
        extension_payload=payload(visual, data_coord),
    )


__all__ = ["query_projected_panel"]
