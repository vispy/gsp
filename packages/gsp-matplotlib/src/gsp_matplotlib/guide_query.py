"""Bounded reference query support for semantic guide contributions."""

from __future__ import annotations

from dataclasses import dataclass
import math

from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    GUIDE_QUERY_PAYLOAD_KIND,
    GuideQueryPayload,
    QueryRequest,
    QueryResult,
    QueryStatus,
    QueryHitPolicy,
    TickSpecKind,
    AxisSide,
    CalendarResolverInputV1,
    resolve_calendar_ticks,
    View2D,
    resolve_ticks,
)
from gsp_matplotlib.protocol_query import unsupported_query_result


@dataclass(frozen=True, slots=True)
class QueryGuideEntry:
    """Semantic guide plus z-order for reference guide query evaluation."""

    guide: AxisGuide
    z_order: int = 0


def query_axis_guides(
    request: QueryRequest,
    view: View2D,
    entries: tuple[QueryGuideEntry, ...],
    *,
    tolerance: float = 1e-9,
) -> QueryResult:
    """Answer a bounded guide query against semantic axis-guide tick contributions."""
    hits: list[QueryResult] = []
    for entry in sorted(entries, key=lambda item: item.z_order, reverse=True):
        guide = entry.guide
        if not guide.visible:
            continue
        hit = _query_axis_guide(request, view, guide, tolerance)
        if hit is not None:
            if not hit.hit:
                return hit
            hits.append(hit)
    if hits:
        if request.hit_policy == QueryHitPolicy.ALL:
            return QueryResult(
                request_id=request.id,
                status=QueryStatus.HIT,
                hit=True,
                panel_coordinate=request.coordinate,
                hits=tuple(hit.hits[0] for hit in hits),
                layout_snapshot_id=request.layout_snapshot_id,
            )
        return hits[0]
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.MISS,
        hit=False,
        panel_coordinate=request.coordinate,
        layout_snapshot_id=request.layout_snapshot_id,
    )


def unsupported_guide_query_result(request: QueryRequest, provider_id: str) -> QueryResult:
    """Return unsupported for providers that render guides but cannot query them."""
    return unsupported_query_result(
        request, f"axis provider {provider_id!r} does not support guide queries"
    )


def _query_axis_guide(
    request: QueryRequest, view: View2D, guide: AxisGuide, tolerance: float
) -> QueryResult | None:
    x, y = request.coordinate
    if guide.tick_spec.kind is TickSpecKind.CALENDAR_V1:
        # Calendar v1 chooses a recurrence from the directional date range alone.
        # This semantic helper has no measured plot. Session queries use layout.
        horizontal = guide.dimension is AxisDimension.X
        value, cross = (x, y) if horizontal else (y, x)
        limits, other = (view.x_range, view.y_range) if horizontal else (view.y_range, view.x_range)
        edge = other[1 if guide.side in (AxisSide.TOP, AxisSide.RIGHT) else 0]
        if not _close(cross, edge, tolerance) or not _within(value, limits, tolerance):
            return None
        bounds = (float(limits[0]), float(limits[1]))
        descriptor = guide.tick_spec.calendar
        if descriptor is None:
            raise TypeError("calendar resolution requires typed descriptor and request")
        try:
            readings = resolve_calendar_ticks(
                descriptor, CalendarResolverInputV1(bounds, bounds, 1.0, 1.0, 0)
            )
        except ValueError as exc:
            return unsupported_query_result(request, str(exc))
        if guide.tick_marks_visible or guide.tick_labels_visible:
            for index, (position, label) in enumerate(zip(readings.values, readings.labels)):
                if _within(position, limits, 0) and _close(value, position, tolerance):
                    return _hit(
                        request,
                        guide,
                        "tick",
                        position,
                        label if guide.tick_labels_visible else None,
                        item_id=index,
                    )
        return (
            _hit(request, guide, "spine", None, guide.label_text) if guide.spine_visible else None
        )
    if guide.dimension == AxisDimension.X:
        axis_value = view.y_range[0]
        if not _close(y, axis_value, tolerance):
            return None
        ticks = resolve_ticks(guide.tick_spec, view.x_range)
        for index, (value, label) in enumerate(zip(ticks.values, ticks.labels)):
            if _close(x, value, tolerance):
                return _hit(request, guide, "tick", value, label, item_id=index)
        if _within(x, view.x_range, tolerance):
            return _hit(request, guide, "spine", None, guide.label_text)

    if guide.dimension == AxisDimension.Y:
        axis_value = view.x_range[0]
        if not _close(x, axis_value, tolerance):
            return None
        ticks = resolve_ticks(guide.tick_spec, view.y_range)
        for index, (value, label) in enumerate(zip(ticks.values, ticks.labels)):
            if _close(y, value, tolerance):
                return _hit(request, guide, "tick", value, label, item_id=index)
        if _within(y, view.y_range, tolerance):
            return _hit(request, guide, "spine", None, guide.label_text)
    return None


def _hit(
    request: QueryRequest,
    guide: AxisGuide,
    role: str,
    tick_value: float | None,
    text_value: str | None,
    *,
    item_id: int | None = None,
) -> QueryResult:
    payload = GuideQueryPayload(
        guide_id=guide.id,
        role=role,
        axis_dimension=guide.dimension,
        tick_value=tick_value,
        text_value=text_value,
    )
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.HIT,
        hit=True,
        panel_coordinate=request.coordinate,
        visual_id=guide.id,
        item_id=item_id,
        data_coordinate=request.coordinate,
        value=text_value if text_value is not None else tick_value,
        extension_payload_kind=GUIDE_QUERY_PAYLOAD_KIND,
        extension_payload=payload,
        layout_snapshot_id=request.layout_snapshot_id,
    )


def _close(left: float, right: float, tolerance: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=tolerance)


def _within(value: float, bounds: tuple[float, float], tolerance: float) -> bool:
    low, high = sorted(bounds)
    return low - tolerance <= value <= high + tolerance
