"""Map compact query hits after geometry and scalar lookups have used native rows."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .protocol import MarkerVisual, PointVisual, StockMarkerBatchV1
from .protocol.query import QueryResult, QueryStatus, ScalarColorQueryPayload, ScalarColorQueryV2

if TYPE_CHECKING:
    from .scene import Scene


def source_item_ids(scene: Scene, result: QueryResult) -> QueryResult:
    if not result.hit:
        return result
    mappings = {
        v.id: v.source_indices
        for v in scene.visuals
        if isinstance(v, (PointVisual, MarkerVisual, StockMarkerBatchV1))
        and v.source_indices is not None
    }
    if not mappings:
        return result
    hits = list(result.hits)
    for i, hit in enumerate(hits):
        if hit.visual_id is None or hit.item_id is None:
            continue
        indices = mappings.get(hit.visual_id)
        if indices is None:
            continue
        if hit.item_id < 0 or hit.item_id >= len(indices):
            return QueryResult(
                request_id=result.request_id,
                status=QueryStatus.FAILED,
                hit=False,
                panel_coordinate=result.panel_coordinate,
                diagnostic="marker row outside source mapping",
            )
        source = int(indices[hit.item_id])
        payload = hit.extension_payload
        if isinstance(payload, (ScalarColorQueryPayload, ScalarColorQueryV2)):
            payload = replace(payload, item_id=source)
        hits[i] = replace(hit, item_id=source, extension_payload=payload)
    return replace(
        result,
        hits=tuple(hits),
        item_id=hits[0].item_id,
        extension_payload=hits[0].extension_payload,
    )
