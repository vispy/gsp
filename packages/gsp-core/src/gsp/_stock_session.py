"""Common provider gates for replacement of a scene with stock markers."""

from __future__ import annotations

from collections.abc import Iterable
from .scene import Scene
from gsp.protocol import (
    StockMarkerBatchV1,
    negotiate_stock_marker_capabilities,
    prepare_stock_marker_replacement,
)


def preflight_stock_scene(scene: Scene, prior: Scene | None, extensions: Iterable[str]) -> bool:
    """Validate whole batches, hidden attachments and any retained identities."""
    current = {v.id: v for v in scene.visuals}
    previous = {v.id: v for v in prior.visuals} if prior is not None else {}
    ids = {
        v.id
        for visuals in (current, previous)
        for v in visuals.values()
        if isinstance(v, StockMarkerBatchV1)
    }
    if not ids:
        return False
    missing = negotiate_stock_marker_capabilities(scene, extensions)
    if missing:
        raise ValueError("; ".join(missing))
    batches = {v.id for v in current.values() if isinstance(v, StockMarkerBatchV1)}
    if any(batches.intersection(legend.linked_visual_ids) for legend in scene.legend_guides):
        raise ValueError("stock marker batches cannot supply legend handles")
    if batches and (
        scene.colorbar_guides
        or scene.figure_layers
        or any(guide.tick_spec.calendar is not None for guide in scene.axis_guides)
    ):
        raise ValueError(
            "stock markers require panels without colorbars, calendars or figure layers"
        )
    for visual_id in ids:
        old = previous.get(visual_id)
        new = current.get(visual_id)
        if old is None or new is None:
            continue
        if type(old) is not StockMarkerBatchV1 or type(new) is not StockMarkerBatchV1:
            raise ValueError("a retained stock marker id cannot change visual family")
        if new != old:
            assert prior is not None
            prepare_stock_marker_replacement(prior, new)
    return True
