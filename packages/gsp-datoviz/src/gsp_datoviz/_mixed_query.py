"""Resolve mixed source coordinates from a real native hit and its committed frame."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer
    from gsp.protocol import QueryRequest, QueryHit, CoordinateMapping2D
from collections.abc import Mapping
from typing import TypedDict

import ctypes
from dataclasses import replace
from gsp.protocol import (
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryPayload,
    QueryResult,
    QueryScope,
    QueryStatus,
)
from .native_api import _ctypes_pointer_arg, _is_null_handle
from .layout import _native_uint_id
from .query import _unsupported_query_result

_Pair = tuple[float, float]


class _Coordinates(TypedDict):
    visual_coordinate: _Pair | None
    data_coordinate: _Pair | None


def _frame(
    renderer: Renderer, panel_id: str, revision: int, *, query_queued: bool = False
) -> tuple[str, str] | None:
    dvz = renderer.dvz
    handle = dvz.dvz_panel_resolve_frame(renderer.panel)
    if _is_null_handle(handle):
        return None
    try:
        info = dvz.DvzPanelFrameInfo()
        if not dvz.dvz_panel_frame_info(handle, _ctypes_pointer_arg(info)):
            return None
        # Every resolve allocates a different snapshot. Reuse the first measured ID
        # only while the revisions, source view and viewport all match exactly.
        state = (
            revision,
            _native_uint_id(info.figure_id),
            _native_uint_id(info.panel_id),
            _native_uint_id(info.view_id),
            info.view_revision,
            info.logical_width_px,
            info.logical_height_px,
            info.device_scale_x,
            info.device_scale_y,
            bytes(info.panel_rect_px),
            bytes(info.plot_rect_px),
            tuple(info.controller_extent),
            tuple(info.visible_data_x),
            tuple(info.visible_data_y),
        )
        cache: dict[str, tuple[object, tuple[int, ...], str, str]] = renderer.__dict__.setdefault(
            "_mixed_frame_ids", {}
        )
        # Enqueuing a query requests exactly one frame. In this ABI panel, layout,
        # visual and guide revisions are aliases of figure.frame_revision. Require
        # that step, and reject every other change during the read.
        revisions = (
            info.panel_revision,
            info.layout_revision,
            info.visual_revision,
            info.guide_revision,
        )
        prior = cache.get(panel_id)
        if (
            prior
            and prior[0] == state
            and tuple(v + int(query_queued) for v in prior[1]) == revisions
        ):
            cache[panel_id] = (state, revisions, *prior[2:])
        else:
            sid = _native_uint_id(info.snapshot_id)
            if not sid:
                return None
            cache[panel_id] = (
                state,
                revisions,
                f"layout:datoviz:{revision}:{sid:x}",
                f"view:mixed:{revision}:{info.view_revision}:{sid:x}",
            )
        return cache[panel_id][2:]
    finally:
        dvz.dvz_panel_frame_unref(handle)


def mixed_query(
    renderer: Renderer,
    request: QueryRequest,
    mappings: Mapping[str, CoordinateMapping2D],
    revision: int,
) -> QueryResult:
    from .query_execution import query_panel

    if (
        request.scope is not QueryScope.DATA
        or request.hit_policy is not QueryHitPolicy.FRONTMOST
        or request.requested_extension_payload_kinds
        or set(request.requested_payload) - {QueryPayload.IDENTITY, QueryPayload.COORDINATE}
    ):
        return _unsupported_query_result(
            request, "mixed queries support frontmost identity and coordinates"
        )
    renderer.activate_panel(request.panel_id)
    if renderer.live_view is None:
        renderer._ensure_offscreen_view()
        renderer._render_offscreen_frame()
    frame = _frame(renderer, request.panel_id, revision)
    if frame is None:
        return _unsupported_query_result(request, "mixed frame unavailable")
    layout, view = frame

    def stale() -> QueryResult:
        return QueryResult(
            request.id,
            QueryStatus.STALE,
            False,
            request.coordinate,
            diagnostic="mixed frame changed",
            layout_snapshot_id=layout,
            view_snapshot_id=view,
        )

    if request.layout_snapshot_id not in (None, layout) or request.view_snapshot_id not in (
        None,
        view,
    ):
        return stale()
    plans = getattr(renderer, "calendar_plans", {})
    origins = plans.get(renderer.view.id, {}) if plans and renderer.view is not None else {}
    if request.coordinate_space is QueryCoordinateSpace.DATA:
        pair = ctypes.c_double * 2
        pixel = pair()
        dvz = renderer.dvz
        if not dvz.dvz_panel_data_to_position(
            renderer.panel,
            dvz.DVZ_PANEL_COORD_PANEL_PX,
            pair(
                *(
                    v - origins[i].origin if i in origins else v
                    for i, v in enumerate(request.coordinate)
                )
            ),
            pixel,
        ):
            return _unsupported_query_result(request, "panel position unavailable")
        request = replace(
            request, coordinate_space=QueryCoordinateSpace.PANEL, coordinate=tuple(pixel)
        )
    metadata: dict[str, Any] = {}
    # The native identity pass always computes position for the winning attachment.
    result = query_panel(
        renderer,
        replace(request, requested_payload=(QueryPayload.IDENTITY,)),
        native_metadata=metadata,
    )
    if result.status not in (QueryStatus.HIT, QueryStatus.MISS):
        return result
    if _frame(renderer, request.panel_id, revision, query_queued=True) != frame:
        return stale()
    if result.hit and metadata.get("freshness_serial", 0) <= 0:
        return _unsupported_query_result(request, "native query freshness unavailable")
    if result.hit and result.visual_id not in renderer.visuals:
        return _unsupported_query_result(request, "native source visual identity unresolved")
    mapping = mappings.get(result.visual_id) if result.visual_id is not None else None
    if mapping is not None:
        if result.visual_coordinate is None or result.data_coordinate is not None:
            return _unsupported_query_result(request, "mixed attachment inverse unavailable")
        result = replace(
            result,
            coordinate_mapping=mapping,
            hits=tuple(replace(h, coordinate_mapping=mapping) for h in result.hits),
        )
    if result.hit and origins:

        def restore(pair: _Pair | None) -> _Pair | None:
            if pair is None:
                return None
            x, y = (
                float(value) + origins[i].origin
                if i in origins and (mapping is None or mapping.data_axis == i)
                else value
                for i, value in enumerate(pair)
            )

            return x, y

        def fields(hit: QueryResult | QueryHit) -> _Coordinates:
            return dict(
                visual_coordinate=restore(hit.visual_coordinate),
                data_coordinate=restore(hit.data_coordinate),
            )

        result = replace(
            result, **fields(result), hits=tuple(replace(h, **fields(h)) for h in result.hits)
        )
    return replace(result, layout_snapshot_id=layout, view_snapshot_id=view)
