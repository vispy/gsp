"""Datoviz ITEM readback for an explicitly consumed rectangle-only panel."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer
    from gsp.scene import Scene
    from gsp.protocol import QueryRequest, QueryResult, PathVisual, ResolvedLayoutSnapshot
from collections.abc import Iterable

from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
from typing import Any
import secrets

from gsp._rectangle_query import RectangleFrame, check_rectangle_request
from gsp.protocol import QueryStatus
from ._mixed_query import _frame
from ._rectangle_pixels import rectangle_pixels
from ._state import DVZ_SCENE_TARGET_ITEM, DVZ_QUERY_CAPABILITY_ITEM, DatovizV04Unsupported
from .native_api import (
    _panel_query,
    _scene_poll_query,
    _query_frame_resolution_ready,
    _set_query_capabilities,
)
from .query import (
    DVZ_QUERY_STATUS_HIT,
    DVZ_QUERY_STATUS_MISS,
    DVZ_QUERY_STATUS_STALE_DROPPED,
    DVZ_SCENE_VISUAL_FAMILY_PATH,
    datoviz_v04_query_binding_ready,
)


@dataclass(frozen=True, slots=True)
class NativeRectangleState:
    frame: RectangleFrame
    native_ids: Mapping[int, int]
    handles: tuple[Any, ...]
    native_frame: tuple[str, str]
    revision: int
    scene: Scene
    layout: ResolvedLayoutSnapshot
    panel: Any


def bind_rectangles(renderer: Renderer, scene: Scene, revision: int) -> NativeRectangleState | None:
    layout = renderer.consumed_layout_snapshot
    frame = RectangleFrame.from_scene(scene, layout)
    dvz = renderer.dvz
    if (
        layout is None
        or frame is None
        or not datoviz_v04_query_binding_ready(dvz)
        or not _query_frame_resolution_ready(dvz)
    ):
        return None
    ids = {}
    handles = []
    for ordinal, (_, v, run) in enumerate(frame.operations):
        handle = renderer.rectangle_handles[v.id][run]
        native = int(dvz.dvz_visual_id(handle))
        if not native or native in ids:
            raise DatovizV04Unsupported("rectangle selection requires unique native visual IDs")
        handles.append(handle)
        ids[native] = ordinal
    stamp = _frame(renderer, frame.panel_id, revision)
    if stamp is None:
        raise DatovizV04Unsupported("rectangle selection requires a committed panel frame")
    return NativeRectangleState(
        frame, MappingProxyType(ids), tuple(handles), stamp, revision, scene, layout, renderer.panel
    )


def add_rectangles(renderer: Renderer, v: PathVisual) -> tuple[Any, ...]:
    from ._path_rectangle import add_path_rectangles

    table = renderer.__dict__.setdefault("rectangle_handles", {})
    if v.id in table:
        raise DatovizV04Unsupported("duplicate rectangle visual in candidate scene")
    if not getattr(renderer, "rectangle_queue", None) or renderer.rectangle_queue.pop() is not v:
        raise DatovizV04Unsupported("unplanned rectangle allocation")
    handles = add_path_rectangles(renderer, v)
    for handle in handles:
        _set_query_capabilities(renderer.dvz, handle, DVZ_QUERY_CAPABILITY_ITEM)
    table[v.id] = handles
    return handles


def query_rectangles(
    renderer: Renderer, scene: Scene, request: QueryRequest, capabilities: Iterable[str]
) -> QueryResult:
    state: NativeRectangleState | None = getattr(renderer, "rectangle_state", None)
    frame = state.frame if state is not None else None
    layout = renderer.consumed_layout_snapshot
    result = check_rectangle_request(scene, layout, frame, request, capabilities)
    if result is not None and result.status not in (QueryStatus.OUTSIDE_PANEL, QueryStatus.MISS):
        return result

    assert state is not None and frame is not None and layout is not None

    def stale(queued: bool = False) -> bool:
        return (
            renderer.rectangle_state is not state
            or renderer._closed
            or state.scene is not scene
            or state.layout is not layout
            or renderer.panel is not state.panel
            or any(
                run >= len(renderer.rectangle_handles.get(v.id, ()))
                or renderer.rectangle_handles[v.id][run] is not handle
                for (_, v, run), handle in zip(state.frame.operations, state.handles, strict=True)
            )
            or renderer.consumed_layout_snapshot is not layout
            or renderer.live_layout_stale
            or _frame(renderer, request.panel_id, state.revision, query_queued=queued)
            != state.native_frame
        )

    if stale():
        return frame.result(request, QueryStatus.STALE, "rectangle frame changed")
    if result is not None:
        return result

    def fail(reason: str) -> QueryResult:
        return frame.result(request, QueryStatus.FAILED, reason)

    dvz = renderer.dvz
    pixels = rectangle_pixels(renderer, layout, request.coordinate)
    if stale():
        return frame.result(request, QueryStatus.STALE, "rectangle frame changed before selection")
    if pixels is None:
        return frame.result(request, QueryStatus.UNSUPPORTED, "rectangle pixel mapping not proven")
    xy = pixels.sample
    token = secrets.randbits(63) or 1
    req = dvz.dvz_query_request()
    req.request_id = token
    req.target = DVZ_SCENE_TARGET_ITEM
    req.hit_policy = dvz.DVZ_QUERY_HIT_FRONTMOST
    req.profile = dvz.DVZ_QUERY_PROFILE_UNSUPPORTED
    if _panel_query(dvz, renderer.panel, *xy, req) != 0:
        return fail("rectangle query enqueue failed")
    renderer._render_offscreen_frame()
    raw = dvz.DvzQueryResult()
    polled = _scene_poll_query(dvz, renderer.scene, raw)
    if stale(queued=True):
        return frame.result(request, QueryStatus.STALE, "rectangle frame changed during selection")
    if not polled:
        return frame.result(request, QueryStatus.DROPPED, "rectangle query unresolved")
    if (
        raw.request_id != token
        or raw.scene_id != dvz.dvz_scene_id(renderer.scene)
        or raw.figure_id != dvz.dvz_figure_id(renderer.figure)
        or raw.panel_id != dvz.dvz_panel_id(renderer.panel)
        or raw.freshness_serial <= 0
    ):
        return fail("rectangle response identity mismatch")
    if raw.status == DVZ_QUERY_STATUS_STALE_DROPPED and not raw.hit:
        return frame.result(request, QueryStatus.DROPPED, "rectangle query discarded")
    if not pixels.matches(raw):
        return fail("rectangle response pixel mismatch")
    if raw.status == DVZ_QUERY_STATUS_MISS and not raw.hit:
        return frame.result(request, QueryStatus.MISS)
    if (
        raw.status != DVZ_QUERY_STATUS_HIT
        or not raw.hit
        or raw.resolved_target != DVZ_SCENE_TARGET_ITEM
        or raw.visual_family != DVZ_SCENE_VISUAL_FAMILY_PATH
        or raw.item_id != raw.resolved_id
        or not 0 <= raw.item_id <= 3
        or raw.visual_id not in state.native_ids
        or not raw.has_data_position
    ):
        return fail("unresolved rectangle edge identity or inverse")
    data = pixels.inverse(renderer, raw)
    if stale():
        return frame.result(request, QueryStatus.STALE, "rectangle frame changed during inverse")
    if data is None:
        return fail("rectangle native inverse mismatch")
    try:
        return frame.hit(scene, request, state.native_ids[raw.visual_id], raw.item_id, data)
    except (ValueError, TypeError):
        return fail("rectangle operation disagrees with committed scene")
