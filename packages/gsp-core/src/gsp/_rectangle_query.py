"""Common request validation and committed identity checks for rectangle providers."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import TypedDict, Unpack
from .scene import Scene
from .protocol import ResolvedLayoutSnapshot, LogicalPixelRect
import math
from .protocol import (
    PathVisual,
    PathCoverage,
    PathRectangleHit,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryPayload,
    QueryRequest,
    QueryResult,
    QueryScope,
    QueryStatus,
    negotiate_path_rectangle_capabilities,
)
from .protocol.ids import new_id


class _HitFields(TypedDict, total=False):
    visual_id: str
    visual_family: str
    item_id: int
    data_coordinate: tuple[float, float]
    value: PathRectangleHit


@dataclass(frozen=True, slots=True)
class RectangleFrame:
    """One exact rendered generation of a consumed, guide-free scene."""

    scene_id: str
    panel_id: str
    layout_snapshot_id: str
    view_snapshot_id: str
    operations: tuple[tuple[int, PathVisual, int], ...]

    @classmethod
    def from_scene(
        cls, scene: Scene, layout: ResolvedLayoutSnapshot | None
    ) -> RectangleFrame | None:
        if (
            layout is None
            or len(scene.panels) != 1
            or len(scene.views2d) != 1
            or any(
                (
                    scene.axis_guides,
                    scene.panel_text_guides,
                    scene.figure_title_guides,
                    scene.colorbar_guides,
                    scene.legend_guides,
                    scene.axis_domains,
                    scene.figure_layers,
                    scene.polar_axis_guides,
                    scene.axes3d_guides,
                )
            )
        ):
            return None
        panel = scene.panels[0].id
        if layout.only_panel().panel_id != panel:
            return None
        visuals = {v.id: v for v in scene.visuals}
        if any(
            type(v) is not PathVisual or v.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE
            for v in visuals.values()
        ):
            return None
        operations: list[tuple[int, PathVisual, int]] = []
        for i, attachment in sorted(enumerate(scene.attachments), key=lambda x: x[1].z_order):
            if not attachment.visible:
                continue
            v = visuals[attachment.visual_id]
            if attachment.panel_id != panel or attachment.view_id != scene.views2d[0].id:
                return None
            assert isinstance(v, PathVisual)
            operations.extend((i, v, j) for j in range(len(v.paint_operations)))
        if not operations:
            return None
        return cls(scene.id, panel, layout.snapshot_id, new_id("view:rectangle"), tuple(operations))

    def result(
        self,
        request: QueryRequest,
        status: QueryStatus,
        message: str | None = None,
        **fields: Unpack[_HitFields],
    ) -> QueryResult:
        return QueryResult(
            request.id,
            status,
            status is QueryStatus.HIT,
            (float(request.coordinate[0]), float(request.coordinate[1])),
            diagnostic=message,
            layout_snapshot_id=self.layout_snapshot_id,
            view_snapshot_id=self.view_snapshot_id,
            **fields,
        )

    def hit(
        self,
        scene: Scene,
        request: QueryRequest,
        ordinal: int,
        edge: int,
        data: tuple[float, float],
    ) -> QueryResult:
        if type(ordinal) is not int or not 0 <= ordinal < len(self.operations):
            raise ValueError("unrecognized rectangle operation")
        attachment_index, v, run = self.operations[ordinal]
        attachment = scene.attachments[attachment_index]
        op = v.paint_operations[run]
        primary = scene.primary_view_for_panel(self.panel_id)
        if (
            scene.id != self.scene_id
            or attachment.panel_id != self.panel_id
            or request.panel_id != self.panel_id
            or attachment.visual_id != v.id
            or primary is None
            or primary.id != attachment.view_id
            or not any(w is v for w in scene.visuals)
            or op.first_run != run
            or op.run_count != 1
            or not attachment.visible
            or v.colors is None
            or not v.colors[run, 3]
        ):
            raise ValueError("unresolved or invisible rectangle operation")
        value = PathRectangleHit(attachment_index, v.paint_revision, op.source_id, run, edge)
        return self.result(
            request,
            QueryStatus.HIT,
            visual_id=v.id,
            visual_family="path",
            item_id=value.item_id,
            data_coordinate=(float(data[0]), float(data[1])),
            value=value,
        )


def check_rectangle_request(
    scene: Scene,
    layout: ResolvedLayoutSnapshot | None,
    frame: RectangleFrame | None,
    request: QueryRequest,
    capabilities: Iterable[str],
) -> QueryResult | None:
    """Return a refusal or geometric miss, or pass on to the actual provider selector."""
    valid_coordinate = False
    if type(request.coordinate) is tuple and len(request.coordinate) == 2:
        try:
            valid_coordinate = all(
                type(v) in (float, int) and math.isfinite(v) for v in request.coordinate
            )
        except OverflowError:
            pass
    if (
        type(request) is not QueryRequest
        or not valid_coordinate
        or type(request.id) is not str
        or type(request.panel_id) is not str
        or type(request.coordinate_space) is not QueryCoordinateSpace
        or type(request.scope) is not QueryScope
        or type(request.hit_policy) is not QueryHitPolicy
        or type(request.freshness_policy) is not str
        or type(request.requested_payload) is not tuple
        or any(type(p) is not QueryPayload for p in request.requested_payload)
        or len(set(request.requested_payload)) != len(request.requested_payload)
        or type(request.requested_extension_payload_kinds) is not tuple
        or any(type(k) is not str for k in request.requested_extension_payload_kinds)
        or any(
            x is not None and type(x) is not str
            for x in (request.layout_snapshot_id, request.view_snapshot_id)
        )
    ):
        return QueryResult(
            request.id,
            QueryStatus.INVALID,
            False,
            (0.0, 0.0)
            if not valid_coordinate
            else (float(request.coordinate[0]), float(request.coordinate[1])),
            diagnostic="invalid rectangle query request",
        )
    if (
        frame is None
        or layout is None
        or request.panel_id != frame.panel_id
        or request.coordinate_space is not QueryCoordinateSpace.PANEL
        or request.scope is not QueryScope.DATA
        or request.hit_policy is not QueryHitPolicy.FRONTMOST
        or request.freshness_policy != "latest"
        or request.requested_extension_payload_kinds
        or set(request.requested_payload)
        != {QueryPayload.IDENTITY, QueryPayload.COORDINATE, QueryPayload.VALUE}
        or negotiate_path_rectangle_capabilities(scene, capabilities, query=True)
    ):
        return QueryResult(
            request.id,
            QueryStatus.UNSUPPORTED,
            False,
            (float(request.coordinate[0]), float(request.coordinate[1])),
            diagnostic="rectangle queries require an isolated rectangle panel, explicit layout and qualified payload",
        )
    if (
        layout.snapshot_id != frame.layout_snapshot_id
        or request.layout_snapshot_id != frame.layout_snapshot_id
        or request.view_snapshot_id != frame.view_snapshot_id
    ):
        return frame.result(
            request, QueryStatus.STALE, "rectangle query requires both current frame identities"
        )
    # The generic layout classifier includes both far edges. ITEM sampling
    # instead assigns each physical cell to exactly one half-open rectangle.
    x, y = request.coordinate

    def inside(rect: LogicalPixelRect) -> bool:
        return rect.x <= x < rect.x + rect.width and rect.y <= y < rect.y + rect.height

    panel = layout.only_panel()
    if not inside(panel.panel_rect_px):
        return frame.result(request, QueryStatus.OUTSIDE_PANEL)
    if not inside(panel.plot_rect_px):
        return frame.result(request, QueryStatus.MISS)
    return None


def check_paint_replacement(current: Scene, previous: Scene | None) -> tuple[bool, bool]:
    """Treat a rectangle replacement as a complete candidate, never a partial path edit."""
    from .protocol import prepare_path_rectangle_replacement

    def rectangles(scene: Scene) -> dict[str, PathVisual]:
        return {
            v.id: v
            for v in scene.visuals
            if isinstance(v, PathVisual) and v.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE
        }

    active = rectangles(current)
    prior = rectangles(previous) if previous is not None else {}
    for visual in current.visuals:
        if visual.id not in prior:
            continue
        if visual.id not in active:
            raise ValueError("retained rectangle cannot change paint profile")
        if visual is not prior[visual.id]:
            assert previous is not None
            prepare_path_rectangle_replacement(previous, active[visual.id])
    return bool(active), bool(prior)
