"""Conservative native picking profile for zoom-scaled circular points."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

from gsp import Scene
from gsp.protocol import (
    PointVisual,
    CoordinateSpace,
    QueryRequest,
    QueryScope,
    QueryCoordinateSpace,
    QueryPayload,
    QueryHitPolicy,
)

CAPABILITY = "query.points.zoom_scale.identity.v1"


def diagnostic(
    scene: Scene, request: QueryRequest, renderer: DatovizV04ProtocolRenderer
) -> str | None:
    """Identity-only, frontmost native disc picking; other profiles remain explicit."""
    if (
        request.scope is not QueryScope.DATA
        or request.coordinate_space is not QueryCoordinateSpace.PANEL
        or request.hit_policy is not QueryHitPolicy.FRONTMOST
        or request.requested_payload != (QueryPayload.IDENTITY,)
        or request.requested_extension_payload_kinds
    ):
        return "scaled point picking requires DATA scope, PANEL pixels and frontmost identity only"
    if (
        len(scene.visuals) != 1
        or len(scene.views2d) != 1
        or scene.figure_layers
        or scene.axis_guides
        or scene.panel_text_guides
        or scene.colorbar_guides
    ):
        return "scaled point picking requires one point visual without guides or other occluders"
    if scene.views2d[0].constrains_plot_box:
        return "scaled point picking requires automatic aspect"
    visual = scene.visuals[0]
    if (
        not isinstance(visual, PointVisual)
        or visual.coordinate_space is not CoordinateSpace.DATA
        or visual.positions.shape[1] != 2
        or visual.transform is not None
        or visual.blend != "source_over"
        or visual.color_encoding is not None
    ):
        return "scaled point picking supports ordinary direct-color 2D DATA points only"
    record = renderer._scaled_point_query_draws.get(visual.id)
    if (
        renderer._closed
        or record is None
        or record[0] is not visual
        or renderer.visuals.get(visual.id) is not record[1]
    ):
        return "scaled point picking has no matching uploaded draw validation"
    if record[2] is not None:
        return record[2]
    attachment = scene.attachment_for_visual(visual.id)
    if not attachment.visible or request.panel_id != attachment.panel_id:
        return "scaled point picking requires the visible point attachment panel"
    return None


def certify_uploaded_draw(
    renderer: DatovizV04ProtocolRenderer, visual: PointVisual, native: Any
) -> None:
    """Publish eligibility only after upload succeeds, bound to immutable semantic/native identities."""
    if not visual.zoom_scale.zoom_scale:
        return
    reason = None
    if (
        visual.colors is None
        or np.any(visual.colors[:, 3] != 255)
        or np.any(np.asarray(visual.sizes) <= 0)
    ):
        reason = "scaled point picking requires opaque colors and strictly positive diameters"
    renderer._scaled_point_query_draws[visual.id] = (visual, native, reason)
