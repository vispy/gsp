"""Configure circular marker selection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gsp.protocol import MarkerVisual, PointVisual, StockMarkerBatchV1

from ._state import DVZ_QUERY_CAPABILITY_ITEM
from .native_api import _require_datoviz_success

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def configure_marker_pick(
    renderer: DatovizV04ProtocolRenderer,
    visual: MarkerVisual | PointVisual | StockMarkerBatchV1,
    handle: Any,
) -> None:
    """The atlas frame is larger than the symbol's requested diameter."""
    configure = getattr(getattr(renderer, "dvz", None), "dvz_marker_set_pick_radius", None)
    if not callable(configure):
        return
    scale = 1.0
    if isinstance(visual, MarkerVisual) and visual.symbol and visual.symbol.kind == "path":
        from ._distance_marker import _bound_keys

        _, half_frame, _ = _bound_keys(renderer)[visual.id]
        scale = 1.0 / (2 * half_frame)
    _require_datoviz_success(
        configure(handle, renderer.marker_pick_radius_px, scale),
        "Datoviz marker query radius configuration failed",
    )
    _require_datoviz_success(
        renderer.dvz.dvz_visual_set_query_capabilities(handle, DVZ_QUERY_CAPABILITY_ITEM),
        "Datoviz marker item query configuration failed",
    )
