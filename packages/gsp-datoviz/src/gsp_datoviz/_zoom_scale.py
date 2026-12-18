"""Scalar-only native retained updates; no array upload or artist reconstruction."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from gsp.zoom_scale import diameter_scale
from gsp.protocol import PointVisual, MarkerVisual, View2D

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer
from gsp.protocol import MarkerSymbol
from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success


def prepare_scale(
    renderer: DatovizV04ProtocolRenderer, visual: PointVisual | MarkerVisual, family: str
) -> float:
    scale = diameter_scale(visual, renderer.view)
    if visual.zoom_scale.zoom_scale:
        if isinstance(getattr(visual, "shape", None), MarkerSymbol):
            raise DatovizV04Unsupported("zoom scale does not support custom marker symbols")
        if not callable(getattr(renderer.dvz, f"dvz_{family}_set_size_scale", None)):
            raise DatovizV04Unsupported("runtime lacks per-draw diameter zoom scale capability")
    return scale


def retain_scale(
    renderer: DatovizV04ProtocolRenderer,
    visual: PointVisual | MarkerVisual,
    native: Any,
    family: str,
    scale: float,
) -> None:
    if not visual.zoom_scale.zoom_scale:
        return
    setter = getattr(renderer.dvz, f"dvz_{family}_set_size_scale")
    _require_datoviz_success(setter(native, scale), "native diameter scale update rejected")
    renderer._diameter_scale_draws[visual.id] = (visual, native, setter)


def update_scales(renderer: DatovizV04ProtocolRenderer, view: View2D) -> None:
    draws = getattr(renderer, "_diameter_scale_draws", {})
    updates = [
        (native, setter, diameter_scale(visual, view)) for visual, native, setter in draws.values()
    ]
    try:
        for native, setter, scale in updates:
            _require_datoviz_success(setter(native, scale), "native diameter scale update rejected")
    except Exception:
        # A previous draw may already have changed: do not expose partial state.
        renderer.close()
        raise
