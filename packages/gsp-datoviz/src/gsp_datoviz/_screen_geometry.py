"""Shared resources and live scaling for data-anchored pixel geometry."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any
import numpy as np
from gsp.protocol import PrimitiveVisual, SegmentVisual, TextVisual
from .native_api import _set_visual_field
from ._state import DatovizV04Unsupported

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def bind_coverage(renderer: DatovizV04ProtocolRenderer, native: Any) -> None:
    """Bind the required glyph sampler once per scene, with constant full coverage."""
    atlas = getattr(renderer, "_coverage_field", None)
    if atlas is None:
        atlas = renderer._create_rgba8_sampled_field(np.full((1, 1, 4), 255, dtype=np.uint8), 1, 1)
        renderer._coverage_field = atlas
    if not _set_visual_field(renderer.dvz, native, "field", atlas):
        raise DatovizV04Unsupported("Datoviz glyph field binding failed")


def refresh_screen_geometry(renderer: DatovizV04ProtocolRenderer, visual: object) -> None:
    from ._marker_mesh import refresh_marker_mesh
    from .visual_lowering import refresh_anchored_strokes
    from ._text_box import refresh_decoration

    if isinstance(visual, PrimitiveVisual):
        refresh_marker_mesh(renderer, visual)
    elif isinstance(visual, SegmentVisual):
        refresh_anchored_strokes(renderer, visual)
    elif isinstance(visual, TextVisual) and (visual.box or visual.arrow):
        refresh_decoration(renderer, visual)
