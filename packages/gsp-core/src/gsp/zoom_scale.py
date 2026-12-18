"""Opt-in per-draw diameter scaling for linear two-dimensional DATA views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .protocol import PointVisual, MarkerVisual, View2D
    from .scene import Scene
import math

ZOOM_SCALE_CAPABILITY = "visual.diameter_zoom_scale.v1"


@dataclass(frozen=True, slots=True)
class ZoomScale:
    zoom_scale: float = 0.0
    min_scale: float = 0.5
    max_scale: float = 4.0
    home_spans: tuple[float, float] = (2.0, 2.0)

    def __post_init__(self) -> None:
        if not isinstance(self.home_spans, tuple):
            raise TypeError("home_spans must be an immutable tuple")
        if not all(math.isfinite(x) for x in (self.zoom_scale, self.min_scale, self.max_scale)):
            raise ValueError("zoom scale must be finite")
        if not 0 < self.min_scale <= 1 <= self.max_scale:
            raise ValueError("zoom scale bounds must contain identity")
        if len(self.home_spans) != 2 or any(
            not math.isfinite(x) or x <= 0 for x in self.home_spans
        ):
            raise ValueError("home spans must be two positive finite spans")

    def evaluate(self, spans: tuple[float, float]) -> float:
        if len(spans) != 2 or any(not math.isfinite(x) or x <= 0 for x in spans):
            raise ValueError("current spans must be two positive finite spans")
        logmag = sum(math.log(h) - math.log(c) for h, c in zip(self.home_spans, spans)) / 2
        return math.exp(
            min(math.log(self.max_scale), max(math.log(self.min_scale), self.zoom_scale * logmag))
        )


def diameter_scale(visual: PointVisual | MarkerVisual, view: View2D | None) -> float:
    rule = visual.zoom_scale
    if rule.zoom_scale == 0:
        return 1.0
    from .protocol import CoordinateSpace

    if (
        view is None
        or view.projection is not None
        or visual.coordinate_space is not CoordinateSpace.DATA
        or visual.positions.shape[1] != 2
        or visual.transform is not None
        or view.x_scale.kind.value != "linear"
        or view.y_scale.kind.value != "linear"
    ):
        raise ValueError("zoom scaling requires an untransformed linear 2D DATA view")
    return rule.evaluate(
        (abs(view.x_range[1] - view.x_range[0]), abs(view.y_range[1] - view.y_range[0]))
    )


def has_zoom_scale(scene: Scene) -> bool:
    from .protocol import PointVisual, MarkerVisual

    return any(
        isinstance(v, (PointVisual, MarkerVisual)) and v.zoom_scale.zoom_scale != 0
        for v in scene.visuals
    )


def validate_zoom_scale_scene(scene: Scene) -> None:
    """Reject unsupported topology before an adapter creates resources."""
    if not has_zoom_scale(scene):
        return
    from .protocol import AspectAdjustable, PointVisual, MarkerVisual, MarkerSymbol

    if len(scene.views2d) != 1 or scene.views3d or len(scene.panels) != 1 or scene.view2d_links:
        raise ValueError("zoom scaling requires one unlinked 2D view and panel")
    view = scene.views2d[0]
    if view.box_aspect is not None or (
        view.fixed_aspect and view.aspect_adjustable is not AspectAdjustable.DATALIM
    ):
        raise ValueError("zoom scaling requires automatic aspect or adjustable data limits")
    for visual in scene.visuals:
        if isinstance(visual, (PointVisual, MarkerVisual)) and visual.zoom_scale.zoom_scale:
            if isinstance(visual, MarkerVisual) and isinstance(visual.shape, MarkerSymbol):
                raise ValueError("zoom scaling supports builtin marker shapes only")
            diameter_scale(visual, view)
