"""Shared ARCH-AXES-2 fixtures: a View2D with a twin domain, sides and a secondary axis.

The canonical scene follows the native acceptance smoke:
- the primary X range is ``[0, 360]`` degrees and the primary Y range ``[0, 10]``;
- a right twin Y domain is log over ``[1, 1e4]``;
- a top secondary X axis shows radians (an affine converter, ``x * pi / 180``).
Red markers bind to the primary domains, green markers to the twin Y domain.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
from gsp.protocol import (
    AxisConverter,
    AxisDimension,
    AxisDomain,
    AxisGuide,
    AxisScale,
    AxisSide,
    CanvasSize,
    ConverterStep,
    CoordinateSpace,
    PointVisual,
    TickSpec,
    TickSpecKind,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene

from conformance.p038_support import single_panel_scene

X_RANGE = (0.0, 360.0)
Y_RANGE = (0.0, 10.0)
TWIN_RANGE = (1.0, 1.0e4)
DEG_TO_RAD = AxisConverter((ConverterStep.affine(math.pi / 180.0),))
PRIMARY_POINTS = np.array([[90.0, 2.5], [180.0, 5.0], [300.0, 8.0]], dtype=np.float64)
TWIN_POINTS = np.array([[45.0, 10.0], [270.0, 100.0], [330.0, 3000.0]], dtype=np.float64)
RED = (230, 30, 30, 255)
GREEN = (20, 200, 40, 255)


def axes2_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(
        id="view:axes2", panel_id="panel:main", x_range=X_RANGE, y_range=Y_RANGE
    )
    fields.update(overrides)
    return View2D(**fields)


def twin_domain(view: View2D, **overrides: Any) -> AxisDomain:
    fields: dict[str, Any] = dict(
        id="domain:y2",
        view_id=view.id,
        dimension=AxisDimension.Y,
        range=TWIN_RANGE,
        scale=AxisScale.log(),
    )
    fields.update(overrides)
    return AxisDomain(**fields)


def _points(
    visual_id: str, positions: np.ndarray, rgba: tuple[int, int, int, int], size: float
) -> PointVisual:
    return PointVisual(
        id=visual_id,
        positions=positions,
        colors=np.tile(np.array(rgba, dtype=np.uint8), (len(positions), 1)),
        sizes=float(size),
        coordinate_space=CoordinateSpace.DATA,
    )


def axes2_guides(
    view: View2D,
    domain: AxisDomain | None,
    *,
    secondary: bool = True,
    x_side: AxisSide = AxisSide.BOTTOM,
    y_side: AxisSide = AxisSide.LEFT,
    twin_guide: bool = True,
    secondary_converter: AxisConverter = DEG_TO_RAD,
) -> tuple[AxisGuide, ...]:
    guides = [
        AxisGuide("guide:x", view.id, AxisDimension.X, x_side, label_text="degrees"),
        AxisGuide("guide:y", view.id, AxisDimension.Y, y_side, label_text="temperature"),
    ]
    if domain is not None and twin_guide:
        guides.append(
            AxisGuide(
                "guide:y2",
                view.id,
                AxisDimension.Y,
                AxisSide.RIGHT if y_side is AxisSide.LEFT else AxisSide.LEFT,
                label_text="pressure",
                domain_id=domain.id,
                tick_spec=(
                    TickSpec(kind=TickSpecKind.AUTO_LOG_V1)
                    if not domain.scale.is_linear
                    else TickSpec()
                ),
            )
        )
    if secondary:
        guides.append(
            AxisGuide(
                "guide:x2",
                view.id,
                AxisDimension.X,
                AxisSide.TOP if x_side is AxisSide.BOTTOM else AxisSide.BOTTOM,
                label_text="radians",
                converter=secondary_converter,
            )
        )
    return tuple(guides)


def axes2_scene(
    *,
    view: View2D | None = None,
    domain: AxisDomain | None | bool = True,
    secondary: bool = True,
    canvas_size: CanvasSize | None = None,
    point_size_px: float = 12.0,
    primary_points: np.ndarray = PRIMARY_POINTS,
    twin_points: np.ndarray = TWIN_POINTS,
    guides: tuple[AxisGuide, ...] | None = None,
    **guide_options: Any,
) -> Scene:
    """The canonical twin + secondary scene (``domain=False`` drops the twin)."""
    view = view if view is not None else axes2_view()
    twin = twin_domain(view) if domain is True else (domain or None)
    visuals = [_points("visual:primary", primary_points, RED, point_size_px)]
    attachments = [VisualAttachment("visual:primary", view.panel_id, view.id)]
    if twin is not None:
        visuals.append(_points("visual:twin", twin_points, GREEN, point_size_px))
        attachments.append(
            VisualAttachment(
                "visual:twin",
                view.panel_id,
                view.id,
                x_domain_id=twin.id if twin.dimension is AxisDimension.X else None,
                y_domain_id=twin.id if twin.dimension is AxisDimension.Y else None,
            )
        )
    return single_panel_scene(
        id="scene:axes2",
        view2d=view,
        visuals=tuple(visuals),
        attachments=tuple(attachments),
        axis_domains=(twin,) if twin is not None else (),
        axis_guides=(
            guides
            if guides is not None
            else axes2_guides(view, twin, secondary=secondary, **guide_options)
        ),
        canvas_size=canvas_size or CanvasSize.pixel_exact(640, 480),
    )


# Native AX2-02 case (Datoviz 9034b96de): 1/x over a log parent [0.02, 1] has decade majors
# 1 and 10 (Matplotlib's secondary_axis uses 'functionlog' over a log parent).
LOG_PARENT_RANGE = (0.02, 1.0)
LOG_PARENT_DECADES = (1.0, 10.0)


def log_parent_secondary_scene(**overrides: Any) -> Scene:
    """A reciprocal secondary over a log X parent; the primary X guide uses auto-log ticks."""
    view = axes2_view(x_range=LOG_PARENT_RANGE, x_scale=AxisScale.log())
    guides = tuple(
        replace(g, tick_spec=TickSpec(kind=TickSpecKind.AUTO_LOG_V1)) if g.id == "guide:x" else g
        for g in axes2_guides(
            view, None, secondary_converter=AxisConverter((ConverterStep.reciprocal(1.0),))
        )
    )
    fields: dict[str, Any] = dict(
        view=view,
        domain=False,
        guides=guides,
        primary_points=np.array([[0.05, 5.0], [0.5, 15.0]]),
    )
    fields.update(overrides)
    return axes2_scene(**fields)
