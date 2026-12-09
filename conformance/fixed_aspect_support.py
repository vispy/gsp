"""Shared single-panel fixed-aspect (GSP-SCENE-019) scene for adapter tests."""

from __future__ import annotations

import numpy as np
from gsp.protocol import (
    AspectAdjustable,
    AspectPolicy,
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    PathVisual,
    View2D,
)

from conformance.p038_support import single_panel_scene

CANVAS = (640, 480)


def fixed_aspect_scene(
    adjustable: AspectAdjustable = AspectAdjustable.BOX,
    *,
    data_aspect: float = 1.0,
    anchor: tuple[float, float] = (0.5, 0.5),
    x_range: tuple[float, float] = (-3.0, 3.0),
    y_range: tuple[float, float] = (-3.0, 3.0),
):
    """A radius-3 circle in an equal-aspect view with bottom/left axes."""
    view = View2D(
        "view:aspect",
        "panel:main",
        x_range=x_range,
        y_range=y_range,
        aspect_policy=AspectPolicy.EQUAL,
        data_aspect=data_aspect,
        aspect_adjustable=adjustable,
        aspect_anchor=anchor,
    )
    t = np.linspace(0.0, 2.0 * np.pi, 129)
    circle = PathVisual(
        "visual:circle",
        np.stack([3.0 * np.cos(t), 3.0 * np.sin(t)], axis=1).astype(np.float32),
        (len(t),),
        np.asarray([[31, 119, 180, 255]], dtype=np.uint8),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    return single_panel_scene(
        id="scene:aspect",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(*CANVAS),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, label_text="x"),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, label_text="y"),
        ),
        visuals=(circle,),
    )
