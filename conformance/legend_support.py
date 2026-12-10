"""Shared single-panel legend scene for guide.legend.v1 adapter tests."""

from __future__ import annotations

import numpy as np
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    LegendEntry,
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    LegendLayout,
    LegendLocation,
    LegendMarker,
    MarkerShape,
    PathVisual,
    View2D,
)

from conformance.p038_support import single_panel_scene

RED = (0.84, 0.15, 0.16, 1.0)
BLUE = (0.12, 0.47, 0.71, 1.0)
GREEN = (0.17, 0.63, 0.17, 1.0)


def legend_scene(
    location: LegendLocation = LegendLocation.UPPER_RIGHT,
    title: str | None = None,
    layout: LegendLayout | None = None,
):
    """Two plotted lines and a legend with a line, a line+marker and a patch entry."""
    view = View2D("view:legend", "panel:main", x_range=(0.0, 10.0), y_range=(-1.0, 1.0))
    x = np.linspace(0.0, 10.0, 64)
    visuals = tuple(
        PathVisual(
            f"visual:{name}",
            np.stack([x, offset * np.sin(x)], axis=1).astype(np.float32),
            (len(x),),
            np.asarray([[round(c * 255) for c in rgba]], dtype=np.uint8),
            2.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for name, offset, rgba in (("a", 0.2, RED), ("b", 0.1, BLUE))
    )
    legend = LegendGuide(
        "guide:legend",
        view.panel_id,
        (
            LegendEntry("first", LegendHandle(LegendHandleKind.LINE, RED, 2.0), ("visual:a",)),
            LegendEntry(
                "second",
                LegendHandle(
                    LegendHandleKind.LINE,
                    BLUE,
                    2.0,
                    marker=LegendMarker(MarkerShape.DISC, 8.0, BLUE),
                ),
                ("visual:b",),
            ),
            LegendEntry("third", LegendHandle(LegendHandleKind.PATCH, GREEN), ("visual:a",)),
        ),
        location=location,
        title=title,
        layout=layout if layout is not None else LegendLayout(),
    )
    return single_panel_scene(
        id="scene:legend",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(640, 480),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ),
        visuals=visuals,
        legend_guides=(legend,),
    )
