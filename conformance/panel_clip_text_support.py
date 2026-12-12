"""One 2D panel with DATA or AXES text near the right plot edge (GSP-SCENE-026 PANEL clip)."""

from __future__ import annotations

import numpy as np
from gsp import Scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    ClipScope,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    TextVisual,
    View2D,
    VisualAttachment,
)

CANVAS = (480, 320)


def edge_text_scene(
    clip_scope: ClipScope = ClipScope.PANEL, *, space: CoordinateSpace = CoordinateSpace.DATA
) -> Scene:
    """Long text anchored at 95% of the plot width runs past the plot's right edge."""
    view = View2D("view:main", "panel:main", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
    x = np.linspace(0.0, 10.0, 16)
    line = PathVisual(
        "visual:line",
        np.stack([x, 0.5 + 0.0 * x], axis=1).astype(np.float32),
        (len(x),),
        np.asarray([[31, 119, 180, 255]], dtype=np.uint8),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    text = TextVisual(
        "visual:text",
        ("WWWWWWWW",),
        np.asarray([[9.5 if space is CoordinateSpace.DATA else 0.95, 0.8]], dtype=np.float64),
        space,
        rgba=np.asarray([[200, 0, 0, 255]], dtype=np.uint8),
        font_size_px=24.0,
    )
    return Scene(
        "scene:edge-text",
        (Panel("panel:main"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=(line, text),
        views2d=(view,),
        attachments=(
            VisualAttachment("visual:line", "panel:main", "view:main"),
            VisualAttachment(
                "visual:text",
                "panel:main",
                None if space is CoordinateSpace.NDC else "view:main",
                clip_scope=clip_scope,
            ),
        ),
        axis_guides=(
            AxisGuide("guide:x", "view:main", AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide("guide:y", "view:main", AxisDimension.Y, AxisSide.LEFT),
        ),
        canvas_size=CanvasSize.pixel_exact(*CANVAS),
    )
