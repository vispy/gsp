"""Two stacked panels sharing x (GSP-SCENE-021) with hidden inner tick labels (GSP-SCENE-020)."""

from __future__ import annotations

import numpy as np
from gsp import Scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    View2D,
    View2DLink,
    VisualAttachment,
)

CANVAS = (640, 480)


def shared_x_scene(*, hide_top_labels: bool = True, linked: bool = True) -> Scene:
    """Top and bottom panels with equal x ranges; the top x guide hides its tick labels."""
    x = np.linspace(0.0, 10.0, 64)
    views = (
        View2D("view:top", "panel:top", x_range=(0.0, 10.0), y_range=(-1.2, 1.2)),
        View2D("view:bottom", "panel:bottom", x_range=(0.0, 10.0), y_range=(-2.5, 2.5)),
    )
    visuals = tuple(
        PathVisual(
            f"visual:{name}",
            np.stack([x, amplitude * np.sin(x)], axis=1).astype(np.float32),
            (len(x),),
            np.asarray([[31, 119, 180, 255]], dtype=np.uint8),
            2.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for name, amplitude in (("top", 1.0), ("bottom", 2.0))
    )
    guides = []
    for view in views:
        top = view.panel_id == "panel:top"
        guides += [
            AxisGuide(
                f"guide:{view.panel_id}:x",
                view.id,
                AxisDimension.X,
                AxisSide.BOTTOM,
                label_text=None if top else "time",
                tick_labels_visible=not (top and hide_top_labels),
            ),
            AxisGuide(f"guide:{view.panel_id}:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ]
    return Scene(
        "scene:shared-x",
        (Panel("panel:top"), Panel("panel:bottom")),
        ExplicitPanelLayoutV1(
            (
                PanelPlacement("panel:top", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 0.5)),
                PanelPlacement("panel:bottom", NormalizedRenderTargetRect(0.0, 0.5, 1.0, 0.5)),
            )
        ),
        visuals=visuals,
        views2d=views,
        attachments=tuple(
            VisualAttachment(visual.id, view.panel_id, view.id)
            for visual, view in zip(visuals, views)
        ),
        axis_guides=tuple(guides),
        canvas_size=CanvasSize.pixel_exact(*CANVAS),
        view2d_links=(
            (View2DLink("link:x", ("view:top", "view:bottom"), AxisDimension.X),) if linked else ()
        ),
    )
