"""GSP-SCENE-029 conformance scene: one log-x panel with explicit decade ticks."""

from __future__ import annotations

import numpy as np
from gsp import Scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisScale,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    TickSpec,
    TickSpecKind,
    View2D,
    VisualAttachment,
)

CANVAS = (480, 320)
DECADES = (1e-2, 1e-1, 1.0, 1e1, 1e2)


def log_x_scene(
    *, base: float = 10.0, nonpositive: str = "clip", tick_spec: TickSpec | None = None
) -> Scene:
    """y = log10(x) over x in [1e-2, 1e2] on a log x axis: a straight line on screen.

    The path starts at x = 0, outside the log domain, to exercise ``nonpositive``.
    ``tick_spec`` replaces the explicit decade ticks (GSP-SCENE-030 ``TickSpec.auto_log()``).
    """
    x = np.concatenate([[0.0], np.geomspace(1e-2, 1e2, 33)])
    with np.errstate(divide="ignore"):
        y = np.where(x > 0, np.log10(np.where(x > 0, x, 1.0)), -2.0)
    view = View2D(
        "view:log",
        "panel:log",
        x_range=(1e-2, 1e2),
        y_range=(-2.0, 2.0),
        x_scale=AxisScale.log(base=base, nonpositive=nonpositive),
    )
    path = PathVisual(
        "visual:log",
        np.stack([x, y], axis=1).astype(np.float32),
        (len(x),),
        np.asarray([[31, 119, 180, 255]], dtype=np.uint8),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    ticks = TickSpec(
        kind=TickSpecKind.EXPLICIT,
        explicit_values=DECADES,
        explicit_labels=("10⁻²", "10⁻¹", "10⁰", "10¹", "10²"),
        target_count=None,
    )
    if tick_spec is not None:
        ticks = tick_spec
    return Scene(
        "scene:log-x",
        (Panel("panel:log"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:log", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=(path,),
        views2d=(view,),
        attachments=(VisualAttachment(path.id, "panel:log", view.id),),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, tick_spec=ticks),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ),
        canvas_size=CanvasSize.pixel_exact(*CANVAS),
    )
