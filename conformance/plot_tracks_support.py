"""Fixed and weighted source plot intent for offscreen provider tests."""

import math

import numpy as np
from gsp.protocol import (
    AxisConverter,
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    FigureTitleGuide,
    FigureTitleGuideStyle,
    NormalizedRenderTargetRect,
    Panel,
    PlotTrackLayoutV1,
    TextAnchorX,
    TextAnchorY,
    TextVisual,
    TickSpec,
    TickSpecKind,
    TrackBoxV1,
    TrackCellV1,
    TrackKind,
    TrackReserveV1,
    TrackTargetV1,
    TrackV1,
    VisualAttachment,
    View2D,
)
from gsp.protocol.axis_converters import ConverterStep
from gsp.scene import Scene, track_request_for_scene


def candidate(weighted=False, width=600, height=600, dpi=100, stroke=1.0):
    p, w = TrackKind.FIXED_PT, TrackKind.WEIGHT
    columns = (
        ((w, 1.5), (p, 36), (w, 1), (w, 0.5)) if weighted else ((p, 72), (p, 36), (p, 108), (p, 36))
    )
    rows = ((w, 1.5), (p, 36), (w, 1)) if weighted else ((p, 72), (p, 36), (p, 108))
    spans = ((2, 3, 0, 1), (0, 1, 0, 1), (0, 1, 2, 3), (2, 3, 2, 4))
    layout = PlotTrackLayoutV1(
        "layout",
        0,
        NormalizedRenderTargetRect(0.1, 0.1, 0.8, 0.8),
        tuple(TrackV1(*v) for v in columns),
        tuple(TrackV1(*v) for v in rows),
        tuple(TrackCellV1(f"p{i}", *span, f"source:{i}") for i, span in enumerate(spans)),
    )
    views = tuple(View2D(f"v{i}", f"p{i}", x_range=(0, 1), y_range=(0, 1)) for i in range(4))
    visuals = tuple(
        TextVisual(
            f"text:{i}",
            (f"Panel {i + 1}",),
            np.array([[0.5, 0.5]], np.float64),
            CoordinateSpace.AXES,
            rgba=np.array([0, 0, 0, 255], np.uint8),
            font_size_px=14.0,
            anchor_x=TextAnchorX.CENTER,
            anchor_y=TextAnchorY.BASELINE,
            offset_px=np.zeros((1, 2), np.float64),
        )
        for i in range(4)
    )
    guides = []
    for i, view in enumerate(views):
        for side in AxisSide:
            horizontal = side is AxisSide.TOP or side is AxisSide.BOTTOM
            opposite = side is AxisSide.TOP or side is AxisSide.RIGHT
            guides.append(
                AxisGuide(
                    f"guide:{i}:{side.value}",
                    view.id,
                    AxisDimension.X if horizontal else AxisDimension.Y,
                    side,
                    tick_spec=TickSpec(TickSpecKind.NONE, target_count=None),
                    style=AxisGuideStyle(
                        spine_width_px=float(stroke), spine_rgba=(0.0, 0.0, 0.0, 1.0)
                    ),
                    tick_marks_visible=False,
                    tick_labels_visible=False,
                    converter=AxisConverter((ConverterStep.affine(1.0),)) if opposite else None,
                )
            )
    title = FigureTitleGuide(
        "title",
        "Measured stock tracks",
        NormalizedRenderTargetRect(0, 0, 1, 0.05),
        style=FigureTitleGuideStyle(font_size_px=18.0, color_rgba=(0.0, 0.0, 0.0, 1.0)),
    )
    scene = Scene(
        "scene",
        tuple(Panel(v.panel_id) for v in views),
        layout,
        visuals=visuals,
        views2d=views,
        attachments=tuple(VisualAttachment(v.id, f"p{i}", f"v{i}") for i, v in enumerate(visuals)),
        axis_guides=tuple(guides),
        figure_title_guides=(title,),
        canvas_size=CanvasSize.reference_px(width, height, reference_dpi=dpi),
    )
    target = TrackTargetV1(width, height, dpi, width, height, TrackBoxV1(0, 0, width, height))
    req = track_request_for_scene(
        scene,
        target,
        scene_revision=3,
        generation=7,
        view_revisions=tuple((v.id, 11) for v in views),
    )
    bands = tuple(TrackReserveV1(v.panel_id, *((math.ceil(stroke + 1),) * 4)) for v in views)
    return scene, req, bands
