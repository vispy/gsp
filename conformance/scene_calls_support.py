"""PLAN-BROWSER-1 stage-1 GSP scenes for the scene-call route (``output.scene_calls.v1``).

The three ``s1_*`` scenes are the 2D subset the stage-1 native, Node and browser parity runs
use. Their content is ported from the browser author's
``browser-scene-calls-claude-cr/probe/s1_scenes.py`` (sha256 ``c770a72a5035a1e8``), so the
packets exported here can be compared with that evidence. ``grid_scene`` adds the
GSP-SCENE-037 placements the route must accept when equivalent and otherwise refuse.
"""

from __future__ import annotations

import numpy as np
from gsp import Scene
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
    LegendLocation,
    LegendMarker,
    MarkerShape,
    MarkerVisual,
    MinorTickSpec,
    PanelTextGuide,
    PanelTextRole,
    PathVisual,
    PointVisual,
    SegmentVisual,
    TextVisual,
    TickSpec,
    View2D,
    VisualAttachment,
)

from conformance.p038_support import single_panel_scene
from conformance.view_scale_support import log_x_scene

RED = (0.84, 0.15, 0.16, 1.0)
BLUE = (0.12, 0.47, 0.71, 1.0)
GREEN = (0.17, 0.63, 0.17, 1.0)


def _rgba(color: tuple[float, ...]) -> np.ndarray:
    return np.asarray([[round(v * 255) for v in color]], dtype=np.uint8)


def s1_full_scene() -> Scene:
    """One 640x480 panel: points, markers, segments, two paths, text, axes, title, legend."""
    view = View2D("view:s1", "panel:main", x_range=(0.0, 10.0), y_range=(-1.5, 1.5))
    x = np.linspace(0.0, 10.0, 96)
    paths = tuple(
        PathVisual(
            f"visual:{name}",
            np.stack([x, amplitude * np.sin(x)], axis=1).astype(np.float32),
            (len(x),),
            _rgba(color),
            2.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for name, amplitude, color in (("sin", 1.0, RED), ("half", 0.5, BLUE))
    )
    px = np.linspace(0.5, 9.5, 10)
    points = PointVisual(
        "visual:points",
        np.stack([px, -1.2 + 0 * px], axis=1).astype(np.float32),
        np.repeat(_rgba(GREEN), len(px), axis=0),
        9.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    markers = MarkerVisual(
        "visual:markers",
        np.stack([px, 1.2 + 0 * px], axis=1).astype(np.float32),
        MarkerShape.DISC,
        np.repeat(_rgba(BLUE), len(px), axis=0),
        12.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    sx = np.linspace(1.0, 9.0, 5)
    segments = SegmentVisual(
        "visual:segments",
        np.stack([sx, -0.9 + 0 * sx], axis=1).astype(np.float32),
        np.stack([sx + 0.6, -0.6 + 0 * sx], axis=1).astype(np.float32),
        np.repeat(_rgba(RED), len(sx), axis=0),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    text = TextVisual(
        "visual:text",
        ("peak", "trough"),
        np.asarray([[1.6, 1.0], [4.7, -1.0]], dtype=np.float64),
        CoordinateSpace.DATA,
    )
    legend = LegendGuide(
        "guide:legend",
        view.panel_id,
        (
            LegendEntry("sine", LegendHandle(LegendHandleKind.LINE, RED, 2.0), ("visual:sin",)),
            LegendEntry(
                "half",
                LegendHandle(
                    LegendHandleKind.LINE,
                    BLUE,
                    2.0,
                    marker=LegendMarker(MarkerShape.DISC, 8.0, BLUE),
                ),
                ("visual:half",),
            ),
        ),
        location=LegendLocation.UPPER_RIGHT,
    )
    title = PanelTextGuide(
        "guide:title", view.panel_id, PanelTextRole.TITLE, "Scene calls, stage 1"
    )
    return single_panel_scene(
        id="scene:s1",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(640, 480),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, label_text="time (s)"),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, label_text="amplitude"),
        ),
        visuals=(*paths, points, markers, segments, text),
        legend_guides=(legend,),
        panel_text_guides=(title,),
    )


def s1_log_scene() -> Scene:
    """Log-x panel with automatic Matplotlib-like log ticks (GSP-SCENE-030 auto-log)."""
    return log_x_scene(tick_spec=TickSpec.auto_log())


def s1_pick_scene() -> Scene:
    """640x480 picking panel with identity-pass families only (points, segments, one path).

    Markers and text have no composed identity pass in the engine, so this scene isolates the
    stage-1 click contract. Axis guides pad the plot rectangle, so clicks exercise the
    attachment-viewport query mapping.
    """
    view = View2D("view:pick", "panel:main", x_range=(0.0, 10.0), y_range=(-1.5, 1.5))
    x = np.linspace(0.0, 10.0, 96)
    path = PathVisual(
        "visual:sin",
        np.stack([x, np.sin(x)], axis=1).astype(np.float32),
        (len(x),),
        _rgba(RED),
        4.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    px = np.linspace(0.5, 9.5, 10)
    points = PointVisual(
        "visual:points",
        np.stack([px, -1.2 + 0 * px], axis=1).astype(np.float32),
        np.repeat(_rgba(GREEN), len(px), axis=0),
        14.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    sx = np.linspace(1.0, 9.0, 5)
    segments = SegmentVisual(
        "visual:segments",
        np.stack([sx, 1.0 + 0 * sx], axis=1).astype(np.float32),
        np.stack([sx + 0.6, 1.3 + 0 * sx], axis=1).astype(np.float32),
        np.repeat(_rgba(BLUE), len(sx), axis=0),
        6.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    return single_panel_scene(
        id="scene:s1pick",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(640, 480),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, label_text="x"),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, label_text="y"),
        ),
        visuals=(path, points, segments),
    )


STAGE1_SCENES = {
    "s1_full_scene": s1_full_scene,
    "s1_log_scene": s1_log_scene,
    "s1_pick_scene": s1_pick_scene,
}


def grid_scene(grid_z_order: int | None, points_z_order: int = 1, *, minor: bool = False) -> Scene:
    """One panel whose x grid sits at ``grid_z_order`` (GSP-SCENE-037) under or over points.

    The grid draws below every attachment when ``grid_z_order < points_z_order``: that
    placement is equivalent to no placement. ``minor`` draws the minor grid instead.
    """
    view = View2D("view:grid", "panel:grid", x_range=(0.0, 10.0), y_range=(-1.5, 1.5))
    px = np.linspace(0.5, 9.5, 10)
    points = PointVisual(
        "visual:points",
        np.stack([px, 0 * px], axis=1).astype(np.float32),
        np.repeat(_rgba(GREEN), len(px), axis=0),
        14.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    x_guide = AxisGuide(
        "guide:x",
        view.id,
        AxisDimension.X,
        AxisSide.BOTTOM,
        grid_visible=not minor,
        minor_grid_visible=minor,
        grid_z_order=grid_z_order,
        tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()) if minor else TickSpec(),
    )
    return single_panel_scene(
        id="scene:grid",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(320, 240),
        axis_guides=(x_guide, AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT)),
        visuals=(points,),
        attachments=(VisualAttachment(points.id, view.panel_id, view.id, z_order=points_z_order),),
    )
