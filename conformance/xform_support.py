"""Shared ARCH-XFORM-1 X4 fixtures: projected (polar) View2D scenes.

The canonical scene is a compass-style polar view with a hole:
- the angle range is a full turn ``[0, 2 pi]`` with ``theta_offset = pi/2`` (zero points up)
  and ``theta_direction = -1`` (clockwise);
- the radius range is ``[1, 10]`` with ``r_origin = 0`` (a hole of radius 1).
A blue ring at ``r = 5`` has only four vertices (CHORD draws a square, DATA a circle);
red markers sit at known ``(theta, r)`` points. The sector variant draws a quarter turn
whose tight projected box is not square (the native fit, not Matplotlib's square padding).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gsp.protocol import (
    AspectPolicy,
    CanvasSize,
    CoordinateSpace,
    CoordinateTransform,
    Interpolation,
    PathVisual,
    PointVisual,
    View2D,
    ViewKind,
    VisualAttachment,
)
from gsp.scene import Scene

from conformance.p038_support import single_panel_scene

THETA_RANGE = (0.0, 2.0 * math.pi)
R_RANGE = (1.0, 10.0)
SECTOR_THETA = (math.pi / 6.0, 2.0 * math.pi / 3.0)
COMPASS = CoordinateTransform.polar(theta_offset=math.pi / 2.0, theta_direction=-1.0, r_origin=0.0)
MARKERS = np.array(
    [[0.0, 8.0], [math.pi / 2.0, 6.0], [math.pi, 4.0], [1.5 * math.pi, 2.0]], dtype=np.float64
)
RING_R = 5.0
RING = np.array(
    [[k * math.pi / 2.0, RING_R] for k in range(5)], dtype=np.float64
)  # closed: 0, pi/2, pi, 3pi/2, 2pi
RED = (230, 30, 30, 255)
BLUE = (30, 60, 220, 255)


def polar_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(
        id="view:polar",
        panel_id="panel:main",
        kind=ViewKind.VIEW2D_PROJECTED,
        projection=COMPASS,
        x_range=THETA_RANGE,
        y_range=R_RANGE,
        aspect_policy=AspectPolicy.EQUAL,
    )
    fields.update(overrides)
    return View2D(**fields)


def sector_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(
        projection=CoordinateTransform.polar(), x_range=SECTOR_THETA, y_range=(0.0, 10.0)
    )
    fields.update(overrides)
    return polar_view(**fields)


def markers(positions: np.ndarray = MARKERS, size: float = 14.0) -> PointVisual:
    return PointVisual(
        id="visual:markers",
        positions=positions,
        colors=np.tile(np.array(RED, dtype=np.uint8), (len(positions), 1)),
        sizes=float(size),
        coordinate_space=CoordinateSpace.DATA,
    )


def ring(positions: np.ndarray = RING, width: float = 4.0) -> PathVisual:
    return PathVisual(
        id="visual:ring",
        positions=positions,
        path_lengths=(len(positions),),
        colors=np.array([BLUE], dtype=np.uint8),
        widths=float(width),
        coordinate_space=CoordinateSpace.DATA,
    )


def polar_scene(
    *,
    view: View2D | None = None,
    interpolation: Interpolation = Interpolation.DATA,
    canvas_size: CanvasSize | None = None,
    **scene_fields: Any,
) -> Scene:
    """The canonical projected scene: a ring (``interpolation``) and markers (CHORD)."""
    view = view if view is not None else polar_view()
    visuals = (ring(), markers())
    attachments = (
        VisualAttachment("visual:ring", view.panel_id, view.id, interpolation=interpolation),
        VisualAttachment("visual:markers", view.panel_id, view.id),
    )
    return single_panel_scene(
        id="scene:xform",
        view2d=view,
        visuals=visuals,
        attachments=attachments,
        canvas_size=canvas_size or CanvasSize.pixel_exact(480, 480),
        **scene_fields,
    )
