"""Shared ARCH-POLAR-1 P6 fixtures: polar axis guides on the X4 projected scenes.

Variants used by the core, reference and native tests:
- ``full``: the X4 compass view (zero up, clockwise, radius 1..10 with ``r_origin = 0``, so a
  hole of radius 1 and an inner spine ring);
- ``sector``: a 30..120 degree sector, radius 0..10, counter-clockwise (tight box, not square);
- ``log``: a full circle with a log radius 1..1000 and ``auto-log-v1`` radius ticks;
- ``negative_origin``: radius 0..10 with ``r_origin = -4`` (a hole of 4 units at r = 0);
- ``explicit``: explicit angle ticks with labels and explicit radius ticks;
- ``styled``: grid width/colour/dash, spine width/colour, label size and padding.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gsp.protocol import (
    AxisGuideStyle,
    AxisScale,
    CanvasSize,
    CoordinateSpace,
    CoordinateTransform,
    Interpolation,
    PolarAxisGuide,
    StrokeDash,
    TickSpec,
    TickSpecKind,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene

from conformance.p038_support import single_panel_scene
from conformance.xform_support import MARKERS, RING, markers, polar_view, ring, sector_view

GUIDE_ID = "guide:polar"
SECTOR_DEG = (30.0, 120.0)


def guide(view_id: str = "view:polar", **overrides: Any) -> PolarAxisGuide:
    fields: dict[str, Any] = dict(id=GUIDE_ID, view_id=view_id)
    fields.update(overrides)
    return PolarAxisGuide(**fields)


def full_view(**overrides: Any) -> View2D:
    return polar_view(**overrides)


def sector_guide_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(
        x_range=(math.radians(SECTOR_DEG[0]), math.radians(SECTOR_DEG[1])), y_range=(0.0, 10.0)
    )
    fields.update(overrides)
    return sector_view(**fields)


def log_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(
        projection=CoordinateTransform.polar(),
        y_scale=AxisScale.log(),
        y_range=(1.0, 1000.0),
    )
    fields.update(overrides)
    return polar_view(**fields)


def negative_origin_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(
        projection=CoordinateTransform.polar(r_origin=-4.0), y_range=(0.0, 10.0)
    )
    fields.update(overrides)
    return polar_view(**fields)


def log_guide(view_id: str = "view:polar") -> PolarAxisGuide:
    """Decade radius ticks on a log radius (polar guides draw no minor ticks)."""
    return guide(view_id, r_ticks=TickSpec.auto_log(minor_visible=False))


def explicit_guide(view_id: str = "view:polar") -> PolarAxisGuide:
    return guide(
        view_id,
        theta_ticks=TickSpec(
            kind=TickSpecKind.EXPLICIT,
            explicit_values=(0.0, math.pi / 2.0, math.pi, 1.5 * math.pi),
            explicit_labels=("N", "E", "S", "W"),
        ),
        r_ticks=TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(3.0, 6.0, 9.0)),
        rlabel_position_rad=math.radians(45.0),
    )


STYLE = AxisGuideStyle(
    tick_label_font_size_px=16.0,
    tick_label_padding_px=8.0,
    grid_width_px=2.0,
    grid_rgba=(0.1, 0.6, 0.2, 1.0),
    grid_dash=StrokeDash((6.0, 4.0)),
    spine_width_px=3.0,
    spine_rgba=(0.6, 0.1, 0.5, 1.0),
)


def styled_guide(view_id: str = "view:polar") -> PolarAxisGuide:
    return guide(view_id, style=STYLE)


def log_markers() -> np.ndarray:
    return np.array([[0.0, 10.0], [math.pi / 2.0, 100.0], [math.pi, 1000.0]], dtype=np.float64)


def guide_scene(
    view: View2D | None = None,
    polar_guide: PolarAxisGuide | None = None,
    *,
    canvas_size: CanvasSize | None = None,
    with_data: bool = True,
    interpolation: Interpolation = Interpolation.DATA,
) -> Scene:
    """A projected scene with one PolarAxisGuide (default: the full compass view).

    With data, the X4 ring (``interpolation``) and markers are drawn; on a log radius they
    sit at radii 30 (ring) and 10, 100, 1000 (markers).
    """
    view = view if view is not None else full_view()
    polar_guide = polar_guide if polar_guide is not None else guide(view.id)
    visuals: tuple[Any, ...] = ()
    attachments: tuple[VisualAttachment, ...] = ()
    if with_data:
        log = view.y_scale.kind.value == "log"
        ring_positions = np.array([[k * math.pi / 2.0, 30.0] for k in range(5)]) if log else RING
        visuals = (ring(ring_positions), markers(log_markers() if log else MARKERS))
        attachments = (
            VisualAttachment("visual:ring", view.panel_id, view.id, interpolation=interpolation),
            VisualAttachment("visual:markers", view.panel_id, view.id),
        )
    return single_panel_scene(
        id="scene:polar-guide",
        view2d=view,
        visuals=visuals,
        attachments=attachments,
        canvas_size=canvas_size or CanvasSize.pixel_exact(480, 480),
        polar_axis_guides=(polar_guide,),
    )


IMAGE_EXTENT = (0.0, math.pi, 2.0, 6.0)
"""DATA ``(theta, r)`` extent of the query image: a half turn of the annulus 2..6."""


def query_image() -> Any:
    """A 4x2 RGBA image whose texel (row, col) has red = 10 * (4 * row + col)."""
    from gsp.protocol import ImageOrigin, ImageVisual

    image = np.zeros((2, 4, 4), dtype=np.uint8)
    for row in range(2):
        for col in range(4):
            image[row, col] = (10 * (4 * row + col), 100, 200, 255)
    return ImageVisual(
        id="visual:image",
        image=image,
        extent=IMAGE_EXTENT,
        origin=ImageOrigin.LOWER,
        coordinate_space=CoordinateSpace.DATA,
    )


def query_scene(
    view: View2D | None = None, polar_guide: PolarAxisGuide | None = None, *, image: bool = True
) -> Scene:
    """Hit-testable items only (no path): the X4 markers above an optional DATA image."""
    view = view if view is not None else full_view()
    polar_guide = polar_guide if polar_guide is not None else guide(view.id)
    visuals: tuple[Any, ...] = (markers(MARKERS),)
    attachments = (VisualAttachment("visual:markers", view.panel_id, view.id, z_order=1),)
    if image:
        visuals = (query_image(), *visuals)
        attachments = (VisualAttachment("visual:image", view.panel_id, view.id), *attachments)
    return single_panel_scene(
        id="scene:polar-query",
        view2d=view,
        visuals=visuals,
        attachments=attachments,
        canvas_size=CanvasSize.pixel_exact(480, 480),
        polar_axis_guides=(polar_guide,),
    )
