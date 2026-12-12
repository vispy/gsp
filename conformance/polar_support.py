"""Shared ARCH-POLAR-1 P6 fixtures: polar axis guides on the X4 projected scenes.

Variants used by the core, reference and native tests:
- ``full``: the X4 compass view (zero up, clockwise, radius 1..10 with ``r_origin = 0``, so a
  hole of radius 1 and an inner spine ring);
- ``sector``: a 30..120 degree sector, radius 0..10, counter-clockwise (tight box, not square);
- ``log``: a full circle with a log radius 1..1000 and ``auto-log-v1`` radius ticks;
- ``negative_origin``: radius 0..10 with ``r_origin = -4`` (a hole of 4 units at r = 0);
- ``explicit``: explicit angle ticks with labels and explicit radius ticks;
- ``styled``: grid width/colour/dash, spine width/colour, label size and padding.

``titled_scene`` adds a panel title above a guide whose top angle label (90 degrees) sits above
the plot box; ``title_ink_collisions`` measures, on a capture, the guide ink inside the title.
"""

from __future__ import annotations

from dataclasses import replace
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
    PanelTextGuide,
    PanelTextGuideStyle,
    PanelTextRole,
    PolarAxisGuide,
    StrokeDash,
    TickSpec,
    TickSpecKind,
    TitleAlignment,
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


TITLE_TEXT = "A line plot on a polar axis"
TITLE_RGBA = (1.0, 0.0, 1.0, 1.0)
"""Magenta: no guide or theme colour, so the title ink separates from the guide ink."""


def titled_view(kind: str) -> View2D:
    """``full``: counter-clockwise from the right, radius 0..2 (90 degrees on top);
    ``sector``: the 30..120 degree sector (its 90 degree label is above the plot box)."""
    if kind == "full":
        return full_view(projection=CoordinateTransform.polar(), y_range=(0.0, 2.0))
    return sector_guide_view()


def titled_scene(
    kind: str,
    *,
    device_scale: float = 1.0,
    alignment: TitleAlignment = TitleAlignment.CENTER,
    text: str = TITLE_TEXT,
) -> Scene:
    """A guide without data under one panel title (magenta), at a requested device scale."""
    view = titled_view(kind)
    canvas = CanvasSize.host_logical_px(480, 480).with_requested_device_scale(device_scale)
    scene = guide_scene(view, canvas_size=canvas, with_data=False)
    title = PanelTextGuide(
        "title:polar",
        view.panel_id,
        PanelTextRole.TITLE,
        text,
        style=PanelTextGuideStyle(title_rgba=TITLE_RGBA),
        alignment=alignment,
    )
    return replace(scene, panel_text_guides=(title,))


def title_ink_collisions(image: np.ndarray, *, margin_px: int = 1) -> dict[str, Any]:
    """Guide ink inside the title ink box of an RGBA capture (rows top down).

    Title ink is strongly magenta (red and blue high, green low). Guide ink is any dark,
    unsaturated pixel (labels, spine) or grid grey. The title box is grown by ``margin_px`` on
    every side. Returns the title box ``(x0, y0, x1, y1)`` (inclusive), the guide-ink pixel
    count inside it, and the top row of the guide ink below the title's top in its columns.
    """
    rgb = image[..., :3].astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    title = (r > 150) & (b > 150) & (g < 110)
    if not title.any():
        raise AssertionError("no title ink in the capture")
    rows = np.flatnonzero(title.any(axis=1))
    cols = np.flatnonzero(title.any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1])
    y0, y1 = int(rows[0]), int(rows[-1])
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    guide = (rgb.max(axis=2) < 200) & (spread < 40)
    h, w = title.shape
    bx0, by0 = max(x0 - margin_px, 0), max(y0 - margin_px, 0)
    bx1, by1 = min(x1 + margin_px, w - 1), min(y1 + margin_px, h - 1)
    inside = int(guide[by0 : by1 + 1, bx0 : bx1 + 1].sum())
    below = np.flatnonzero(guide[y0:, x0 : x1 + 1].any(axis=1))
    guide_top = int(y0 + below[0]) if below.size else h
    return {
        "title_box": (x0, y0, x1, y1),
        "guide_ink_inside": inside,
        "guide_top_below_title": guide_top,
        "gap_px": guide_top - y1 - 1,
    }
