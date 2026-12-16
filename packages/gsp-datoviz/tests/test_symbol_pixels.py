"""Wheel-level checks of the symbol mask and data anchor after native lowering."""

import io
import os

import numpy as np
import pytest
import gsp.protocol as gp
from gsp import Scene
from gsp.backends import SessionRequest
from gsp_datoviz.session import DatovizSession

pytestmark = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def _pixels(symbol, angle=0.0, *, left=0.25, size=60.0):
    from PIL import Image

    # Pixel centers of the two marks are (80, 120) and (240, 40).
    visual = gp.MarkerVisual(
        "symbols",
        np.array([[left, 0.25], [0.75, 0.75]]),
        symbol,
        np.array([[255, 0, 0, 255], [255, 0, 0, 255]], np.uint8),
        sizes=size,
        angle=angle,
        coordinate_space=gp.CoordinateSpace.DATA,
    )
    scene = Scene(
        "check",
        (gp.Panel("panel"),),
        gp.full_target_panel_layout("panel"),
        visuals=(visual,),
        attachments=(gp.VisualAttachment("symbols", "panel", "view"),),
        views2d=(gp.View2D("view", "panel", (0.0, 1.0), (0.0, 1.0)),),
        canvas_size=gp.CanvasSize.pixel_exact(320, 160),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        png = renderer.capture_png_bytes()
        assert png == renderer.capture_png_bytes()
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def test_distance_path_nonzero_winding():
    outer = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.0, 0.0))
    inner = tuple((y * 0.4, x * 0.4) for x, y in outer)
    rgb = _pixels(gp.MarkerSymbol("path", outer + inner, (1, 2, 2, 2, 79) * 2))
    for x, y in [(80, 120), (240, 40)]:
        assert tuple(rgb[y, x]) == tuple(rgb[0, 0])
        assert tuple(rgb[y, x + 20]) == (255, 0, 0)
        assert tuple(rgb[y, x + 34]) == tuple(rgb[0, 0])


@pytest.mark.parametrize("angle,dx,dy", [(0.0, 1, 0), (np.pi / 2, 0, -1)])
def test_distance_path_anchor(angle, dx, dy):
    path = ((0.1, -0.2), (0.5, -0.2), (0.5, 0.2), (0.1, 0.2), (0.0, 0.0))
    rgb = _pixels(gp.MarkerSymbol("path", path, (1, 2, 2, 2, 79)), angle)
    for x, y in [(80, 120), (240, 40)]:
        assert tuple(rgb[y, x]) == tuple(rgb[0, 0])
        assert tuple(rgb[y + 18 * dy, x + 18 * dx]) == (255, 0, 0)
        assert tuple(rgb[y + 34 * dy, x + 34 * dx]) == tuple(rgb[0, 0])


@pytest.mark.parametrize("angle,dx,dy", [(0.0, 1, 0), (np.pi / 2, 0, -1)])
def test_analytic_split_anchor(angle, dx, dy):
    rgb = _pixels(gp.MarkerSymbol("disc", split="right", alternate_rgba=(0, 0, 255, 255)), angle)
    for x, y in [(80, 120), (240, 40)]:
        assert tuple(rgb[y + 18 * dy, x + 18 * dx]) == (255, 0, 0)
        assert tuple(rgb[y - 18 * dy, x - 18 * dx]) == (0, 0, 255)
        assert tuple(rgb[y + 34 * dy, x + 34 * dx]) == tuple(rgb[0, 0])


def test_shared_path_texture_keeps_independent_edges():
    """Two draws use a common symbol but independent outline uniforms."""
    from PIL import Image

    path = gp.MarkerSymbol(
        "path", ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.0, 0.0)), (1, 2, 2, 2, 79)
    )
    visuals = tuple(
        gp.MarkerVisual(
            f"v{i}",
            np.array([[0.25 + 0.5 * i, 0.5]]),
            path,
            np.array([[255, 0, 0, 255]], np.uint8),
            sizes=60.0,
            stroke_width=6.0,
            stroke_color=np.array(edge, np.uint8),
            coordinate_space=gp.CoordinateSpace.DATA,
        )
        for i, edge in enumerate(((0, 0, 255, 255), (0, 255, 0, 255)))
    )
    scene = Scene(
        "check",
        (gp.Panel("panel"),),
        gp.full_target_panel_layout("panel"),
        visuals=visuals,
        attachments=tuple(gp.VisualAttachment(v.id, "panel", "view") for v in visuals),
        views2d=(gp.View2D("view", "panel", (0.0, 1.0), (0.0, 1.0)),),
        canvas_size=gp.CanvasSize.pixel_exact(320, 160),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        png = renderer.capture_png_bytes()
        assert len(renderer._distance_symbols) == 1
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    assert tuple(rgb[80, 80]) == tuple(rgb[80, 240]) == (255, 0, 0)
    assert tuple(rgb[80, 110]) == (0, 0, 255)
    assert tuple(rgb[80, 270]) == (0, 255, 0)


def test_rotated_distance_quad_with_center_outside_plot():
    square = gp.MarkerSymbol(
        "path",
        ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0, 0)),
        (1, 2, 2, 2, 79),
    )
    # The diamond extends 106 px on either side of x=-16. Its padded
    # square would exceed a 255 px point-size limit.
    rgb = _pixels(square, np.pi / 4, left=-0.05, size=150)
    assert tuple(rgb[120, 80]) == (255, 0, 0)
    assert tuple(rgb[120, 100]) != (255, 0, 0)


def test_open_polygon_has_area_and_uncapped_fill():
    symbol = gp.MarkerSymbol("open_polygon", ((-0.5, 0.5), (0, -0.5), (0.5, 0.5)))
    rgb = _pixels(symbol)
    assert tuple(rgb[120, 80]) == (255, 0, 0)
    assert tuple(rgb[120, 106]) != (255, 0, 0)
