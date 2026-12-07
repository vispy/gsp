"""Pixel controls for the compatibility study's adapter findings."""

from dataclasses import replace
from io import BytesIO
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image
import pytest
from conformance.p038_support import single_panel_scene

import gsp
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ImageVisual,
    PathVisual,
    TickSpec,
    TickSpecKind,
    View2D,
)


def _view():
    return View2D("view:compat", "panel:main", x_range=(-1, 1), y_range=(-1, 1))


def _pixels(result, backend):
    if backend == "matplotlib":
        result.figure.canvas.draw()
        return np.asarray(result.figure.canvas.buffer_rgba())
    return np.asarray(Image.open(BytesIO(result.capture_png_bytes())))


def _sample(result, pixels, x, y):
    layout = (
        result.layout_snapshot
        if hasattr(result, "layout_snapshot")
        else result.resolve_partial_layout_snapshot()
    )
    rect = layout.only_panel().plot_rect_px
    col = round(rect.x + (x + 1) * rect.width / 2)
    row = round(rect.y + (1 - y) * rect.height / 2)
    return pixels[row, col, :3].astype(int)


@pytest.mark.parametrize("layer", [0, -3])
def test_matplotlib_grid_does_not_hide_attached_line(layer, tmp_path):
    view = _view()
    line = PathVisual(
        "visual:line",
        np.asarray([[-0.8, 0], [0.8, 0]], dtype=np.float64),
        path_lengths=(2,),
        colors=np.asarray([[230, 20, 20, 255]], dtype=np.uint8),
        widths=2,
        coordinate_space=CoordinateSpace.DATA,
    )
    scene = single_panel_scene(
        id="scene:grid-compat",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(400, 300),
        visuals=(line,),
        axis_guides=(
            AxisGuide(
                "guide:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                tick_spec=TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(0,)),
                grid_visible=True,
                style=AxisGuideStyle(grid_width_px=4),
            ),
        ),
    )
    scene = replace(scene, attachments=(replace(scene.attachments[0], z_order=layer),))
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        for i in range(2):
            if i:
                session._view2d_bindings[result.axes].apply_canonical_view(
                    replace(view, x_range=(-1.1, 1.1))
                )
            pixels = _pixels(result, "matplotlib")
            Image.fromarray(pixels).save(tmp_path / f"grid-{i}.png")
            actual = _sample(result, pixels, 0.3, 0)
            assert actual[0] > 180 and actual[1] < 60 and actual[2] < 60, actual
            grid = _sample(result, pixels, 0.95, 0)
            assert grid.max() - grid.min() < 10 and 80 < grid[0] < 230, grid


@pytest.mark.parametrize("backend", ["matplotlib", "datoviz"])
def test_rgba_image_composites_over_colored_underlay(backend, tmp_path):
    if backend == "datoviz" and os.environ.get("GSP_COMPAT_NATIVE_TESTS") != "1":
        pytest.skip("requires explicit native runtime and shared GPU lease")
    underlay = np.full((2, 2, 4), [20, 100, 200, 255], dtype=np.uint8)
    overlay = np.asarray([[[255, 0, 0, a] for a in (0, 128, 255)]] * 2, dtype=np.uint8)
    scene = single_panel_scene(
        id="scene:image-alpha-compat",
        view2d=_view(),
        canvas_size=CanvasSize.pixel_exact(400, 300),
        visuals=(
            ImageVisual("image:underlay", underlay, (-1, 1, -1, 1), CoordinateSpace.DATA),
            ImageVisual("image:overlay", overlay, (-0.75, 0.75, -0.75, 0.75), CoordinateSpace.DATA),
        ),
    )
    with gsp.open_session(backend) as session:
        result = session.render(scene)
        pixels = _pixels(result, backend)
        Image.fromarray(pixels).save(tmp_path / "alpha.png")
        for x, expected in zip(
            (-0.5, 0, 0.5), ([20, 100, 200], [138, 50, 100], [255, 0, 0]), strict=True
        ):
            np.testing.assert_allclose(_sample(result, pixels, x, 0), expected, atol=3)
