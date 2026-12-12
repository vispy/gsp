"""GSP-SCENE-037 in the Matplotlib reference: grid lines between painter bands."""

import numpy as np
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PrimitiveTopology,
    PrimitiveVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_matplotlib.capabilities import matplotlib_axis_provider_capability
from gsp_matplotlib.session import MatplotlibSession


def _rect(visual_id, x0, x1, rgba):
    positions = np.asarray(
        [[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 0.0], [x1, 1.0], [x0, 1.0]], dtype=np.float64
    )
    return PrimitiveVisual(
        visual_id,
        PrimitiveTopology.TRIANGLE_LIST,
        positions,
        np.tile(np.asarray(rgba, dtype=np.uint8), (6, 1)),
        coordinate_space=CoordinateSpace.DATA,
    )


def _grid_pixels(grid_z_order):
    view = View2D("view:a", "panel:a", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    low, high = _rect("low", 0.0, 0.5, (255, 0, 0, 255)), _rect("high", 0.5, 1.0, (0, 0, 255, 255))
    style = AxisGuideStyle(grid_rgba=(0.0, 1.0, 0.0, 1.0), grid_width_px=6.0)
    scene = Scene(
        "scene:grid-order",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        visuals=(low, high),
        views2d=(view,),
        attachments=(
            VisualAttachment("low", "panel:a", view.id, z_order=0),
            VisualAttachment("high", "panel:a", view.id, z_order=1),
        ),
        axis_guides=(
            AxisGuide("g:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide(
                "g:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                grid_visible=True,
                style=style,
                grid_z_order=grid_z_order,
            ),
        ),
    )
    result = MatplotlibSession(request=SessionRequest()).render(scene)
    result.figure.canvas.draw()
    image = np.asarray(result.figure.canvas.buffer_rgba())[..., :3].astype(int)
    green = (image[..., 1] > 200) & (image[..., 0] < 60) & (image[..., 2] < 60)
    box = result.figure.axes[0].bbox  # display px, origin bottom-left
    top, bottom = image.shape[0] - int(box.y1) + 4, image.shape[0] - int(box.y0) - 4
    mid = int((box.x0 + box.x1) / 2)
    left, right = int(box.x0) + 4, int(box.x1) - 4
    return int(green[top:bottom, left : mid - 4].sum()), int(
        green[top:bottom, mid + 4 : right].sum()
    )


def test_reference_places_the_grid_between_painter_bands():
    assert _grid_pixels(None) == (0, 0)  # below every visual
    over_low, over_high = _grid_pixels(0)
    assert over_low > 50 and over_high == 0  # after z_order 0, before z_order 1
    over_low, over_high = _grid_pixels(1)
    assert over_low > 50 and over_high > 50


def test_reference_advertises_grid_z_order():
    assert matplotlib_axis_provider_capability().supports_grid_z_order
