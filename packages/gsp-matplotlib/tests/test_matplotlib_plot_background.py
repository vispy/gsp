"""GSP-VIEW-013 in the Matplotlib reference: the axes face."""

import numpy as np
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    View2D,
)
from gsp.scene import Scene
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def _scene(face, background=(1.0, 1.0, 1.0, 1.0)):
    view = View2D(
        "view:a", "panel:a", x_range=(0.0, 1.0), y_range=(0.0, 1.0), plot_background_rgba=face
    )
    return Scene(
        "scene:face",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:a", NormalizedRenderTargetRect(0.1, 0.1, 0.8, 0.8)),)
        ),
        views2d=(view,),
        axis_guides=(
            AxisGuide("g:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide("g:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ),
        background_rgba=background,
    )


def _centre(scene):
    result = MatplotlibSession(request=SessionRequest()).render(scene)
    result.figure.canvas.draw()
    image = np.asarray(result.figure.canvas.buffer_rgba())[..., :3]
    return image[image.shape[0] // 2, image.shape[1] // 2]


def test_reference_paints_the_plot_face_over_any_scene_background():
    assert tuple(_centre(_scene((0.0, 0.5, 1.0, 1.0)))) == (0, 128, 255)
    dark = (0.1, 0.1, 0.1, 1.0)
    assert tuple(_centre(_scene((0.0, 0.5, 1.0, 1.0), dark))) == (0, 128, 255)
    assert tuple(_centre(_scene(None, dark))) == (26, 26, 26)


def test_reference_advertises_any_alpha():
    assert capability_snapshot().layout_capability.view2d_plot_background == "rgba"
