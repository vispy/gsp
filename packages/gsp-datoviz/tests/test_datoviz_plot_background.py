"""GSP-VIEW-013 lowering: the opaque native plot face below the grid."""

import os
from types import SimpleNamespace

import pytest
from gsp.protocol import View2D
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.native_api import plot_background_ready
from gsp_datoviz.session import require_plot_backgrounds


def test_plot_faces_are_refused_without_the_native_api_or_with_alpha():
    face = View2D("v", "p", plot_background_rgba=(0.9, 0.9, 0.9, 1.0))
    old = SimpleNamespace()
    assert not plot_background_ready(old)
    require_plot_backgrounds(old, (View2D("v", "p"),))
    with pytest.raises(DatovizV04Unsupported, match="GSP-VIEW-013"):
        require_plot_backgrounds(old, (face,))
    new = SimpleNamespace(dvz_panel_set_plot_background_color=lambda panel, color: 0)
    require_plot_backgrounds(new, (face,))
    translucent = View2D("v", "p", plot_background_rgba=(0.9, 0.9, 0.9, 0.5))
    with pytest.raises(DatovizV04Unsupported, match="opaque plot face only"):
        require_plot_backgrounds(new, (translucent,))


def test_installed_runtime_advertises_the_plot_face_when_present():
    from gsp_datoviz.capabilities import datoviz_v04_capability_snapshot

    datoviz = pytest.importorskip("datoviz")
    expected = "opaque" if plot_background_ready(datoviz) else "unsupported"
    snapshot = datoviz_v04_capability_snapshot()
    assert snapshot.layout_capability.view2d_plot_background == expected


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)
def test_native_plot_face_is_painted_below_the_grid():
    import io

    import datoviz
    from gsp.backends import SessionRequest
    from gsp.protocol import (
        AxisDimension,
        AxisGuide,
        AxisGuideStyle,
        AxisSide,
        CanvasSize,
        ExplicitPanelLayoutV1,
        NormalizedRenderTargetRect,
        Panel,
        PanelPlacement,
    )
    from gsp.scene import Scene
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    if not plot_background_ready(datoviz):
        pytest.skip("Datoviz wheel predates dvz_panel_set_plot_background_color")
    view = View2D(
        "view:a",
        "panel:a",
        x_range=(0.0, 10.0),
        y_range=(0.0, 1.0),
        plot_background_rgba=(0.0, 0.0, 1.0, 1.0),
    )
    style = AxisGuideStyle(grid_rgba=(1.0, 1.0, 1.0, 1.0), grid_width_px=2.0)
    scene = Scene(
        "scene:face",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        views2d=(view,),
        axis_guides=(
            AxisGuide(
                "g:x", view.id, AxisDimension.X, AxisSide.BOTTOM, grid_visible=True, style=style
            ),
            AxisGuide("g:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ),
        canvas_size=CanvasSize.pixel_exact(400, 300),
    )
    session = DatovizSession(request=SessionRequest())
    try:
        png = session.render(scene).capture_png_bytes()
    finally:
        session.close()
    image = Image.open(io.BytesIO(bytes(png))).convert("RGB")
    row = [image.getpixel((x, image.height // 2)) for x in range(image.width)]
    blue = sum(1 for p in row if p[2] > 200 and p[0] < 40 and p[1] < 40)
    white = sum(1 for p in row if min(p) > 220)
    corner = image.getpixel((2, image.height - 3))  # outside the plot area
    assert blue > image.width // 2  # the face fills the plot area
    assert white >= 4  # grid lines are drawn over the face
    assert corner[2] < 200 or corner[0] > 200  # the face stays inside the plot area
