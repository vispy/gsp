"""GSP-SCENE-033 scene background on native Datoviz panels."""

import io
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    CanvasSize,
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

from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.session import require_scene_background

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)

GREY = (0.5, 0.5, 0.5, 1.0)


def background_scene() -> Scene:
    """Two panels on a grey background; the left one has a white NDC plot face."""
    face = PrimitiveVisual(
        "visual:face",
        PrimitiveTopology.TRIANGLE_LIST,
        np.asarray([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], dtype=np.float64),
        np.full((6, 4), 255, dtype=np.uint8),
        coordinate_space=CoordinateSpace.NDC,
    )
    views = tuple(
        View2D(f"view:{n}", f"panel:{n}", x_range=(0.0, 1.0), y_range=(0.0, 1.0)) for n in "ab"
    )
    return Scene(
        "scene:background",
        (Panel("panel:a"), Panel("panel:b")),
        ExplicitPanelLayoutV1(
            (
                PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 0.4, 1.0)),
                PanelPlacement("panel:b", NormalizedRenderTargetRect(0.6, 0.0, 0.4, 1.0)),
            )
        ),
        visuals=(face,),
        views2d=views,
        attachments=(VisualAttachment(face.id, "panel:a", None, z_order=-1),),
        canvas_size=CanvasSize.pixel_exact(200, 100),
        background_rgba=GREY,
    )


@native
def test_native_paints_the_background_gaps_and_the_ndc_plot_face():
    from PIL import Image
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    try:
        png = session.render(background_scene()).capture_png_bytes()
    finally:
        session.close()
    image = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB")).astype(float)
    assert np.allclose(image[50, 100], 127.5, atol=2)  # gap between the panels
    assert np.allclose(image[50, 40], 255, atol=2)  # left plot face
    assert np.allclose(image[50, 160], 127.5, atol=2)  # right panel shows the background


def test_runtimes_without_panel_background_colours_refuse_a_coloured_background():
    with pytest.raises(DatovizV04Unsupported, match="GSP-SCENE-033"):
        require_scene_background(SimpleNamespace(), background_scene())
    require_scene_background(
        SimpleNamespace(), replace(background_scene(), background_rgba=(1, 1, 1, 1))
    )
