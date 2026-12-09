"""Native visual allocation failures surface as explicit adapter errors."""

import os

import numpy as np
import pytest
from gsp import Scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    View2D,
    VisualAttachment,
)


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_scene_over_native_visual_capacity_fails_explicitly() -> None:
    from gsp_datoviz._state import DatovizV04Unsupported
    from gsp_datoviz.session import DatovizSession

    # More path visuals than one Datoviz scene holds (DVZ_SCENE_MAX_VISUALS = 256).
    paths = tuple(
        PathVisual(
            f"p{i}",
            np.array([[0.0, i], [1.0, i]]),
            path_lengths=(2,),
            colors=np.array([[0, 0, 0, 255]], dtype=np.uint8),
            widths=1.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for i in range(300)
    )
    scene = Scene(
        "capacity",
        (Panel("p"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("p", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=paths,
        views2d=(View2D("v", "p", (0.0, 1.0), (0.0, 300.0)),),
        attachments=tuple(VisualAttachment(p.id, "p", "v") for p in paths),
        canvas_size=CanvasSize.reference_px(200, 200, reference_dpi=100),
    )
    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(DatovizV04Unsupported, match="allocation failed"):
            session.render(scene)
