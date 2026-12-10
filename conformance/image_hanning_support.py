"""A 2x1 black/white RGBA image upsampled across one viewless panel (GSP-VIS-021)."""

from __future__ import annotations

import numpy as np
from gsp import Scene
from gsp.protocol import (
    CanvasSize,
    ExplicitPanelLayoutV1,
    ImageInterpolation,
    ImageVisual,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    VisualAttachment,
)


def two_texel_scene(interpolation: ImageInterpolation) -> Scene:
    image = np.zeros((1, 2, 4), dtype=np.uint8)
    image[..., 3] = 255
    image[0, 1, :3] = 255
    visual = ImageVisual("visual:image", image, (-1.0, 1.0, -1.0, 1.0), interpolation=interpolation)
    return Scene(
        "scene:hanning",
        (Panel("panel:main"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=(visual,),
        attachments=(VisualAttachment("visual:image", "panel:main"),),
        canvas_size=CanvasSize.pixel_exact(200, 100),
    )


def hanning_row(width: int) -> np.ndarray:
    """GSP-VIS-021 expected grey level along a row: cosine ramp between texel centres."""
    x = (np.arange(width) + 0.5) / width * 2.0 - 0.5  # texel coordinate minus centre 0
    f = np.clip(x, 0.0, 1.0)
    return 255.0 * (0.5 - 0.5 * np.cos(np.pi * f))
