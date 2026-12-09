"""GSP-VIS-020 Datoviz realization: display-plane logical-pixel text offsets."""

from io import BytesIO
import math
import os
from typing import Any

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
    TextAnchorX,
    TextAnchorY,
    TextVisual,
    View2D,
    VisualAttachment,
)
from gsp_datoviz.visual_lowering import _glyph_frame_offsets


def test_glyph_frame_offsets_flip_y_without_rotation() -> None:
    local = _glyph_frame_offsets(
        np.array([[10.0, 4.0]], dtype=np.float32), np.zeros(1, dtype=np.float32)
    )
    np.testing.assert_allclose(local, [[10.0, -4.0]], atol=1e-6)


def test_glyph_frame_offsets_undo_text_rotation() -> None:
    # A quarter turn: an upward screen offset lies along the glyph +x axis.
    local = _glyph_frame_offsets(
        np.array([[0.0, 5.0]], dtype=np.float32), np.array([math.pi / 2], dtype=np.float32)
    )
    np.testing.assert_allclose(local, [[5.0, 0.0]], atol=1e-5)


def _scene(
    offset: tuple[float, float] | None,
    rotation: float = 0.0,
    anchor_y: TextAnchorY = TextAnchorY.CENTER,
    string: str = "MMMM",
) -> Scene:
    text = TextVisual(
        "label",
        (string,),
        np.array([[0.5, 0.5]]),
        CoordinateSpace.DATA,
        rgba=np.array([0, 0, 0, 255], dtype=np.uint8),
        font_size_px=24.0,
        anchor_x=TextAnchorX.CENTER,
        anchor_y=anchor_y,
        rotation_rad=rotation,
        offset_px=None if offset is None else np.array([offset], dtype=np.float32),
    )
    return Scene(
        "text-offset",
        (Panel("p"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("p", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=(text,),
        views2d=(View2D("v", "p", (0.0, 1.0), (0.0, 1.0)),),
        attachments=(VisualAttachment("label", "p", "v"),),
        canvas_size=CanvasSize.reference_px(400, 300, reference_dpi=100),
    )


def _ink_centre(scene: Scene, tmp_path: Any, name: str) -> tuple[float, float, int]:
    from PIL import Image
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        png = session.render(scene).capture_png_bytes()
    (tmp_path / f"{name}.png").write_bytes(png)
    rgb = np.asarray(Image.open(BytesIO(png)).convert("RGB")).astype(int)
    rows, columns = np.nonzero(rgb.sum(axis=2) < 300)
    assert len(rows) > 50
    return float(columns.mean()), float(rows.mean()), rgb.shape[1]


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
@pytest.mark.parametrize("rotation", [0.0, math.pi / 2])
def test_native_offset_moves_ink_right_and_up_on_screen(tmp_path: Any, rotation: float) -> None:
    x0, y0, width = _ink_centre(_scene(None, rotation), tmp_path, "reference")
    x1, y1, _ = _ink_centre(_scene((30.0, 20.0), rotation), tmp_path, "offset")
    scale = width / 400.0
    # Rows grow downward: +y (up) in GSP decreases the row index.
    assert abs((x1 - x0) - 30.0 * scale) < 2.0 * scale
    assert abs((y1 - y0) + 20.0 * scale) < 2.0 * scale


def test_baseline_and_bottom_anchor_lower_to_the_datoviz_box_baseline() -> None:
    from gsp_datoviz.text import _text_anchor_y_value

    assert _text_anchor_y_value(TextAnchorY.BASELINE) == 1.0
    assert _text_anchor_y_value(TextAnchorY.BOTTOM) == 1.0
    assert _text_anchor_y_value(TextAnchorY.TOP) == 0.0


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_baseline_anchor_puts_the_baseline_on_the_anchor(tmp_path: Any) -> None:
    from PIL import Image
    from gsp_datoviz.session import DatovizSession

    scene = _scene(None, anchor_y=TextAnchorY.BASELINE, string="HHH")
    with DatovizSession(request=SessionRequest()) as session:
        png = session.render(scene).capture_png_bytes()
    (tmp_path / "baseline.png").write_bytes(png)
    rgb = np.asarray(Image.open(BytesIO(png)).convert("RGB")).astype(int)
    rows = np.nonzero((rgb.sum(axis=2) < 300).any(axis=1))[0]
    anchor_row = rgb.shape[0] / 2.0
    scale = rgb.shape[1] / 400.0
    # Capital letters have no descender: their ink ends on the baseline.
    assert abs((rows.max() + 1) - anchor_row) <= 2.0 * scale
    assert rows.min() < anchor_row - 8.0 * scale
