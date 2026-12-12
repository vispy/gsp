"""GSP-VIS-020 Datoviz realization: display-plane logical-pixel text offsets."""

from io import BytesIO
from dataclasses import replace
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
    TextMarkup,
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


def test_formula_baseline_uses_the_descent_inclusive_native_box() -> None:
    from gsp_datoviz.text import _text_anchor_y_value

    assert _text_anchor_y_value(TextAnchorY.BASELINE, formula_box=(16.0, 4.0)) == 0.8
    assert _text_anchor_y_value(TextAnchorY.BASELINE, formula_box=(16.0, 16.0)) == 0.5
    for anchor, expected in (
        (TextAnchorY.TOP, 0.0),
        (TextAnchorY.CENTER, 0.5),
        (TextAnchorY.BOTTOM, 1.0),
    ):
        assert _text_anchor_y_value(anchor, formula_box=(16.0, 4.0)) == expected


@pytest.mark.parametrize("box", [(0.0, 0.0), (-1.0, 2.0), (1.0, -1.0), (math.inf, 1.0)])
def test_invalid_formula_baseline_box_is_refused(box: tuple[float, float]) -> None:
    from gsp_datoviz.text import _text_anchor_y_value

    with pytest.raises(ValueError, match="GSP_TEXT_MARKUP_UNSUPPORTED"):
        _text_anchor_y_value(TextAnchorY.BASELINE, formula_box=box)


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


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native formula runtime and shared GPU lease",
)
@pytest.mark.parametrize("device_scale", [1.0, 2.0])
@pytest.mark.parametrize("rotation", [0.0, math.pi / 2])
@pytest.mark.parametrize("formula", ["$x_i$", r"$\genfrac{}{}{12.5}{0}{x_i}{y_j}$"])
def test_native_formula_baseline_preserves_descent_offsets_and_rotation(
    tmp_path: Any, device_scale: float, rotation: float, formula: str
) -> None:
    from PIL import Image
    import datoviz as dvz
    from gsp_datoviz import _text_markup
    from gsp_datoviz.session import DatovizSession

    base = _scene(None, rotation, TextAnchorY.BASELINE, formula)
    text = replace(base.visuals[0], markup=TextMarkup.MATHTEXT, font_size_px=48.0)
    base = replace(
        base,
        visuals=(text,),
        canvas_size=replace(
            CanvasSize.reference_px(400, 600, reference_dpi=100),
            requested_device_scale=device_scale,
        ),
    )

    def capture(name: str, anchor: TextAnchorY, offset: tuple[float, float] | None = None):
        visual = replace(
            text,
            anchor_y=anchor,
            offset_px=None if offset is None else np.asarray([offset], dtype=np.float32),
        )
        with DatovizSession(request=SessionRequest()) as session:
            png = session.render(replace(base, visuals=(visual,))).capture_png_bytes()
        (tmp_path / f"{name}.png").write_bytes(png)
        rgb = np.asarray(Image.open(BytesIO(png)).convert("RGB")).astype(int)
        rows, columns = np.nonzero(rgb.sum(axis=2) < 300)
        assert len(rows) > 50
        assert 2 < rows.min() < rows.max() < rgb.shape[0] - 3
        assert 2 < columns.min() < columns.max() < rgb.shape[1] - 3
        return float(columns.mean()), float(rows.mean()), rgb.shape[1] / 400.0

    native_scene = dvz.dvz_scene()
    try:
        style = dvz.dvz_text_style()
        style.renderer = dvz.DVZ_TEXT_RENDERER_MSDF_ATLAS
        box = _text_markup.native_formula_box_extent(
            dvz, native_scene, formula, 48.0 * device_scale, style
        )
    finally:
        dvz.dvz_scene_destroy(native_scene)
    assert box is not None and box[1] > 4.0
    x0, y0, scale = capture("baseline", TextAnchorY.BASELINE)
    xb, yb, _ = capture("bottom", TextAnchorY.BOTTOM)
    # Moving the anchor from the formula-box bottom to the baseline retains its descent.
    np.testing.assert_allclose(
        [x0 - xb, y0 - yb],
        [box[1] * math.sin(rotation), box[1] * math.cos(rotation)],
        atol=2.0 * scale,
        rtol=0.0,
    )
    x1, y1, _ = capture("offset", TextAnchorY.BASELINE, (30.0, 20.0))
    np.testing.assert_allclose(
        [x1 - x0, y1 - y0], [30.0 * scale, -20.0 * scale], atol=2.0 * scale, rtol=0.0
    )


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native formula runtime and shared GPU lease",
)
def test_native_formula_baseline_follows_retained_display_scale_changes(tmp_path: Any) -> None:
    from gsp import FrameUpdate
    from gsp.protocol import FigureImageLayer, FigureLayerPhase
    from gsp_datoviz.session import DatovizSession

    base = _scene(
        (30.0, 20.0), anchor_y=TextAnchorY.BASELINE, string=r"$\genfrac{}{}{12.5}{0}{x_i}{y_j}$"
    )
    base = replace(
        base,
        visuals=(replace(base.visuals[0], markup=TextMarkup.MATHTEXT, font_size_px=48.0),),
    )
    layer = FigureImageLayer(
        "underlay", np.full((300, 400, 4), 255, np.uint8), FigureLayerPhase.UNDERLAY
    )
    base = replace(base, figure_layers=(layer,))
    expected = {}
    for scale in (1.0, 2.0):
        scene = replace(
            base,
            canvas_size=replace(base.canvas_size, requested_device_scale=scale),
            figure_layers=(
                replace(
                    layer, image=np.full((round(300 * scale), round(400 * scale), 4), 255, np.uint8)
                ),
            ),
        )
        with DatovizSession(request=SessionRequest()) as session:
            expected[scale] = session.render(scene).capture_png_bytes()
        (tmp_path / f"fresh-{scale}.png").write_bytes(expected[scale])
    with DatovizSession(request=SessionRequest()) as session:
        rendered = session.render(base)
        assert rendered.capture_png_bytes() == expected[1.0]

        def prepare(request):
            canvas = request.resolved_canvas
            resized = replace(
                layer,
                image=np.full(
                    (canvas.framebuffer_height, canvas.framebuffer_width, 4), 255, np.uint8
                ),
            )
            return FrameUpdate.from_request(request, (resized,))

        session.on_prepare_frame(prepare)
        for revision, scale in enumerate((2.0, 1.0)):
            session.refresh_frame(
                expected_revision=revision,
                source_generation=revision + 1,
                canvas_size=replace(base.canvas_size, requested_device_scale=scale),
            )
            png = rendered.capture_png_bytes()
            (tmp_path / f"retained-{scale}.png").write_bytes(png)
            assert png == expected[scale]
