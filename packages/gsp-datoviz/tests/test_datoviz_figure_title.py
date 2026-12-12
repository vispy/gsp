"""GSP-SCENE-017 Datoviz realization: a native title on a viewless band panel."""

from io import BytesIO
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from gsp import Scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    FigureTitleGuide,
    FigureTitleGuideStyle,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PointVisual,
    View2D,
    VisualAttachment,
)
from gsp_datoviz._figure_title import add_figure_title
from gsp_datoviz._state import DatovizV04Unsupported

BAND = NormalizedRenderTargetRect(0.0, 0.0, 1.0, 0.1)


def _renderer(*, title_ok: bool = True, layout_status: int = 0) -> Any:
    calls: dict[str, Any] = {}

    def set_layout(title: Any, reserve: float, gap: float) -> int:
        calls["layout"] = (reserve, gap)
        return layout_status

    def set_style(title: Any, style: Any) -> int:
        calls["style"] = style
        return 0

    dvz = SimpleNamespace(
        dvz_panel_desc=lambda: SimpleNamespace(x=0, y=0, width=0, height=0),
        dvz_panel=lambda figure, desc: desc,
        dvz_panel_title_desc=lambda: SimpleNamespace(text=None, gap_px=6.0),
        dvz_panel_title=lambda panel, desc: (panel, desc.text, desc.gap_px) if title_ok else None,
        dvz_panel_title_set_style=set_style,
        dvz_panel_title_set_layout=set_layout,
        dvz_text_style=lambda: SimpleNamespace(
            size_px=18.0, color=[255] * 4, bold=False, renderer=0
        ),
    )
    return SimpleNamespace(
        dvz=dvz,
        figure=object(),
        background_rgba8=(255, 255, 255, 255),
        resolved_canvas=SimpleNamespace(canvas_height_px=480),
        _scale_canvas_px=lambda value: value,
        figure_title_handles={},
        calls=calls,
    )


def test_band_panel_title_is_centred_with_theme_defaults() -> None:
    renderer = _renderer()
    add_figure_title(renderer, FigureTitleGuide("guide:ft", "Überblick", BAND))
    panel, title = renderer.figure_title_handles["guide:ft"]
    assert (panel.x, panel.y, panel.width, panel.height) == (0.0, 0.0, 1.0, 0.1)
    # Created with no gap so the default 18 px probe fits, then centred.
    assert title == (panel, "Überblick".encode(), 0.0)
    style = renderer.calls["style"]
    assert style.size_px == 18.0 and style.bold is False
    assert list(style.color) == [32, 32, 32, 255]
    assert renderer.calls["layout"] == pytest.approx((0.0, (48 - 1.2 * 18 - 1) / 2))


def test_explicit_style_reaches_native_text_style() -> None:
    renderer = _renderer()
    style = FigureTitleGuideStyle(font_size_px=24.0, bold=True, color_rgba=(1, 0, 0, 1))
    add_figure_title(renderer, FigureTitleGuide("guide:ft", "T", BAND, style=style))
    native = renderer.calls["style"]
    assert (native.size_px, native.bold, tuple(native.color)) == (24.0, True, (255, 0, 0, 255))
    assert renderer.calls["layout"][1] == pytest.approx((48 - 1.2 * 24 - 1) / 2)


@pytest.mark.parametrize("bold", [False, True])
def test_formula_title_measurement_uses_the_drawing_style(monkeypatch, bold) -> None:
    from gsp.protocol import TextMarkup
    from gsp_datoviz import _figure_title

    renderer = _renderer()
    measured = []

    def box(dvz, scene, text, size, style):
        measured.append((size, style.renderer, style.bold))
        return (30.0, 8.0)

    renderer.scene = object()
    renderer.dvz.DVZ_TEXT_MARKUP_MATHTEXT = 1
    monkeypatch.setattr(_figure_title, "native_formula_box_extent", box)
    guide = FigureTitleGuide(
        "guide:ft",
        "$x$",
        BAND,
        style=FigureTitleGuideStyle(font_size_px=24.0, bold=bold),
        markup=TextMarkup.MATHTEXT,
    )
    add_figure_title(renderer, guide)
    style = renderer.calls["style"]
    assert measured == [(24.0, style.renderer, bold)]
    assert renderer.calls["layout"][1] == pytest.approx((48 - 38 - 1) / 2)


@pytest.mark.parametrize("bold", [False, True])
@pytest.mark.parametrize("text", ["Plain gyp", "Literal $x$"])
def test_plain_title_gap_uses_measured_native_font_box(monkeypatch, bold, text) -> None:
    from gsp.protocol import TextMarkup
    from gsp_datoviz import _figure_title

    renderer = _renderer()
    renderer.scene = object()
    calls = []

    def box(dvz, scene, string, size, style, markup):
        calls.append((scene, string, size, style.renderer, style.bold, markup))
        return (24.0, 8.0)

    monkeypatch.setattr(_figure_title, "native_text_box_extent", box)
    guide = FigureTitleGuide(
        "guide:ft", text, BAND, style=FigureTitleGuideStyle(font_size_px=24.0, bold=bold)
    )
    add_figure_title(renderer, guide)
    style = renderer.calls["style"]
    assert calls == [(renderer.scene, text, 24.0, style.renderer, bold, TextMarkup.PLAIN)]
    line = max(1.2 * 24, 32)
    assert renderer.calls["layout"][1] == pytest.approx(max(0, (48 - line - 1) / 2))


def test_native_rejections_fail_explicitly() -> None:
    guide = FigureTitleGuide("guide:ft", "T", BAND)
    with pytest.raises(DatovizV04Unsupported, match="rejected the figure title"):
        add_figure_title(_renderer(title_ok=False), guide)
    with pytest.raises(Exception, match="does not fit its band"):
        add_figure_title(_renderer(layout_status=1), guide)
    renderer = _renderer()
    del renderer.dvz.dvz_panel_title_set_layout
    with pytest.raises(DatovizV04Unsupported, match="native panel title API"):
        add_figure_title(renderer, guide)


def _two_panel_scene(band: float) -> Scene:
    panels, placements, views, visuals, attachments = [], [], [], [], []
    for index in range(2):
        panel_id, view_id, visual_id = f"panel:{index}", f"view:{index}", f"visual:{index}"
        panels.append(Panel(panel_id))
        top = band + index * (1 - band) / 2
        placements.append(
            PanelPlacement(panel_id, NormalizedRenderTargetRect(0.0, top, 1.0, (1 - band) / 2))
        )
        views.append(View2D(view_id, panel_id, (0, 1), (0, 1)))
        visuals.append(
            PointVisual(
                visual_id,
                np.asarray([[0.5, 0.5]], np.float32),
                colors=np.asarray([[230, 60, 60, 255]], np.uint8),
                sizes=20,
                coordinate_space=CoordinateSpace.DATA,
            )
        )
        attachments.append(VisualAttachment(visual_id, panel_id, view_id))
    return Scene(
        "scene:figure-title",
        tuple(panels),
        ExplicitPanelLayoutV1(tuple(placements)),
        visuals=tuple(visuals),
        views2d=tuple(views),
        attachments=tuple(attachments),
        figure_title_guides=(
            FigureTitleGuide(
                "guide:ft", "Figure title", NormalizedRenderTargetRect(0.0, 0.0, 1.0, band)
            ),
        ),
        canvas_size=CanvasSize.reference_px(640, 480, reference_dpi=100),
    )


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_capture_draws_title_inside_band_only(tmp_path: Any) -> None:
    from PIL import Image
    from gsp_datoviz.session import DatovizSession

    band = 0.1
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(_two_panel_scene(band))
        png = renderer.capture_png_bytes()
        (tmp_path / "figure-title.png").write_bytes(png)
        assert any(d.startswith("figure_title_native") for d in session.diagnostics)
    rgba = np.asarray(Image.open(BytesIO(png)).convert("RGB")).astype(int)
    height, width = rgba.shape[:2]
    band_rows = round(band * height)
    ink = rgba.sum(axis=2) < 300
    rows, columns = np.nonzero(ink[:band_rows])
    assert len(rows) > 50
    assert abs(float(columns.mean()) - width / 2) < 0.05 * width
    assert abs(float(rows.mean()) - band_rows / 2) < 0.2 * band_rows
    assert rows.min() > 0 and rows.max() < band_rows - 1
