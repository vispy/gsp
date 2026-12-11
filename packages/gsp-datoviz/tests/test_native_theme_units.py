"""C-UNITS: native theme sizes are points resolved with the canvas reference dpi."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    PointVisual,
    View2D,
)
from gsp_datoviz.guides import (
    NATIVE_THEME_AXIS_PT,
    NATIVE_THEME_LEGACY_DPI,
    NATIVE_THEME_MIN_TICK_SPACING_PT,
    NATIVE_THEME_TITLE_PT,
    NATIVE_THEME_VERSION,
    _configure_axis_review_style,
    native_theme_px,
    native_theme_scale,
    renderer_native_theme_scale,
)

LEGACY_PX = {
    "spine_width": 1.75,
    "major_tick_width": 1.5,
    "minor_tick_width": 1.0,
    "grid_width": 1.0,
    "major_tick_length": 7.0,
    "minor_tick_length": 4.0,
    "tick_gap_px": 5.0,
    "label_gap_px": 9.0,
    "tick_size_px": 15.0,
    "label_size_px": 17.0,
}


def test_theme_version_and_tokens_are_anchored_at_96_dpi():
    assert NATIVE_THEME_VERSION == "native-theme.v2"
    assert set(NATIVE_THEME_AXIS_PT) == set(LEGACY_PX)
    legacy = native_theme_scale(NATIVE_THEME_LEGACY_DPI)
    for name, px in LEGACY_PX.items():
        assert native_theme_px(NATIVE_THEME_AXIS_PT[name], legacy) == pytest.approx(px)
    assert native_theme_px(NATIVE_THEME_TITLE_PT, legacy) == pytest.approx(18.0)
    assert native_theme_px(NATIVE_THEME_MIN_TICK_SPACING_PT, legacy) == pytest.approx(100.0)


@pytest.mark.parametrize("dpi", [72.0, 100.0, 150.0, 300.0])
def test_theme_tokens_follow_reference_dpi_and_canvas_scale(dpi):
    assert native_theme_scale(dpi) == pytest.approx(dpi / 72.0)
    assert native_theme_scale(dpi, 2.0) == pytest.approx(2.0 * dpi / 72.0)
    px = native_theme_px(NATIVE_THEME_AXIS_PT["tick_size_px"], native_theme_scale(dpi))
    assert px == pytest.approx(15.0 * dpi / 96.0)


@pytest.mark.parametrize("bad", [(0.0, 1.0), (96.0, 0.0), (float("nan"), 1.0)])
def test_theme_scale_rejects_nonpositive_inputs(bad):
    with pytest.raises(ValueError):
        native_theme_scale(*bad)


def test_renderers_without_a_canvas_keep_legacy_pixels():
    assert renderer_native_theme_scale(SimpleNamespace()) == pytest.approx(96.0 / 72.0)
    assert renderer_native_theme_scale(SimpleNamespace(_native_theme_scale=lambda: 4.0)) == 4.0


def _fake_dvz():
    fields = [(name, None) for name in LEGACY_PX]
    style_type = type("DvzAxisStyle", (), {"_fields_": fields})
    calls = []

    def style_factory():
        style = SimpleNamespace(**{name: -1.0 for name in LEGACY_PX})
        for name in ("spine_color", "major_tick_color", "minor_tick_color", "grid_color"):
            setattr(style, name, [0, 0, 0, 0])
        return style

    def setter(axis, style):
        calls.append(style)
        return 0

    dvz = SimpleNamespace(
        DvzAxisStyle=style_type, dvz_axis_style=style_factory, dvz_axis_set_style=setter
    )
    return dvz, calls


@pytest.mark.parametrize("dpi", [96.0, 300.0])
def test_review_axis_style_applies_scaled_tokens(dpi):
    dvz, calls = _fake_dvz()
    _configure_axis_review_style(dvz, object(), theme_scale=native_theme_scale(dpi))
    (style,) = calls
    for name, px in LEGACY_PX.items():
        assert getattr(style, name) == pytest.approx(px * dpi / 96.0), name


def test_review_axis_style_default_is_the_legacy_theme():
    dvz, calls = _fake_dvz()
    _configure_axis_review_style(dvz, object())
    (style,) = calls
    for name, px in LEGACY_PX.items():
        assert getattr(style, name) == pytest.approx(px), name


def _tick_label_height(dpi: float) -> float:
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    view = View2D("view:axes", "panel:main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    guides = (
        AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
        AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT),
    )
    inches = (4.0, 3.0)
    scene = single_panel_scene(
        id="scene:theme-units",
        view2d=view,
        axis_guides=guides,
        canvas_size=CanvasSize.reference_px(inches[0] * dpi, inches[1] * dpi, reference_dpi=dpi),
        visuals=(
            PointVisual(
                "visual:p",
                np.asarray([[0.5, 0.5]], dtype=np.float32),
                colors=np.asarray([[0, 0, 0, 255]], dtype=np.uint8),
                sizes=4,
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        renderer.capture_png_bytes()
        panel = renderer.resolve_partial_layout_snapshot().only_panel()
        heights = [box.rect_px.height for box in panel.tick_label_boxes]
    assert heights, "native layout reported no tick label boxes"
    return float(np.median(heights))


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_tick_labels_scale_with_reference_dpi():
    """Real-world 1e6bc7ae414ead69_14_0: a 300-dpi figure kept 96-dpi text."""
    low, high = _tick_label_height(96.0), _tick_label_height(288.0)
    assert high / low == pytest.approx(3.0, rel=0.15)
