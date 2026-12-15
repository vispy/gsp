"""GSP-SCENE-036 lowering: label colours and the minor grid (Datoviz checkpoint2 style)."""

import ctypes
import os
from types import SimpleNamespace

import pytest
from gsp.protocol import AxisGuideStyle, StrokeDash
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.capabilities import _label_colors_ready, _minor_grid_ready
from gsp_datoviz.guides import _configure_axis_review_style, apply_guide_tick_colors


class _Dash(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32),
        ("pattern_px", ctypes.c_float * 8),
        ("offset_px", ctypes.c_float),
        ("cap", ctypes.c_int32),
    ]


class _Style(ctypes.Structure):
    _fields_ = [
        ("show_minor_ticks", ctypes.c_bool),
        ("grid_color", ctypes.c_ubyte * 4),
        ("has_tick_label_color", ctypes.c_bool),
        ("tick_label_color", ctypes.c_ubyte * 4),
        ("has_axis_label_color", ctypes.c_bool),
        ("axis_label_color", ctypes.c_ubyte * 4),
        ("show_minor_grid", ctypes.c_bool),
        ("minor_grid_color", ctypes.c_ubyte * 4),
        ("minor_grid_width", ctypes.c_float),
        ("minor_grid_dash", _Dash),
    ]


class _OldStyle(ctypes.Structure):
    _fields_ = [("show_minor_ticks", ctypes.c_bool), ("grid_color", ctypes.c_ubyte * 4)]


def _dvz(style_type):
    calls = []
    return calls, SimpleNamespace(
        DvzAxisStyle=style_type,
        dvz_axis_style=style_type,
        dvz_axis_set_style=lambda axis, style: calls.append(style) or 0,
    )


def test_label_colours_set_their_native_switches():
    calls, dvz = _dvz(_Style)
    style = AxisGuideStyle(tick_label_rgba=(1, 0, 0, 1), axis_label_rgba=(0, 0, 1, 0.5))
    _configure_axis_review_style(dvz, object(), guide_style=style)
    (native,) = calls
    assert native.has_tick_label_color and tuple(native.tick_label_color) == (255, 0, 0, 255)
    assert native.has_axis_label_color and tuple(native.axis_label_color) == (0, 0, 255, 128)
    assert not native.show_minor_grid


def test_unset_label_colours_keep_the_theme():
    calls, dvz = _dvz(_Style)
    _configure_axis_review_style(dvz, object(), guide_style=AxisGuideStyle())
    (native,) = calls
    assert not native.has_tick_label_color and not native.has_axis_label_color


def test_minor_grid_reaches_the_native_style():
    calls, dvz = _dvz(_Style)
    style = AxisGuideStyle(
        minor_grid_rgba=(0.5, 0.5, 0.5, 1.0),
        minor_grid_width_px=0.5,
        minor_grid_dash=StrokeDash((2.0, 1.0)),
    )
    _configure_axis_review_style(
        dvz, object(), guide_style=style, show_minor_ticks=True, show_minor_grid=True, px_scale=2.0
    )
    (native,) = calls
    assert native.show_minor_grid and native.minor_grid_width == 1.0
    # Opaque guide-grid colours are lowered like the major grid (R-GRID-OPAQUE).
    assert tuple(native.minor_grid_color) == (128, 128, 128, 254)
    assert native.minor_grid_dash.count == 2
    assert tuple(native.minor_grid_dash.pattern_px[:2]) == (2.0, 1.0)


def test_runtimes_without_the_fields_refuse_and_do_not_advertise():
    _, dvz = _dvz(_OldStyle)
    assert not _label_colors_ready(dvz) and not _minor_grid_ready(dvz)
    assert _label_colors_ready(_dvz(_Style)[1]) and _minor_grid_ready(_dvz(_Style)[1])
    with pytest.raises(DatovizV04Unsupported, match="tick_label_rgba"):
        apply_guide_tick_colors(_OldStyle(), AxisGuideStyle(tick_label_rgba=(0, 0, 0, 1)))
    with pytest.raises(DatovizV04Unsupported, match="minor grid"):
        _configure_axis_review_style(
            dvz, object(), guide_style=AxisGuideStyle(), show_minor_grid=True
        )


def test_installed_runtime_advertises_gsp_scene_036_when_present():

    datoviz = pytest.importorskip("datoviz")
    fields = {f[0] for f in datoviz.DvzAxisStyle._fields_}
    assert _minor_grid_ready(datoviz) == ("show_minor_grid" in fields)
    assert _label_colors_ready(datoviz) == ("has_tick_label_color" in fields)


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)
def test_native_minor_grid_and_label_colours_are_drawn():
    import io

    import datoviz
    from gsp.backends import SessionRequest
    from gsp.protocol import (
        AxisDimension,
        AxisGuide,
        AxisSide,
        CanvasSize,
        ExplicitPanelLayoutV1,
        MinorTickSpec,
        NormalizedRenderTargetRect,
        Panel,
        PanelPlacement,
        TickSpec,
        View2D,
    )
    from gsp.scene import Scene
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    if not (_minor_grid_ready(datoviz) and _label_colors_ready(datoviz)):
        pytest.skip("Datoviz wheel predates GSP-SCENE-036 axis style fields")

    def reds(minor_grid):
        view = View2D("view:a", "panel:a", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
        style = AxisGuideStyle(
            minor_grid_rgba=(1.0, 0.0, 0.0, 1.0),
            minor_grid_width_px=2.0,
            tick_label_rgba=(0.0, 0.0, 1.0, 1.0),
        )
        scene = Scene(
            "scene:minor-grid",
            (Panel("panel:a"),),
            ExplicitPanelLayoutV1(
                (PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)
            ),
            views2d=(view,),
            axis_guides=(
                AxisGuide(
                    "g:x",
                    view.id,
                    AxisDimension.X,
                    AxisSide.BOTTOM,
                    tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()),
                    minor_grid_visible=minor_grid,
                    style=style,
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
        blues = sum(
            1
            for y in range(image.height)
            for x in range(image.width)
            if (p := image.getpixel((x, y)))[2] > 150 and p[0] < 80 and p[1] < 80
        )
        return sum(1 for p in row if p[0] > 200 and p[1] < 80), blues

    off, blue = reds(False)
    on, _ = reds(True)
    assert off == 0 and on >= 10  # minor grid lines cross the middle row
    assert blue > 20  # blue tick labels


def test_explicit_ticks_beyond_the_native_axis_capacity_are_refused_with_a_code():
    from gsp.protocol import AxisDimension, AxisGuide, AxisSide, TickSpec, TickSpecKind
    from gsp_datoviz._axis_scales import EXPLICIT_TICKS_MAX, refuse_explicit_tick_overflow

    def guide(count):
        values = tuple(float(i) for i in range(count))
        spec = TickSpec(kind=TickSpecKind.EXPLICIT, target_count=None, explicit_values=values)
        return AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, tick_spec=spec)

    refuse_explicit_tick_overflow((guide(EXPLICIT_TICKS_MAX),))
    with pytest.raises(DatovizV04Unsupported, match="^GSP_AXIS_EXPLICIT_TICKS_OVERFLOW: .*100"):
        refuse_explicit_tick_overflow((guide(100),))


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)
def test_native_panel_title_colour_is_drawn():
    import io

    from gsp.backends import SessionRequest
    from gsp.protocol import (
        AxisDimension,
        AxisGuide,
        AxisSide,
        CanvasSize,
        ExplicitPanelLayoutV1,
        NormalizedRenderTargetRect,
        Panel,
        PanelPlacement,
        PanelTextGuide,
        PanelTextGuideStyle,
        PanelTextRole,
        View2D,
    )
    from gsp.scene import Scene
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    def greens(title_rgba):
        view = View2D("view:a", "panel:a", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
        style = PanelTextGuideStyle(title_font_size_px=30.0, title_rgba=title_rgba)
        scene = Scene(
            "scene:title",
            (Panel("panel:a"),),
            ExplicitPanelLayoutV1(
                (PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)
            ),
            views2d=(view,),
            axis_guides=(
                AxisGuide("g:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
                AxisGuide("g:y", view.id, AxisDimension.Y, AxisSide.LEFT),
            ),
            panel_text_guides=(
                PanelTextGuide("t", "panel:a", PanelTextRole.TITLE, "Title", style=style),
            ),
            canvas_size=CanvasSize.pixel_exact(400, 300),
        )
        session = DatovizSession(request=SessionRequest())
        try:
            png = session.render(scene).capture_png_bytes()
        finally:
            session.close()
        image = Image.open(io.BytesIO(bytes(png))).convert("RGB")
        return sum(
            1
            for y in range(image.height // 4)
            for x in range(image.width)
            if (p := image.getpixel((x, y)))[1] > 100 and p[0] < 60 and p[2] < 60
        )

    assert greens(None) == 0
    assert greens((0.0, 0.6, 0.0, 1.0)) > 30
