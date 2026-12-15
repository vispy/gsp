"""GSP-SCENE-034/035 lowering onto the native minor-tick contract r2 (Datoviz 57981c3c1)."""

import ctypes
from types import SimpleNamespace

import pytest
from gsp.protocol import (
    VIEW2D_SCALE_LOG_CAPABILITY,
    VIEW2D_SCALE_SYMLOG_CAPABILITY,
    AxisGuideStyle,
    AxisScale,
    MinorTickSpec,
    TickSpec,
    TickSpecKind,
    View2D,
)
from gsp_datoviz._axis_scales import (
    MINOR_TICKS_OVERFLOW,
    MINOR_TICKS_UNSUPPORTED,
    advertised_view2d_scales,
    apply_log_tick_policy,
    apply_minor_ticks,
    auto_log_spec,
    minor_ticks_ready,
    refuse_minor_tick_overflow,
    refuse_unrealized_minor_ticks,
    set_panel_scales,
    shows_minor_ticks,
    supported_minor_tick_kinds,
    symlog_ready,
)
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.guides import _configure_axis_review_style


class _ScaleDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("kind", ctypes.c_int32),
        ("nonpositive", ctypes.c_int32),
        ("base", ctypes.c_double),
        ("linthresh", ctypes.c_double),
        ("linscale", ctypes.c_double),
    ]


class _Policy(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("log_numticks", ctypes.c_uint32),
        ("minor_locator", ctypes.c_int),
        ("minor_ndivs", ctypes.c_uint32),
        ("minor_sub_count", ctypes.c_uint32),
        ("minor_subs", ctypes.c_double * 16),
    ]


class _LogOnlyPolicy(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("log_numticks", ctypes.c_uint32)]


class _State(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_int),
        ("resolved", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
        ("requested", ctypes.c_uint32),
        ("capacity", ctypes.c_uint32),
    ]


def _dvz(*, minors=True, status=0, requested=10, set_result=0):
    calls = []

    def state_query(axis, ref):
        state = ctypes.cast(ref, ctypes.POINTER(_State)).contents
        assert state.struct_size == ctypes.sizeof(_State)
        state.status, state.requested, state.capacity = status, requested, 128
        return 0

    def set_scale(panel, dim, desc):
        calls.append(("scale", dim, desc.kind, desc.base, desc.linthresh, desc.linscale))
        return 0

    names = dict(
        DvzAxisScaleDesc=_ScaleDesc,
        DvzAxisTickPolicy=_Policy if minors else _LogOnlyPolicy,
        DVZ_DIM_X=0,
        DVZ_DIM_Y=1,
        DVZ_AXIS_SCALE_LOG=1,
        DVZ_AXIS_SCALE_SYMLOG=2,
        DVZ_AXIS_SCALE_NONPOSITIVE_CLIP=0,
        DVZ_AXIS_SCALE_NONPOSITIVE_MASK=1,
        dvz_axis_scale_desc=lambda: _ScaleDesc(40, 0, 0, 0, 10.0, 2.0, 1.0),
        dvz_panel_set_scale=set_scale,
    )
    if minors:
        names.update(
            DVZ_AXIS_MINOR_LOCATOR_SUBDIVIDE=0,
            DVZ_AXIS_MINOR_LOCATOR_AUTO=1,
            DVZ_AXIS_MINOR_STATUS_OK=0,
            DVZ_AXIS_MINOR_STATUS_OVERFLOW=1,
            DvzAxisMinorTickState=_State,
            dvz_axis_minor_tick_state=state_query,
            dvz_axis_set_minor_ticks=lambda axis, values: (
                calls.append(("minor", values)) or set_result
            ),
        )
    return SimpleNamespace(**names), calls


def test_minor_ticks_and_symlog_are_advertised_only_with_the_r2_runtime():
    dvz, _ = _dvz()
    assert minor_ticks_ready(dvz) and symlog_ready(dvz)
    assert advertised_view2d_scales(dvz) == (
        VIEW2D_SCALE_LOG_CAPABILITY,
        VIEW2D_SCALE_SYMLOG_CAPABILITY,
    )
    assert set(supported_minor_tick_kinds(dvz)) == {"auto-linear-v1", "auto-symlog-v1", "explicit"}
    older, _ = _dvz(minors=False)
    assert not minor_ticks_ready(older) and not symlog_ready(older)
    assert advertised_view2d_scales(older) == (VIEW2D_SCALE_LOG_CAPABILITY,)
    assert supported_minor_tick_kinds(older) == ()


def test_symlog_axes_lower_their_threshold_and_scale():
    dvz, calls = _dvz()
    view = View2D(
        "v",
        "p",
        x_range=(-50.0, 50.0),
        y_range=(0.0, 1.0),
        x_scale=AxisScale.symlog(base=10.0, linthresh=0.015, linscale=0.5),
    )
    set_panel_scales(dvz, "p", view)
    assert ("scale", 0, 2, 10.0, 0.015, 0.5) in calls


def test_policy_maps_auto_minor_locators():
    dvz, _ = _dvz()
    policy = _Policy()
    apply_log_tick_policy(policy, TickSpec(minor=MinorTickSpec.auto_linear()), dvz)
    assert (policy.minor_locator, policy.minor_ndivs) == (1, 0)  # n='auto'
    apply_log_tick_policy(policy, TickSpec(minor=MinorTickSpec.auto_linear(3)), dvz)
    assert policy.minor_ndivs == 3
    policy = _Policy()
    apply_log_tick_policy(
        policy, TickSpec.auto_symlog(minor=MinorTickSpec.auto_symlog((2.0, 5.0))), dvz
    )
    assert (policy.minor_locator, policy.minor_sub_count) == (1, 2)
    assert list(policy.minor_subs[:2]) == [2.0, 5.0]
    policy = _Policy()
    apply_log_tick_policy(policy, TickSpec(minor=MinorTickSpec.explicit((0.5,))), dvz)
    assert policy.minor_locator == 0  # explicit minors are set separately
    older, _ = _dvz(minors=False)
    with pytest.raises(DatovizV04Unsupported, match=MINOR_TICKS_UNSUPPORTED):
        apply_log_tick_policy(_LogOnlyPolicy(), TickSpec(minor=MinorTickSpec.auto_linear()), older)


def test_explicit_minors_are_set_cleared_and_never_truncated():
    dvz, calls = _dvz()
    apply_minor_ticks(dvz, "axis", TickSpec(minor=MinorTickSpec.explicit((0.25, 0.75))))
    apply_minor_ticks(dvz, "axis", TickSpec())
    assert calls == [("minor", [0.25, 0.75]), ("minor", None)]
    failing, _ = _dvz(set_result=1)
    with pytest.raises(Exception, match=MINOR_TICKS_UNSUPPORTED):
        apply_minor_ticks(failing, "axis", TickSpec(minor=MinorTickSpec.explicit((0.5,))))


def test_overflowing_initial_view_is_refused():
    ok, _ = _dvz(status=0)
    refuse_minor_tick_overflow(ok, "axis", "x")
    overflow, _ = _dvz(status=1, requested=195)
    with pytest.raises(DatovizV04Unsupported, match=f"{MINOR_TICKS_OVERFLOW}.*195"):
        refuse_minor_tick_overflow(overflow, "axis", "x")


def test_preflight_refuses_minor_and_symlog_content_an_older_runtime_lacks():
    guide = SimpleNamespace(id="gx", tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()))
    symlog = SimpleNamespace(id="gx", tick_spec=TickSpec.auto_symlog())
    dvz, _ = _dvz()
    refuse_unrealized_minor_ticks(dvz, (guide, symlog))
    older, _ = _dvz(minors=False)
    with pytest.raises(DatovizV04Unsupported, match=MINOR_TICKS_UNSUPPORTED):
        refuse_unrealized_minor_ticks(older, (guide,))
    with pytest.raises(DatovizV04Unsupported, match="auto-symlog-v1"):
        refuse_unrealized_minor_ticks(older, (symlog,))


def test_minor_specs_need_a_native_policy_and_show_minor_ticks():
    assert auto_log_spec(TickSpec()) is None and not shows_minor_ticks(None)
    spec = TickSpec(
        TickSpecKind.EXPLICIT, (0.0, 1.0), target_count=None, minor=MinorTickSpec.auto_linear()
    )
    assert auto_log_spec(spec) is spec and shows_minor_ticks(spec)
    assert auto_log_spec(TickSpec.auto_symlog()) is not None
    assert not shows_minor_ticks(TickSpec.auto_symlog())


def test_minor_tick_style_and_colours_reach_the_native_style():
    class Style(ctypes.Structure):
        _fields_ = [
            ("show_major_ticks", ctypes.c_bool),
            ("show_minor_ticks", ctypes.c_bool),
            ("minor_tick_length", ctypes.c_float),
            ("minor_tick_width", ctypes.c_float),
            ("spine_width", ctypes.c_float),
            ("spine_color", ctypes.c_ubyte * 4),
            ("major_tick_color", ctypes.c_ubyte * 4),
            ("minor_tick_color", ctypes.c_ubyte * 4),
            ("grid_color", ctypes.c_ubyte * 4),
        ]

    calls = []
    dvz = SimpleNamespace(
        dvz_axis_style=Style, dvz_axis_set_style=lambda axis, style: calls.append(style) or 0
    )
    style = AxisGuideStyle(
        minor_tick_length_px=4.0,
        minor_tick_width_px=2.0,
        tick_rgba=(0.0, 0.0, 1.0, 1.0),
        minor_tick_rgba=(1.0, 0.0, 0.0, 0.5),
        grid_rgba=(0.0, 1.0, 0.0, 0.25),
        spine_rgba=(0.5, 0.5, 0.5, 1.0),
        spine_width_px=3.0,
    )
    _configure_axis_review_style(
        dvz, object(), guide_style=style, show_minor_ticks=True, px_scale=2.0
    )
    (native,) = calls
    assert native.show_minor_ticks
    assert (native.minor_tick_length, native.minor_tick_width) == (8.0, 4.0)
    assert tuple(native.major_tick_color) == (0, 0, 255, 255)
    assert tuple(native.minor_tick_color) == (255, 0, 0, 128)
    assert tuple(native.grid_color) == (0, 255, 0, 64)
    assert tuple(native.spine_color) == (128, 128, 128, 255) and native.spine_width == 6.0


def test_installed_runtime_policy_accepts_the_minor_fields():

    datoviz = pytest.importorskip("datoviz")
    if not minor_ticks_ready(datoviz):
        pytest.skip("Datoviz wheel predates the native minor-tick contract r2")
    policy = datoviz.dvz_axis_tick_policy()
    apply_log_tick_policy(
        policy, TickSpec.auto_symlog(minor=MinorTickSpec.auto_symlog((2.0, 3.0, 4.0))), datoviz
    )
    assert policy.minor_sub_count == 3 and policy.minor_subs[2] == 4.0
    assert policy.minor_locator == int(datoviz.DVZ_AXIS_MINOR_LOCATOR_AUTO)


@pytest.mark.skipif(
    __import__("os").environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)
def test_native_dense_auto_minors_are_refused_and_fitting_ones_render():
    import datoviz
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
    )
    from gsp.scene import Scene
    from gsp_datoviz.session import DatovizSession

    if not minor_ticks_ready(datoviz):
        pytest.skip("Datoviz wheel predates the native minor-tick contract r2")

    def render(divisions):
        view = View2D("view:a", "panel:a", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
        spec = TickSpec(
            TickSpecKind.EXPLICIT,
            (0.0, 0.1, 0.2),
            target_count=None,
            minor=MinorTickSpec.auto_linear(divisions),
        )
        scene = Scene(
            "scene:minors",
            (Panel("panel:a"),),
            ExplicitPanelLayoutV1(
                (PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)
            ),
            views2d=(view,),
            axis_guides=(
                AxisGuide("g:x", view.id, AxisDimension.X, AxisSide.BOTTOM, tick_spec=spec),
                AxisGuide("g:y", view.id, AxisDimension.Y, AxisSide.LEFT),
            ),
            canvas_size=CanvasSize.pixel_exact(400, 300),
        )
        session = DatovizSession(request=SessionRequest())
        try:
            return session.render(scene).capture_png_bytes()
        finally:
            session.close()

    # A 0.1 major step over [0, 1]: 10 divisions place 98 minors, 20 place 198.
    assert render(10)
    with pytest.raises(DatovizV04Unsupported, match=f"{MINOR_TICKS_OVERFLOW}.*198"):
        render(20)


def test_opaque_grid_colour_is_lowered_just_below_opaque():
    """Native draws no grid with alpha 255; 254 stays within one 8-bit level of it."""
    from gsp.protocol import AxisGuideStyle
    from gsp_datoviz.guides import GRID_ALPHA_MAX, apply_guide_tick_colors

    class Style:
        def __init__(self):
            self.grid_color = [0, 0, 0, 0]
            self.spine_color = [0, 0, 0, 0]

    style = Style()
    apply_guide_tick_colors(
        style, AxisGuideStyle(grid_rgba=(0.8, 0.8, 0.8, 1.0), spine_rgba=(0.5, 0.5, 0.5, 1.0))
    )
    assert tuple(style.grid_color) == (204, 204, 204, GRID_ALPHA_MAX) == (204, 204, 204, 254)
    assert tuple(style.spine_color) == (128, 128, 128, 255)


@pytest.mark.skipif(
    __import__("os").environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)
def test_native_opaque_grid_colour_is_drawn():
    """An opaque source grid colour still shows (lowered to alpha 254)."""
    import io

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

    view = View2D("view:a", "panel:a", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
    style = AxisGuideStyle(grid_rgba=(1.0, 0.0, 0.0, 1.0))
    scene = Scene(
        "scene:grid",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        views2d=(view,),
        axis_guides=(
            AxisGuide(
                "g:x", view.id, AxisDimension.X, AxisSide.BOTTOM, grid_visible=True, style=style
            ),
            AxisGuide(
                "g:y", view.id, AxisDimension.Y, AxisSide.LEFT, grid_visible=True, style=style
            ),
        ),
        canvas_size=CanvasSize.pixel_exact(400, 300),
    )
    session = DatovizSession(request=SessionRequest())
    try:
        png = session.render(scene).capture_png_bytes()
    finally:
        session.close()
    image = Image.open(io.BytesIO(bytes(png))).convert("RGB")
    reds = sum(
        1
        for x in range(image.width)
        if (pixel := image.getpixel((x, image.height // 2)))[0] > 200 and pixel[1] < 60
    )
    assert reds >= 4  # vertical grid lines crossing the middle row
