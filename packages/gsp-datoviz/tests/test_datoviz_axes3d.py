"""ARCH-3D-1 stage 3D-5: Datoviz lowering of DataBox3D and Axes3DGuide.

GPU-free tests cover the probes, refusals and float64 offset handling. Native tests
(``GSP_NATIVE_AXIS_QUALIFICATION=1``) render offscreen scenes on the matched runtime and compare
the native selection, marker placement and queries with the GSP reference.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    Axes3DGuide,
    Axis3DSpec,
    CanvasSize,
    CoordinateSpace,
    DataBox3D,
    Orbit3DPayload,
    PointVisual,
    SphereVisual,
    TEXT_MARKUP_CAPABILITIES,
    TextMarkup,
    TickSpec,
    TickSpecKind,
    orbit_view3d,
    project_view3d_data_point,
    resolve_view3d_axes3d_selection,
)
from gsp_datoviz import _axes3d, _text_markup
from gsp_datoviz._state import DatovizV04Unsupported

from conformance.axes3d_support import axes3d_scene, orbit_view3d as orbit_fixture

LIMITS = ((-3.0, 3.0), (-2.0, 2.0), (-1.0, 1.5))
OFFSET_LIMITS = ((1.0e6, 1.0e6 + 6.0), (-2.0, 2.0), (5.0e7, 5.0e7 + 2.5))
NATIVE = os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") == "1"
native = pytest.mark.skipif(
    not NATIVE, reason="native Datoviz capture runs in the GPU qualification lane"
)


@pytest.fixture
def axes3d_shots():
    """Save captures to ``GSP_AXES3D_SHOTS_DIR`` when set (qualification evidence)."""
    root = os.environ.get("GSP_AXES3D_SHOTS_DIR")

    def save(name: str, png: bytes) -> None:
        if root:
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, f"{name}.png"), "wb") as handle:
                handle.write(png)

    return save


# ---------------------------------------------------------------------------------------------
# GPU-free: probes and advertisement
# ---------------------------------------------------------------------------------------------


def _record(size: int) -> type:
    return type("R", (ctypes.Structure,), {"_fields_": [("pad", ctypes.c_ubyte * size)]})


def _fake_dvz(*, drop: str | None = None, sizes: dict[str, int] | None = None) -> SimpleNamespace:
    names = {
        name: (lambda *a: 0) for name in (*_axes3d.DATA_BOX3D_FUNCTIONS, *_axes3d.AXES3D_FUNCTIONS)
    }
    records = {**_axes3d.DATA_BOX3D_RECORDS, **_axes3d.AXES3D_RECORDS, **(sizes or {})}
    names.update({name: _record(size) for name, size in records.items()})
    names.update({name: index for index, name in enumerate(_axes3d.AXES3D_CONSTANTS)})
    if drop:
        names.pop(drop)
    return SimpleNamespace(**names)


def test_probes_advertise_both_capabilities_only_when_symbols_and_sizes_match():
    assert _axes3d.datoviz_axes3d_capabilities(_fake_dvz()) == (
        DATA_BOX3D_CAPABILITY,
        AXES3D_GUIDE_CAPABILITY,
    )
    assert _axes3d.datoviz_axes3d_capabilities(_fake_dvz(drop="dvz_axes3d_selection")) == (
        DATA_BOX3D_CAPABILITY,
    )
    assert _axes3d.datoviz_axes3d_capabilities(_fake_dvz(sizes={"DvzAxes3DStyle": 120})) == (
        DATA_BOX3D_CAPABILITY,
    )
    assert _axes3d.datoviz_axes3d_capabilities(_fake_dvz(drop="dvz_panel_set_data_box3d")) == ()
    assert _axes3d.datoviz_axes3d_capabilities(_fake_dvz(sizes={"DvzPanelDataBox3D": 72})) == ()
    old = SimpleNamespace(dvz_panel_view3d_desc=lambda: None)  # an rc3-shaped module
    assert _axes3d.datoviz_axes3d_capabilities(old) == ()
    assert any("DvzAxes3DStyle" in d for d in _axes3d.datoviz_axes3d_diagnostics(old))


def test_matched_wheel_bindings_pass_the_probes_without_a_device():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_panel_axes3d"):
        pytest.skip("installed Datoviz predates the native 3D axes contract")
    assert _axes3d.datoviz_axes3d_diagnostics(datoviz) == ()
    # The matched wheel also has the weighted alpha mode, so it advertises the pass order.
    assert _axes3d.datoviz_axes3d_capabilities(datoviz) == (
        DATA_BOX3D_CAPABILITY,
        AXES3D_GUIDE_CAPABILITY,
        "view3d.depth_order.v1",
    )


# ---------------------------------------------------------------------------------------------
# GPU-free: refusals
# ---------------------------------------------------------------------------------------------


def _scene(**kwargs):
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=kwargs.pop("limits", LIMITS))
    return axes3d_scene(view, **kwargs)


BOTH = (DATA_BOX3D_CAPABILITY, AXES3D_GUIDE_CAPABILITY)


def test_scene_is_refused_by_name_without_the_capabilities():
    scene = _scene()
    with pytest.raises(
        DatovizV04Unsupported, match="view3d_data_box_not_supported.*axes3d_not_supported"
    ):
        _axes3d.refuse_unrealized_axes3d(scene, ())
    with pytest.raises(DatovizV04Unsupported, match="^axes3d_not_supported"):
        _axes3d.refuse_unrealized_axes3d(scene, (DATA_BOX3D_CAPABILITY,))
    _axes3d.refuse_unrealized_axes3d(scene, BOTH)
    # A data box without a guide needs only the data-box capability.
    _axes3d.refuse_unrealized_axes3d(_scene(with_guide=False), (DATA_BOX3D_CAPABILITY,))


def test_guide_without_data_box_is_refused_not_approximated():
    scene = _scene()
    view = replace(scene.views3d[0], data_box=None)
    bare = replace(scene, views3d=(view,))
    with pytest.raises(DatovizV04Unsupported, match="require View3D .* DataBox3D"):
        _axes3d.refuse_unrealized_axes3d(bare, BOTH)


def test_too_many_explicit_ticks_and_box_spheres_are_refused():
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS)
    ticks = TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=tuple(np.linspace(-3, 3, 65)))
    guide = Axes3DGuide(
        id="guide:a", view_id=view.id, limits=LIMITS, axes=(Axis3DSpec(tick_spec=ticks),) * 3
    )
    with pytest.raises(DatovizV04Unsupported, match="axes3d_tick_spec_invalid"):
        _axes3d.refuse_unrealized_axes3d(axes3d_scene(view, guide=guide), BOTH)
    scene = _scene()
    sphere = SphereVisual(
        id="visual:sphere",
        positions=np.zeros((1, 3)),
        colors=np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        radii=0.1,
        coordinate_space=CoordinateSpace.DATA,
    )
    attachment = replace(scene.attachments[0], visual_id=sphere.id)
    with_sphere = replace(
        scene, visuals=(*scene.visuals, sphere), attachments=(*scene.attachments, attachment)
    )
    with pytest.raises(DatovizV04Unsupported, match="view3d_data_box_visual_unsupported"):
        _axes3d.refuse_unrealized_axes3d(with_sphere, BOTH)


class _NoNativeCalls:
    """A runtime stand-in that fails the test on any native call."""

    dvz_axes3d_set_label_markup = None

    def __getattr__(self, name: str):
        raise AssertionError(f"native call {name} before the 3D label markup refusal")


def _math_label_scene(label: str | None = "$z_0$"):
    scene = _scene()
    guide = scene.axes3d_guides[0]
    axes = (replace(guide.axes[0], label_text=label, label_markup=TextMarkup.MATHTEXT),)
    guide = replace(guide, axes=(*axes, *guide.axes[1:]))
    return replace(scene, axes3d_guides=(guide,))


SITE = (
    "GSP_TEXT_MARKUP_UNSUPPORTED: axis3d_label 'guide:axes3d.x': missing markup setter "
    "dvz_axes3d_set_label_markup"
)


@pytest.mark.parametrize("advertised", [(), TEXT_MARKUP_CAPABILITIES])
def test_mathtext_axis3d_labels_are_refused_by_site_with_or_without_the_capability(advertised):
    """An older binding must fail by site even when it advertises general mathtext."""
    scene = _math_label_scene()
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(_NoNativeCalls(), scene, advertised)
    assert str(error.value) == SITE


def test_mathtext_axis3d_labels_are_refused_before_native_resources():
    """The lowering guard runs before the DATA box and the 3D axes are created."""
    scene = _math_label_scene()
    renderer = SimpleNamespace(view3d=scene.views3d[0], dvz=_NoNativeCalls(), axes3d_panels={})
    with pytest.raises(DatovizV04Unsupported) as error:
        _axes3d.configure_axes3d_panel(renderer, scene, scene.panels[0].id)
    assert str(error.value) == SITE
    assert renderer.axes3d_panels == {}


def test_plain_and_empty_axis3d_labels_need_no_markup_setter():
    _text_markup.preflight_axes3d_text(_NoNativeCalls(), _scene().axes3d_guides)
    # MATHTEXT without a label string has nothing to draw.
    _text_markup.preflight_axes3d_text(_NoNativeCalls(), _math_label_scene(None).axes3d_guides)
    _text_markup.refuse_unrealized_text_markup(_NoNativeCalls(), _scene(), ())


def _math_runtime():
    from test_datoviz_text_markup import _fake_runtime

    dvz = _fake_runtime(parse_only=True)
    dvz.DvzAxes3D = _record(1)
    dvz.dvz_axes3d_style = lambda: SimpleNamespace(axis_label_size_px=16.0)
    dvz.calls = []
    dvz.markup = {}
    dvz.fail_dim = None

    def setter(axes, dim, markup):
        dvz.calls.append(("markup", dim, markup))
        if dim == dvz.fail_dim:
            return -1
        dvz.markup[axes, dim] = markup
        return 0

    setter.argtypes = [ctypes.POINTER(dvz.DvzAxes3D), ctypes.c_int, ctypes.c_int]
    setter.restype = ctypes.c_int32
    dvz.dvz_axes3d_set_label_markup = setter
    return dvz


@pytest.mark.parametrize(
    "field, bad",
    [
        ("argtypes", None),
        ("argtypes", [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
        ("restype", None),
    ],
)
def test_wrong_axes3d_markup_signature_fails_before_parse_or_measure(field, bad):
    dvz = _math_runtime()
    setattr(dvz.dvz_axes3d_set_label_markup, field, bad)
    with pytest.raises(DatovizV04Unsupported, match="axis3d_label 'guide:axes3d.x'.*signature"):
        _text_markup.refuse_unrealized_text_markup(
            dvz, _math_label_scene(), TEXT_MARKUP_CAPABILITIES
        )
    assert not dvz.check_sizes and not dvz.calls


def test_axes3d_math_requires_capability_and_checks_parse_then_measure():
    dvz = _math_runtime()
    with pytest.raises(DatovizV04Unsupported, match="axis3d_label .*text.markup.mathtext.v1"):
        _text_markup.refuse_unrealized_text_markup(dvz, _math_label_scene(), ())
    assert not dvz.check_sizes
    with pytest.raises(DatovizV04Unsupported, match="axis3d_label .*matrix"):
        _text_markup.refuse_unrealized_text_markup(
            dvz, _math_label_scene(r"$\begin{matrix}$"), TEXT_MARKUP_CAPABILITIES
        )
    assert not dvz.measured
    with pytest.raises(DatovizV04Unsupported, match="axis3d_label .*missing_glyph.*16 px"):
        _text_markup.refuse_unrealized_text_markup(
            dvz, _math_label_scene("$你$"), TEXT_MARKUP_CAPABILITIES
        )
    scene = _math_label_scene()
    guide = scene.axes3d_guides[0]
    guide = replace(guide, style=replace(guide.style, axis_label_font_size_px=23.0))
    _text_markup.refuse_unrealized_text_markup(
        dvz, replace(scene, axes3d_guides=(guide,)), TEXT_MARKUP_CAPABILITIES
    )
    _text_markup.refuse_unrealized_text_markup(
        dvz,
        replace(scene, axes3d_guides=(guide,)),
        TEXT_MARKUP_CAPABILITIES,
        canvas_size=CanvasSize.pixel_exact(640, 480).with_requested_device_scale(2.0),
    )
    assert dvz.measured == [("$你$", 16.0), ("$z_0$", 23.0), ("$z_0$", 23.0)]
    assert not dvz.calls


@pytest.mark.parametrize(
    "size, canvas, drawn_px",
    [
        (None, CanvasSize.pixel_exact(640, 480), 32.0),
        (7.8125, CanvasSize.host_logical_px(640, 480), 15.625),
        (7.75, CanvasSize.host_logical_px(640, 480), 15.5),
        (15.625, CanvasSize.pixel_exact(640, 480), 15.625),
        (15.5, CanvasSize.pixel_exact(640, 480), 15.5),
    ],
)
def test_axes3d_hidpi_measurement_matches_formula_draw_size(size, canvas, drawn_px):
    # A 1000 px rule reaches 64 em at 15.625 drawn pixels. Only an authored
    # size is converted from canvas to host units before the native screen scale.
    text = r"$\genfrac{}{}{1000}{}{a}{b}$"
    dvz = _math_runtime()
    scene = _math_label_scene(text)
    guide = scene.axes3d_guides[0]
    guide = replace(guide, style=replace(guide.style, axis_label_font_size_px=size))
    scene = replace(scene, axes3d_guides=(guide,))

    def preflight():
        _text_markup.refuse_unrealized_text_markup(
            dvz,
            scene,
            TEXT_MARKUP_CAPABILITIES,
            canvas_size=canvas.with_requested_device_scale(2.0),
        )

    if drawn_px < 15.625:
        with pytest.raises(DatovizV04Unsupported, match=r"axis3d_label .*limit.space.*15\.5 px"):
            preflight()
    else:
        preflight()
    assert dvz.measured == [(text, drawn_px)]


def test_axes3d_text_buffers_count_utf8_bytes_and_reject_nul_before_parsing():
    dvz = _math_runtime()
    _text_markup.preflight_axes3d_text(dvz, _math_label_scene("$" + "é" * 62 + "a$").axes3d_guides)
    for text in ("$" + "é" * 63 + "$", "$x\0y$"):
        with pytest.raises(DatovizV04Unsupported, match="axis3d_label .*127 UTF-8 bytes"):
            _text_markup.refuse_unrealized_text_markup(
                dvz, _math_label_scene(text), TEXT_MARKUP_CAPABILITIES
            )
    tick = TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(0.0,), explicit_labels=("é" * 64,))
    guide = _scene().axes3d_guides[0]
    with pytest.raises(DatovizV04Unsupported, match="axis3d_tick .*127 UTF-8 bytes"):
        _text_markup.preflight_axes3d_text(
            dvz, (replace(guide, axes=(Axis3DSpec(tick_spec=tick),) * 3),)
        )
    assert not dvz.check_sizes


def _label_renderer():
    class Ticks(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint32),
            ("count", ctypes.c_uint32),
            ("values", ctypes.POINTER(ctypes.c_double)),
            ("labels", ctypes.POINTER(ctypes.c_char_p)),
        ]

    dvz = _math_runtime()
    dvz.DvzAxisTicks = Ticks
    dvz.DVZ_DIM_X, dvz.DVZ_DIM_Y, dvz.DVZ_DIM_Z = 0, 1, 2
    dvz.DVZ_AXES3D_PART_AXIS, dvz.DVZ_AXES3D_PART_GRID, dvz.DVZ_AXES3D_PART_PANE = 1, 2, 4
    axes = object()
    dvz.dvz_panel_axes3d = lambda panel: axes
    dvz.dvz_axes3d_set_parts = lambda axes, dim, parts: dvz.calls.append(("parts", dim, parts))
    dvz.dvz_axes3d_set_label = lambda axes, dim, label: dvz.calls.append(("label", dim, label))
    dvz.dvz_axes3d_set_ticks = lambda axes, dim, t: dvz.calls.append(
        ("ticks", dim, t._obj.values[0], t._obj.labels[0])
    )
    dvz.dvz_axes3d_set_style = lambda *args: 0
    dvz.dvz_axes3d_set_visible = lambda *args: 0
    return SimpleNamespace(dvz=dvz, panel=object(), _scale_canvas_px=float)


@pytest.mark.parametrize("visible", [True, False])
def test_axes3d_label_markup_tracks_dimension_and_leaves_shifted_ticks_plain(visible):
    renderer = _label_renderer()
    dvz = renderer.dvz
    tick = TickSpec(
        kind=TickSpecKind.EXPLICIT, explicit_values=(5.0e7 + 1,), explicit_labels=("$plain$",)
    )
    guide = _scene(limits=OFFSET_LIMITS).axes3d_guides[0]
    guide = replace(
        guide,
        axes=(
            Axis3DSpec(label_text="$literal$"),
            Axis3DSpec(label_markup=TextMarkup.MATHTEXT),
            Axis3DSpec(
                label_text="$z$",
                label_markup=TextMarkup.MATHTEXT,
                axis_visible=visible,
                tick_spec=tick,
            ),
        ),
    )
    state = _axes3d.Axes3DPanelState(
        guide.view_id, DataBox3D(OFFSET_LIMITS), (0.0, 0.0, 5.0e7), OFFSET_LIMITS
    )
    _axes3d._configure_native_axes3d(renderer, state, guide)
    assert dvz.calls == [
        ("parts", 0, 7),
        ("label", 0, b"$literal$"),
        ("markup", 0, 0),
        ("parts", 1, 7),
        ("label", 1, b""),
        ("markup", 1, 0),
        ("parts", 2, 7 if visible else 6),
        ("label", 2, b"$z$"),
        ("markup", 2, 1),
        ("ticks", 2, 1.0, b"$plain$"),
    ]
    dvz.fail_dim = 2
    with pytest.raises(DatovizV04Unsupported, match="axis3d_label 'guide:axes3d.z'.*failed"):
        _axes3d._configure_native_axes3d(renderer, state, guide)


def test_reused_axes_reset_math_markup_for_plain_dollars_and_empty_dimensions():
    renderer = _label_renderer()
    guide = _math_label_scene().axes3d_guides[0]
    state = _axes3d.Axes3DPanelState(guide.view_id, DataBox3D(LIMITS), (0.0, 0.0, 0.0), LIMITS)
    _axes3d._configure_native_axes3d(renderer, state, replace(guide, axes=(guide.axes[0],) * 3))
    axes = state.axes
    assert [renderer.dvz.markup[axes, dim] for dim in range(3)] == [1, 1, 1]
    plain = (
        Axis3DSpec(label_text="$literal$"),
        Axis3DSpec(label_text="", label_markup=TextMarkup.MATHTEXT),
        Axis3DSpec(),
    )
    _axes3d._configure_native_axes3d(renderer, state, replace(guide, axes=plain))
    assert state.axes is axes
    assert [renderer.dvz.markup[axes, dim] for dim in range(3)] == [0, 0, 0]
    assert ("label", 0, b"$literal$") in renderer.dvz.calls


@pytest.mark.parametrize("missing", [True, False])
def test_old_axes_skip_plain_resets_when_setter_missing_or_incompatible(missing):
    renderer = _label_renderer()
    if missing:
        del renderer.dvz.dvz_axes3d_set_label_markup
    else:
        renderer.dvz.dvz_axes3d_set_label_markup.restype = None
    guide = _math_label_scene(None).axes3d_guides[0]
    state = _axes3d.Axes3DPanelState(guide.view_id, DataBox3D(LIMITS), (0.0, 0.0, 0.0), LIMITS)
    _axes3d._configure_native_axes3d(renderer, state, guide)
    assert not renderer.dvz.markup
    assert ("label", 0, b"") in renderer.dvz.calls


# ---------------------------------------------------------------------------------------------
# GPU-free: float64 offsets
# ---------------------------------------------------------------------------------------------


def test_offset_is_applied_only_to_far_from_origin_axes():
    assert _axes3d.data_box_offset(DataBox3D(LIMITS)) == (0.0, 0.0, 0.0)
    assert _axes3d.data_box_offset(DataBox3D(OFFSET_LIMITS)) == (1.0e6, 0.0, 5.0e7)
    # Ratio exactly at the threshold stays unshifted.
    assert _axes3d.data_box_offset(DataBox3D(((999.0, 1000.0), (0, 1), (0, 1)))) == (0, 0, 0)
    assert _axes3d.data_box_offset(DataBox3D(((1000.0, 1001.0), (0, 1), (0, 1))))[0] == 1000.0


def test_shift_is_float64_exact_and_never_mutates_producer_arrays():
    positions = np.array([[1.0e6 + 0.125, 1.5, 5.0e7 + 2.0]], dtype=np.float64)
    original = positions.copy()
    shifted = _axes3d.shift_data_positions("visual:a", positions, (1.0e6, 0.0, 5.0e7))
    assert shifted.tolist() == [[0.125, 1.5, 2.0]]
    assert np.array_equal(positions, original)
    assert shifted.astype(np.float32).tolist() == [[0.125, 1.5, 2.0]]
    assert _axes3d.shift_data_positions("visual:a", positions, None) is positions


def test_float32_positions_on_a_shifted_axis_are_refused():
    positions = np.array([[1.0e6 + 0.125, 1.5, 5.0e7]], dtype=np.float32)
    with pytest.raises(DatovizV04Unsupported, match="view3d_data_box_precision_insufficient"):
        _axes3d.shift_data_positions("visual:a", positions, (1.0e6, 0.0, 5.0e7))


def test_query_offsets_are_restored_to_data_units():
    renderer = SimpleNamespace(
        panel_id="panel:main",
        axes3d_panels={
            "panel:main": _axes3d.Axes3DPanelState(
                view_id="view:axes3d",
                data_box=DataBox3D(OFFSET_LIMITS),
                offset=(1.0e6, 0.0, 5.0e7),
                native_limits=((0.0, 6.0), (-2.0, 2.0), (0.0, 2.5)),
            )
        },
    )
    hit = SimpleNamespace(data_coordinate=(0.5, 1.0))
    result = SimpleNamespace(data_coordinate=(0.5, 1.0), hits=(hit,))
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class R:
        data_coordinate: tuple[float, float] | None
        hits: tuple = ()

    restored = _axes3d.restore_query_offset(renderer, R((0.5, 1.0), (R((0.25, 0.0)),)))
    assert restored.data_coordinate == (1.0e6 + 0.5, 1.0)
    assert restored.hits[0].data_coordinate == (1.0e6 + 0.25, 0.0)
    assert result.data_coordinate == (0.5, 1.0)


# ---------------------------------------------------------------------------------------------
# Native offscreen qualification
# ---------------------------------------------------------------------------------------------


def _render(scene, *, keep_open: bool = False):
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    try:
        renderer = session.render(scene)
        png = bytes(renderer.capture_png_bytes())
        selection = _axes3d.axes3d_native_selection(renderer)
        box = _axes3d.native_data_box(renderer)
        diagnostics = session.diagnostics
    except BaseException:
        session.close()
        raise
    if keep_open:
        return session, renderer, png, selection, box, diagnostics
    session.close()
    return png, selection, box, diagnostics


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _red_centroids(
    image: np.ndarray,
    expected: list[tuple[float, float]],
    radius: int = 7,
    *,
    full_pixels: int | None = None,
):
    """Centroid of saturated red pixels around each expected pixel position.

    With ``full_pixels``, a marker with fewer red pixels is reported as None: the native guide
    overlay (axis lines, ticks, labels) is drawn above DATA by contract, so it may partly cover
    a corner marker, and a partly covered marker has a biased centroid. Markers projected
    within the search window of another marker are also reported as None.
    """
    red = (image[..., 0] > 180) & (image[..., 1] < 80) & (image[..., 2] < 80)
    points = np.asarray(expected, dtype=np.float64)
    out = []
    for x, y in expected:
        # Markers projected closer than the search window merge into one blob: skip them.
        near = np.max(np.abs(points - (x, y)), axis=1) <= 2 * radius
        if full_pixels is not None and int(near.sum()) > 1:
            out.append(None)
            continue
        x0, x1 = int(max(x - radius, 0)), int(min(x + radius + 1, image.shape[1]))
        y0, y1 = int(max(y - radius, 0)), int(min(y + radius + 1, image.shape[0]))
        ys, xs = np.nonzero(red[y0:y1, x0:x1])
        if xs.size == 0 or (full_pixels is not None and xs.size < full_pixels):
            out.append(None)
        else:
            out.append((x0 + xs.mean() + 0.5, y0 + ys.mean() + 0.5))
    return out


def _assert_pixel_snapped(found, expected, *, minimum: int = 10):
    """Fully visible square markers snap to the pixel grid: within half a device pixel per axis."""
    pairs = [(f, e) for f, e in zip(found, expected) if f]
    assert len(pairs) >= minimum, len(pairs)
    tol = 0.5 + 0.05
    errors = [(abs(f[0] - e[0]), abs(f[1] - e[1])) for f, e in pairs]
    assert max(max(dx, dy) for dx, dy in errors) <= tol, errors


def _expected_px(view, positions, size):
    width, height = size
    out = []
    for point in positions:
        ndc = project_view3d_data_point(
            view, tuple(float(v) for v in point), aspect_ratio=width / height
        )
        out.append(((ndc[0] + 1.0) * 0.5 * width, (1.0 - ndc[1]) * 0.5 * height))
    return out


def _compare_selection(native_sel, reference):
    assert native_sel is not None and reference is not None
    for axis, ref in reference.items():
        got = native_sel[axis]
        assert got["status"] == 0, (axis, got)
        assert got["far_side"] == ref.far_side, (axis, got, ref)
        assert got["tick_edge"] == ref.tick_edge, (axis, got, ref)
        assert got["tick_target"] == ref.tick_target, (axis, got, ref)
        assert got["labels_hidden"] == ref.labels_hidden, (axis, got, ref)
        assert abs(got["label_rotation_deg"] - ref.label_rotation_deg) < 0.05, (axis, got, ref)
        assert abs(got["edge_length_px"] - ref.edge_length_px) < 0.05 * max(ref.edge_length_px, 10)


VIEWS = [
    (-60.0, 28.0, True),
    (-50.0, -30.0, True),
    (30.0, 3.0, True),
    (140.0, 25.0, False),
    (210.0, 60.0, False),
    (89.5, 25.0, True),
]


@native
@pytest.mark.parametrize("az, el, perspective", VIEWS)
def test_native_selection_matches_the_gsp_reference(az, el, perspective, axes3d_shots):
    size = (640, 480)
    view = orbit_fixture(
        azimuth_deg=az,
        elevation_deg=el,
        limits=LIMITS,
        box_aspect=(1, 1, 0.7),
        distance=3.4,
        perspective=perspective,
        ortho_half_height=0.9,
    )
    png, selection, box, diagnostics = _render(
        axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*size))
    )
    axes3d_shots(f"view_az{az:g}_el{el:g}_{'persp' if perspective else 'ortho'}", png)
    assert box == {"limits": LIMITS, "box_aspect": (1.0, 1.0, 0.7)}
    _compare_selection(selection, resolve_view3d_axes3d_selection(view, LIMITS, size))
    assert not any(item.startswith("axes3d_adapted") for item in diagnostics)


@native
def test_native_markers_land_on_their_reference_pixels(axes3d_shots):
    size = (640, 480)
    view = orbit_fixture(
        azimuth_deg=-60, elevation_deg=28, limits=LIMITS, box_aspect=(1, 1, 0.7), distance=3.4
    )
    scene = axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*size))
    png, *_ = _render(scene)
    axes3d_shots("markers_reference", png)
    positions = scene.visuals[0].positions
    expected = _expected_px(view, positions, size)
    found = _red_centroids(_image(png), expected, full_pixels=9 * 9)
    _assert_pixel_snapped(found, expected)


@native
def test_native_large_offset_matches_the_unshifted_scene(axes3d_shots):
    size = (640, 480)
    kwargs = dict(azimuth_deg=-60, elevation_deg=28, box_aspect=(1, 1, 0.7), distance=3.4)
    base_limits = tuple((0.0, hi - lo) for lo, hi in OFFSET_LIMITS)
    base_view = orbit_fixture(limits=base_limits, **kwargs)
    offset_view = orbit_fixture(limits=OFFSET_LIMITS, **kwargs)
    base = axes3d_scene(base_view, canvas_size=CanvasSize.pixel_exact(*size))
    shifted_positions = base.visuals[0].positions + np.array([lo for lo, _ in OFFSET_LIMITS])
    offset = axes3d_scene(
        offset_view, positions=shifted_positions, canvas_size=CanvasSize.pixel_exact(*size)
    )
    original = offset.visuals[0].positions.copy()
    base_png, base_sel, _, _ = _render(base)
    png, sel, box, diagnostics = _render(offset)
    axes3d_shots("offset_base", base_png)
    axes3d_shots("offset_1e6_5e7", png)
    assert np.array_equal(offset.visuals[0].positions, original)  # producer array untouched
    assert box["limits"] == ((0.0, 6.0), (-2.0, 2.0), (0.0, 2.5))
    assert any("offset_ticks_frozen" in item for item in diagnostics)
    for axis in "xyz":
        assert sel[axis]["far_side"] == base_sel[axis]["far_side"]
        assert sel[axis]["tick_edge"] == base_sel[axis]["tick_edge"]
    expected = _expected_px(offset_view, shifted_positions, size)
    found_offset = _red_centroids(_image(png), expected)
    found_base = _red_centroids(_image(base_png), expected)
    pairs = [(a, b) for a, b in zip(found_offset, found_base) if a and b]
    assert len(pairs) >= 12
    assert max(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in pairs) < 0.25
    _assert_pixel_snapped(_red_centroids(_image(png), expected, full_pixels=9 * 9), expected)


@native
def test_native_float32_offset_positions_are_refused():
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=OFFSET_LIMITS)
    positions = np.array([[1.0e6 + 1.0, 0.0, 5.0e7 + 1.0]], dtype=np.float32)
    with pytest.raises(DatovizV04Unsupported, match="view3d_data_box_precision_insufficient"):
        _render(
            axes3d_scene(view, positions=positions, canvas_size=CanvasSize.pixel_exact(320, 240))
        )


@native
def test_native_product_session_refuses_mathtext_axis3d_labels_before_rendering():
    """Older 3D-capable runtimes still refuse before creating renderers."""
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        assert set(BOTH) <= set(session.capabilities.view3d_capabilities)
        if callable(getattr(session._dvz, "dvz_axes3d_set_label_markup", None)):
            assert _text_markup.axes3d_markup_diagnostic(session._dvz) is None
            pytest.skip("runtime has the optional 3D markup setter")
        with pytest.raises(DatovizV04Unsupported) as error:
            session.render(_math_label_scene())
        assert str(error.value) == SITE
        assert session._renderers == []
        # The same guide with a PLAIN label renders.
        session.render(_scene())


@native
@pytest.mark.parametrize("device_scale", [1.0, 2.0])
def test_native_selection_is_in_logical_px_at_any_device_scale(device_scale, axes3d_shots):
    size = (480, 360)
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4)
    canvas = CanvasSize.host_logical_px(*size).with_requested_device_scale(device_scale)
    scene = axes3d_scene(view, canvas_size=canvas)
    png, selection, _, _ = _render(scene)
    axes3d_shots(f"dpr{device_scale:g}", png)
    image = _image(png)
    assert image.shape[:2] == (round(size[1] * device_scale), round(size[0] * device_scale))
    # The selection (edge lengths, tick targets) is in logical pixels at any device scale.
    _compare_selection(selection, resolve_view3d_axes3d_selection(view, LIMITS, size))
    # Markers land on their logical reference pixels, scaled to the framebuffer.
    expected = [
        (x * device_scale, y * device_scale)
        for x, y in _expected_px(view, scene.visuals[0].positions, size)
    ]
    side = round(9 * device_scale)
    found = _red_centroids(image, expected, radius=side, full_pixels=side * side)
    _assert_pixel_snapped(found, expected, minimum=8)


@native
@pytest.mark.parametrize("size", [(800, 600), (400, 300), (600, 300)])
def test_native_selection_follows_the_canvas_size(size, axes3d_shots):
    view = orbit_fixture(azimuth_deg=30, elevation_deg=20, limits=LIMITS, distance=3.4)
    png, selection, _, _ = _render(axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*size)))
    axes3d_shots(f"size_{size[0]}x{size[1]}", png)
    _compare_selection(selection, resolve_view3d_axes3d_selection(view, LIMITS, size))


@native
def test_native_camera_update_moves_the_guide_and_keeps_the_box(axes3d_shots):
    size = (640, 480)
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4)
    session, renderer, png, before, _, _ = _render(
        axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*size)), keep_open=True
    )
    try:
        turned = orbit_view3d(view, Orbit3DPayload(delta_yaw_radians=2.4, delta_pitch_radians=0.0))
        renderer.apply_retained_view3d_navigation(turned)
        after_png = bytes(renderer.capture_png_bytes())
        axes3d_shots("camera_update_after", after_png)
        after = _axes3d.axes3d_native_selection(renderer)
        reference = resolve_view3d_axes3d_selection(turned, LIMITS, size)
        _compare_selection(after, reference)
        assert after["x"]["camera_revision"] > before["x"]["camera_revision"]
        assert {a: after[a]["far_side"] for a in "xy"} != {a: before[a]["far_side"] for a in "xy"}
        moved = replace(turned, data_box=DataBox3D(LIMITS, box_aspect=(1, 1, 0.5)))
        with pytest.raises(DatovizV04Unsupported, match="view3d_data_box_invalid"):
            renderer.apply_retained_view3d_navigation(moved)
        assert renderer.view3d == turned
    finally:
        session.close()
    assert renderer.axes3d_panels == {}


@native
def test_native_queries_keep_data_units_and_refuse_mesh_picks():
    from gsp.protocol import (
        QueryCoordinateSpace,
        QueryPayload,
        QueryRequest,
        QueryScope,
        View3DMeshTrianglePickRequest,
    )

    size = (640, 480)
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=OFFSET_LIMITS, distance=3.4)
    positions = np.array([[1.0e6 + 3.0, 0.0, 5.0e7 + 1.25]], dtype=np.float64)
    session, renderer, *_ = _render(
        axes3d_scene(
            view, positions=positions, point_size_px=24.0, canvas_size=CanvasSize.pixel_exact(*size)
        ),
        keep_open=True,
    )
    try:
        ((x, y),) = _expected_px(view, positions, size)
        result = session.query(
            QueryRequest(
                id="query:marker",
                panel_id="panel:main",
                coordinate=(x, y),
                coordinate_space=QueryCoordinateSpace.PANEL,
                scope=QueryScope.DATA,
                # Datoviz point targets advertise identity only; DATA-unit offset restoration
                # is covered GPU-free, and the ray check below covers DATA units natively.
                requested_payload=(QueryPayload.IDENTITY,),
            )
        )
        assert result.hit and result.visual_id == "visual:markers"
        if result.data_coordinate is not None:
            assert abs(result.data_coordinate[0] - (1.0e6 + 3.0)) < 0.05
        ray = renderer.query_view3d_ray_context(
            QueryRequest(
                id="query:ray",
                panel_id="panel:main",
                coordinate=(x, y),
                coordinate_space=QueryCoordinateSpace.PANEL,
                scope=QueryScope.DATA,
            ),
            layout_snapshot_id="layout:datoviz",
        )
        assert ray.hit, ray.diagnostic
        payload = ray.extension_payload
        near, far = payload.near_data_point, payload.far_data_point
        # The ray passes through the marker in DATA units (unshifted, about 1e6 and 5e7).
        assert near[0] > 1.0e5 and near[2] > 1.0e7
        t = np.asarray(far) - np.asarray(near)
        p = np.asarray(positions[0]) - np.asarray(near)
        cross = np.cross(t / np.linalg.norm(t), p)
        assert np.linalg.norm(cross / np.array([6.0, 4.0, 2.5])) < 0.02
        pick = renderer.query_view3d_mesh_triangle_pick(
            View3DMeshTrianglePickRequest(view_id=view.id, panel_xy=(x, y)),
            layout_snapshot_id="layout:datoviz",
        )
        assert pick.status.value == "unsupported"
        assert "view3d_data_box_query_unsupported" in (
            pick.extension_payload.diagnostics[0].message or ""
        )
    finally:
        session.close()


def _native_frame_rects(renderer):
    """Native (panel, plot) rects: figure logical px, top-left origin (dvz_panel_frame_info)."""
    dvz = renderer.dvz
    snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
    try:
        info = dvz.DvzPanelFrameInfo()
        assert dvz.dvz_panel_frame_info(snapshot, ctypes.byref(info))
    finally:
        dvz.dvz_panel_frame_unref(snapshot)
    rect = lambda r: (float(r.x), float(r.y), float(r.width), float(r.height))  # noqa: E731
    return rect(info.panel_rect_px), rect(info.plot_rect_px)


@native
@pytest.mark.parametrize(
    "perspective,device_scale", [(True, 1.0), (False, 2.0)], ids=["persp-dpr1", "ortho-dpr2"]
)
def test_native_titled_view3d_rays_hit_the_drawn_data_points(
    perspective, device_scale, axes3d_shots
):
    """GSP-VIEW-010: without a consumed layout, rays use the native plot rect below a title."""
    from gsp.protocol import (
        VIEW3D_QUERY_PAYLOAD_KIND,
        ExplicitPanelLayoutV1,
        NormalizedRenderTargetRect,
        PanelPlacement,
        PanelTextGuide,
        PanelTextGuideStyle,
        PanelTextRole,
        QueryCoordinateSpace,
        QueryRequest,
        QueryStatus,
        unproject_view3d_plot_ndc_point,
    )

    size = (640, 480)
    view = orbit_fixture(
        azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4, perspective=perspective
    )
    span = np.array([hi - lo for lo, hi in LIMITS])
    low = np.array([lo for lo, _ in LIMITS])
    fractions = np.array(
        [[x, y, z] for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)]
    )
    positions = low + fractions * span
    title = PanelTextGuide(
        id="guide:title",
        panel_id=view.panel_id,
        role=PanelTextRole.TITLE,
        text="View3D title\nsecond line",
        style=PanelTextGuideStyle(title_font_size_px=18.0, guide_margin_px=6.0),
    )
    layout = ExplicitPanelLayoutV1(
        placements=(
            PanelPlacement(
                panel_id=view.panel_id,
                allocation_rect=NormalizedRenderTargetRect(0.1, 0.08, 0.7, 0.86),
            ),
        )
    )
    canvas = CanvasSize.host_logical_px(*size).with_requested_device_scale(device_scale)
    scene = axes3d_scene(
        view,
        positions=positions,
        canvas_size=canvas,
        panel_text_guides=(title,),
        panel_layout=layout,
    )
    session, renderer, png, *_ = _render(scene, keep_open=True)
    try:
        axes3d_shots(f"titled_rays_{'persp' if perspective else 'ortho'}_dpr{device_scale:g}", png)
        panel, plot = _native_frame_rects(renderer)
        band = plot[1] - panel[1]
        assert band > 40.0  # two 18 px lines plus margins: the title reserve is real
        left, top = plot[0] - panel[0], band

        def ray(coordinate):
            return session.query(
                QueryRequest(
                    id="query:titled-ray",
                    panel_id=view.panel_id,
                    coordinate=coordinate,
                    coordinate_space=QueryCoordinateSpace.PANEL,
                    requested_extension_payload_kinds=(VIEW3D_QUERY_PAYLOAD_KIND,),
                )
            )

        def distance(near, far, point):
            # Normalized DATA units: each axis divided by its limit span.
            a, b, p = (np.asarray(v, dtype=np.float64) / span for v in (near, far, point))
            d = b - a
            return float(np.linalg.norm(np.cross(d, p - a)) / np.linalg.norm(d))

        drawn, old = [], []
        for point in positions:
            ndc = project_view3d_data_point(view, tuple(point), aspect_ratio=plot[2] / plot[3])
            coordinate = (
                left + (ndc[0] + 1.0) * 0.5 * plot[2],
                top + (1.0 - ndc[1]) * 0.5 * plot[3],
            )
            drawn.append((panel[0] + coordinate[0], panel[1] + coordinate[1]))
            result = ray(coordinate)
            assert result.status is QueryStatus.HIT, result.diagnostic
            payload = result.extension_payload
            assert distance(payload.near_data_point, payload.far_data_point, point) < 1e-5
            # Negative control: the whole outer panel and its aspect (the old readback).
            whole = (-1.0 + 2.0 * coordinate[0] / panel[2], 1.0 - 2.0 * coordinate[1] / panel[3])
            aspect = panel[2] / panel[3]
            near, far = (
                unproject_view3d_plot_ndc_point(view, (*whole, z), aspect_ratio=aspect)
                for z in (-1.0, 1.0)
            )
            old.append(distance(near, far, point))
        assert max(old) > 1e-2, old
        # The title band and the outside of the panel are not plot coordinates.
        for coordinate in ((left + 0.5 * plot[2], 0.5 * band), (-2.0, top + 10.0)):
            refused = ray(coordinate)
            assert refused.status is QueryStatus.MISS and not refused.hit
            assert refused.diagnostic == "query coordinate is outside the renderer plot viewport"
        # The rays were read at the drawn marker positions. Runtimes before Datoviz 53b5c11
        # size the perspective camera from the whole panel, so their markers are drawn off
        # the GSP projection under a title: a native defect the query cannot correct.
        if perspective:
            state = renderer.dvz.DvzPanelView3DState()
            state.struct_size = ctypes.sizeof(state)
            assert renderer.dvz.dvz_panel_view3d_state(renderer.panel, ctypes.byref(state))
            m = state.projection_matrix
            if abs(abs(m[1][1] / m[0][0]) - plot[2] / plot[3]) > 1e-4:
                pytest.skip("native perspective camera ignores the plot rect (pre-53b5c11)")
        expected = [(x * device_scale, y * device_scale) for x, y in drawn]
        side = round(9 * device_scale)
        found = _red_centroids(_image(png), expected, radius=side, full_pixels=side * side)
        pairs = [(f, e) for f, e in zip(found, expected) if f]
        assert len(pairs) >= 4, len(pairs)
        # Half a pixel of marker snapping, plus the fractional title band (55.2 px) the
        # native viewport rounds to the device grid: within one device pixel.
        errors = [max(abs(f[0] - e[0]), abs(f[1] - e[1])) for f, e in pairs]
        assert max(errors) <= 1.0, errors
    finally:
        session.close()


@native
def test_native_style_parts_and_translucent_pane_report(axes3d_shots):
    size = (640, 480)
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4)
    guide = Axes3DGuide(
        id="guide:styled",
        view_id=view.id,
        limits=LIMITS,
        axes=(
            Axis3DSpec(label_text="x", pane_color=(0.2, 0.4, 0.9, 0.5)),
            Axis3DSpec(label_text="y", grid_visible=False),
            Axis3DSpec(label_text=None, pane_visible=False, axis_visible=False),
        ),
    )
    png, selection, _, diagnostics = _render(
        axes3d_scene(view, guide=guide, canvas_size=CanvasSize.pixel_exact(*size))
    )
    axes3d_shots("styled_parts", png)
    assert _axes3d.AXES3D_PANE_PREBLEND_ADAPTATION in diagnostics
    assert selection["x"]["flags"] & 0x01


@native
def test_native_point_discs_project_with_antialiased_edges(axes3d_shots):
    size = (640, 480)
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4)
    positions = np.array([[0, 0, -0.5], [0, 0, 1.0]], dtype=np.float64)
    scene = axes3d_scene(
        view, positions=positions, with_guide=False, canvas_size=CanvasSize.pixel_exact(*size)
    )
    points = PointVisual(
        id=scene.visuals[0].id,
        positions=positions,
        colors=np.array([[255, 0, 0, 255]] * 2, dtype=np.uint8),
        sizes=np.array([24, 40], dtype=np.float32),
        coordinate_space=CoordinateSpace.DATA,
    )
    png, *_ = _render(replace(scene, visuals=(points,)))
    axes3d_shots("point_discs", png)
    image = _image(png)
    y, x = np.indices(image.shape[:2]) + 0.5
    for (cx, cy), diameter in zip(_expected_px(view, positions, size), points.sizes):
        distance = np.hypot(x - cx, y - cy)
        radius = diameter / 2
        green = image[..., 1]
        assert np.all(green[distance < radius - 2] < 5)
        assert np.all(green[(distance > radius + 2) & (distance < radius + 6)] > 250)
        assert np.any((np.abs(distance - radius) < 2) & (green > 10) & (green < 245))
