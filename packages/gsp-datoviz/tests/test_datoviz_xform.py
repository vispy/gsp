"""ARCH-XFORM-1 X4: Datoviz lowering and negotiation of projected (polar) View2Ds.

The audited native pin (``d0d136fdc``, native polar audit PA1/PA2/PA3 open) is probed but not
advertised: its CPU-only PA2 gate fails, so projected scenes are refused by name.

GPU-free tests cover the probe, the qualification gate, named refusals, the coordinate
transform descriptor, attachment interpolation and the per-attachment state diagnostics. Native
tests (``GSP_NATIVE_XFORM_QUALIFICATION=1``, one shared GPU lock) render offscreen through the
session's own capability snapshot, with no grant: in that lane a runtime that does not itself
advertise ``transform.polar.v1`` fails every native test.
"""

from __future__ import annotations

import ctypes
import io
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    TRANSFORM_POLAR_CAPABILITY,
    AxisScale,
    CanvasSize,
    CoordinateSpace,
    CoordinateTransform,
    CoordTransformDiagnosticCode,
    ExplicitPanelLayoutV1,
    ImageOrigin,
    ImageVisual,
    Interpolation,
    LogicalPixelRect,
    MeshVisual,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    PointVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryStatus,
    SegmentVisual,
    View2D,
    VisualAttachment,
    pan_view2d,
    plane_to_plot_px,
    view_project,
)
from gsp_datoviz import _xform
from gsp_datoviz._state import DatovizV04Unavailable, DatovizV04Unsupported

from conformance.axes2_support import axes2_scene
from conformance.p038_support import single_panel_scene
from conformance.xform_support import (
    BLUE,
    MARKERS,
    RING_R,
    markers,
    polar_scene,
    polar_view,
    sector_view,
)

NATIVE = os.environ.get("GSP_NATIVE_XFORM_QUALIFICATION") == "1"
native = pytest.mark.skipif(
    not NATIVE, reason="native Datoviz capture runs in the GPU qualification lane"
)
CANVAS = CanvasSize.pixel_exact(480, 480)


def _datoviz_with_polar():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_panel_set_coord_transform"):
        pytest.skip("installed Datoviz predates ARCH-XFORM-1 X1-X3")
    return datoviz


# ---------------------------------------------------------------------------------------------
# GPU-free: probe, qualification gate and advertisement
# ---------------------------------------------------------------------------------------------


def test_polar_pin_is_probed_but_not_advertised_until_the_audit_fixes_land():
    datoviz = _datoviz_with_polar()
    diagnostics = _xform.datoviz_xform_diagnostics(datoviz)
    if not diagnostics:
        assert _xform.datoviz_xform_capabilities(datoviz) == (TRANSFORM_POLAR_CAPABILITY,)
        return
    # Symbols, record sizes and the float64 entry check pass; only the PA2 gate fails.
    assert diagnostics == (
        "datoviz_xform_unqualified:PA2 refused dvz_panel_set_view2d changes a POLAR panel "
        "(native polar audit PA1/PA2/PA3 open at d0d136fdc)",
    )
    assert _xform.datoviz_xform_capabilities(datoviz) == ()


def test_standalone_native_polar_entry_matches_the_gsp_float64_math():
    datoviz = _datoviz_with_polar()
    assert _xform._polar_entry_matches(datoviz)


def test_qualification_gate_is_cpu_only_and_silences_the_refusal_log(capfd):
    datoviz = _datoviz_with_polar()
    gaps = _xform._qualification_gaps(datoviz)
    captured = capfd.readouterr()
    assert "r_origin" not in captured.err
    assert all(item.startswith("datoviz_xform_unqualified:") for item in gaps)


def test_capability_snapshot_advertises_view2d_transforms_only_when_qualified():
    from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

    bare = gsp_capability_snapshot_from_datoviz(None, dvz=None)
    assert bare.layout_capability.view2d_transforms == ()
    assert bare.metadata["datoviz_xform_diagnostics"][0].startswith("datoviz_xform_api_missing")
    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    expected = _xform.datoviz_xform_capabilities(datoviz)
    assert caps.layout_capability.view2d_transforms == expected
    if not expected:
        assert caps.metadata["datoviz_xform_diagnostics"]


def _record(size: int, names: tuple[str, ...] = ()) -> type:
    fields = [(name, ctypes.c_uint32) for name in names]
    fields.append(("_pad", ctypes.c_ubyte * (size - 4 * len(names))))
    return type("R", (ctypes.Structure,), {"_fields_": fields})


def _fake_dvz(
    *, drop: str | None = None, sizes: dict[str, int] | None = None, fields: bool = True
) -> SimpleNamespace:
    names: dict[str, object] = {name: (lambda *a: 0) for name in _xform.NATIVE_XFORM_SYMBOLS}
    names.update({name: i for i, name in enumerate(_xform.NATIVE_XFORM_CONSTANTS)})
    record_fields = dict(_xform.NATIVE_XFORM_RECORD_FIELDS) if fields else {}
    for record, size in _xform.NATIVE_XFORM_RECORD_SIZES:
        names[record] = _record((sizes or {}).get(record, size), record_fields.get(record, ()))
    if drop:
        names.pop(drop)
    return SimpleNamespace(**names)


def test_probe_refuses_old_runtimes_record_sizes_fields_and_entry_failures():
    old = _xform.datoviz_xform_diagnostics(_fake_dvz(drop="dvz_panel_set_coord_transform"))
    assert old and old[0].startswith("datoviz_xform_api_missing:dvz_panel_set_coord_transform")
    size = _xform.datoviz_xform_diagnostics(_fake_dvz(sizes={"DvzVisualAttachDesc": 36}))
    assert "DvzVisualAttachDesc=36!=40" in size[0]
    absent = _xform.datoviz_xform_diagnostics(_fake_dvz(fields=False))
    assert any("DvzVisualAttachDesc:interpolation" in item for item in absent)
    # Symbols and sizes match, but the fake entry cannot run: nothing is advertised.
    broken = _xform.datoviz_xform_diagnostics(_fake_dvz())
    assert broken[0].startswith("datoviz_xform_polar_probe_failed")
    assert _xform.datoviz_xform_capabilities(_fake_dvz()) == ()


# ---------------------------------------------------------------------------------------------
# GPU-free: preflight refusals
# ---------------------------------------------------------------------------------------------


def test_old_runtime_refuses_projected_scenes_by_name_and_reason():
    old = _fake_dvz(drop="dvz_coord_transform_forward")
    with pytest.raises(DatovizV04Unsupported) as error:
        _xform.refuse_unrealized_xform(polar_scene(), (), old, consumed_layout=False)
    message = str(error.value)
    assert message.startswith("GSP_VIEW2D_TRANSFORM_UNSUPPORTED: backend lacks transform.polar.v1")
    assert "datoviz_xform_api_missing" in message


def test_polar_pin_refuses_projected_scenes_naming_the_audit_gate():
    datoviz = _datoviz_with_polar()
    advertised = _xform.datoviz_xform_capabilities(datoviz)
    if advertised:
        pytest.skip("installed Datoviz is qualified")
    with pytest.raises(DatovizV04Unsupported, match="transform.polar.v1.*PA2"):
        _xform.refuse_unrealized_xform(polar_scene(), advertised, datoviz, consumed_layout=False)


def test_session_refuses_a_projected_scene_before_creating_resources():
    datoviz = _datoviz_with_polar()
    if _xform.datoviz_xform_capabilities(datoviz):
        pytest.skip("installed Datoviz is qualified")
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_TRANSFORM_UNSUPPORTED"):
            session.render(polar_scene())
        assert session._renderers == []


def test_cartesian_scenes_need_no_transform_capability():
    _xform.refuse_unrealized_xform(axes2_scene(), (), None, consumed_layout=True)
    scene = axes2_scene(domain=False, secondary=False)
    assert isinstance(
        _xform.attach_interpolation_for(scene, "panel:main", "visual:primary"),
        type(_xform.nullcontext()),
    )


def _data_scene(visual, interpolation=Interpolation.DATA, view=None):
    view = view or polar_view()
    attach = VisualAttachment(visual.id, view.panel_id, view.id, interpolation=interpolation)
    return single_panel_scene(
        id="scene:x", view2d=view, visuals=(visual,), attachments=(attach,), canvas_size=CANVAS
    )


def _segment():
    return SegmentVisual(
        id="visual:seg",
        start_positions=np.array([[0.0, 2.0]]),
        end_positions=np.array([[2.0, 8.0]]),
        colors=np.array([BLUE], dtype=np.uint8),
        widths=2.0,
        coordinate_space=CoordinateSpace.DATA,
    )


def _primitive(topology):
    count = {PrimitiveTopology.LINE_LIST: 4, PrimitiveTopology.TRIANGLE_LIST: 3}.get(topology, 3)
    positions = np.array([[0.0, 2.0], [1.0, 2.0], [0.5, 8.0], [1.5, 6.0]])[:count]
    return PrimitiveVisual(
        id="visual:prim",
        topology=topology,
        positions=positions,
        colors=np.full((count, 4), 200, dtype=np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )


def _mesh():
    return MeshVisual(
        id="visual:mesh",
        positions=np.array([[0.0, 2.0], [1.0, 2.0], [0.5, 8.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
        color=np.array([200, 200, 200, 255], dtype=np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )


@pytest.mark.parametrize(
    "visual",
    [_segment(), _primitive(PrimitiveTopology.LINE_LIST), _primitive(PrimitiveTopology.POINT_LIST)],
)
def test_data_interpolation_of_chord_only_families_is_refused_by_name(visual):
    caps = (TRANSFORM_POLAR_CAPABILITY,)
    with pytest.raises(DatovizV04Unsupported, match="GSP_ATTACH_INTERPOLATION_UNSUPPORTED"):
        _xform.refuse_unrealized_xform(_data_scene(visual), caps, None, consumed_layout=False)
    chord = _data_scene(visual, Interpolation.CHORD)
    _xform.refuse_unrealized_xform(chord, caps, None, consumed_layout=False)


def test_triangle_primitives_and_paths_accept_data_interpolation():
    caps = (TRANSFORM_POLAR_CAPABILITY,)
    for topology in (PrimitiveTopology.TRIANGLE_LIST, PrimitiveTopology.TRIANGLE_STRIP):
        scene = _data_scene(_primitive(topology))
        _xform.refuse_unrealized_xform(scene, caps, None, consumed_layout=False)
    _xform.refuse_unrealized_xform(polar_scene(), caps, None, consumed_layout=False)


def test_consumed_layout_is_refused_and_unlit_chord_meshes_are_accepted():
    caps = (TRANSFORM_POLAR_CAPABILITY,)
    with pytest.raises(
        DatovizV04Unsupported, match="GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED.*consumed"
    ):
        _xform.refuse_unrealized_xform(polar_scene(), caps, None, consumed_layout=True)
    unlit = _data_scene(_mesh(), Interpolation.CHORD)
    _xform.refuse_unrealized_xform(unlit, caps, None, consumed_layout=False)


# ---------------------------------------------------------------------------------------------
# GPU-free: native descriptors on a CPU-only panel
# ---------------------------------------------------------------------------------------------


def test_attach_interpolation_sets_data_on_data_attachments_only():
    datoviz = _datoviz_with_polar()
    from gsp_datoviz.native_api import _visual_attach_desc, attach_interpolation

    plain = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
    assert plain.interpolation == datoviz.DVZ_COORD_INTERPOLATION_CHORD
    with attach_interpolation(Interpolation.DATA):
        desc = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
        assert desc.interpolation == datoviz.DVZ_COORD_INTERPOLATION_DATA
        with pytest.raises(DatovizV04Unsupported, match="GSP_ATTACH_INTERPOLATION_INVALID"):
            _visual_attach_desc(datoviz, coord_space="view", z_layer=0)
    with attach_interpolation(Interpolation.CHORD):
        desc = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
        assert desc.interpolation == datoviz.DVZ_COORD_INTERPOLATION_CHORD
    scene = polar_scene()
    with _xform.attach_interpolation_for(scene, "panel:main", "visual:ring"):
        desc = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
        assert desc.interpolation == datoviz.DVZ_COORD_INTERPOLATION_DATA
    with _xform.attach_interpolation_for(scene, "panel:main", "visual:markers"):
        desc = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
        assert desc.interpolation == datoviz.DVZ_COORD_INTERPOLATION_CHORD


def test_old_attach_desc_without_interpolation_is_refused_for_data():
    from gsp_datoviz.native_api import _apply_attach_interpolation, attach_interpolation

    with attach_interpolation(Interpolation.DATA):
        with pytest.raises(DatovizV04Unavailable, match="GSP_ATTACH_INTERPOLATION_UNSUPPORTED"):
            _apply_attach_interpolation(SimpleNamespace(), SimpleNamespace(), "data")


def _cpu_panel(datoviz, view):
    scene = datoviz.dvz_scene()
    figure = datoviz.dvz_figure(scene, 400, 400, 0)
    panel = datoviz.dvz_panel_full(figure)
    from gsp_datoviz._axis_scales import set_panel_scales

    set_panel_scales(datoviz, panel, view)
    for dim, limits in ((datoviz.DVZ_DIM_X, view.x_range), (datoviz.DVZ_DIM_Y, view.y_range)):
        datoviz.dvz_panel_set_domain(panel, dim, *limits)
    desc = datoviz.dvz_panel_view2d_desc()
    desc.has_domain_x, desc.domain_x[0], desc.domain_x[1] = True, *view.x_range
    desc.has_domain_y, desc.domain_y[0], desc.domain_y[1] = True, *view.y_range
    desc.padding = 0.0
    assert datoviz.dvz_panel_set_view2d(panel, ctypes.byref(desc)) == 0
    return scene, panel


@pytest.mark.parametrize(
    "view",
    [
        polar_view(),
        sector_view(),
        polar_view(
            projection=CoordinateTransform.polar(theta_offset=0.3, theta_direction=-1.0),
            y_range=(1.0, 1.0e3),
            y_scale=AxisScale.log(),
        ),
    ],
)
def test_apply_projection_lowers_the_record_and_native_points_match_the_core(view):
    datoviz = _datoviz_with_polar()
    scene, panel = _cpu_panel(datoviz, view)
    try:
        _xform.apply_projection(datoviz, panel, view)
        desc = datoviz.dvz_coord_transform_desc()
        assert datoviz.dvz_panel_coord_transform(panel, ctypes.byref(desc))
        assert desc.kind == datoviz.DVZ_COORD_TRANSFORM_POLAR
        expected = view.projection.native_params()
        got = tuple(desc.params[i] for i in range(8))
        assert got[:2] == expected[:2] and got[3:] == expected[3:]
        assert (math.isnan(got[2]) and math.isnan(expected[2])) or got[2] == expected[2]
        # Native DATA -> figure pixels against the core plane fit inside the native plot box.
        data = np.array(
            [[0.7, view.y_range[0] * 0.3 + view.y_range[1] * 0.7], [1.1, view.y_range[1]]]
        )
        pixels = []
        for point in data:
            out = (ctypes.c_double * 2)()
            ok = datoviz.dvz_panel_transform_point(
                panel,
                datoviz.DVZ_PANEL_COORD_DATA,
                datoviz.DVZ_PANEL_COORD_FIGURE_PX,
                (ctypes.c_double * 2)(*point),
                out,
            )
            assert ok
            pixels.append((out[0], out[1]))
        plane = view_project(view, data)
        # The two native points fix the affine fit; distances must agree up to its scale.
        native_d = math.dist(*pixels)
        plane_d = math.dist(*plane)
        origin = (ctypes.c_double * 2)()
        assert datoviz.dvz_panel_transform_point(
            panel,
            datoviz.DVZ_PANEL_COORD_DATA,
            datoviz.DVZ_PANEL_COORD_FIGURE_PX,
            (ctypes.c_double * 2)(view.x_range[0], view.y_range[1]),
            origin,
        )
        ref = view_project(view, np.array([[view.x_range[0], view.y_range[1]]]))[0]
        scale = native_d / plane_d
        for (px, py), (u, v) in zip(pixels, plane):
            # Measured agreement is about 2e-6 px (native plot-box fit rounding).
            assert px - origin[0] == pytest.approx((u - ref[0]) * scale, abs=1e-4)
            assert py - origin[1] == pytest.approx(-(v - ref[1]) * scale, abs=1e-4)
    finally:
        datoviz.dvz_scene_destroy(scene)


def test_coord_state_diagnostics_are_named_and_never_frame_failures():
    dvz = SimpleNamespace(
        DVZ_COORD_ATTACH_DRAWN=0,
        DVZ_COORD_ATTACH_UNSUPPORTED=1,
        DVZ_COORD_ATTACH_BUDGET_EXCEEDED=2,
        DVZ_COORD_ATTACH_PENDING=3,
    )

    def state(status, flags=0):
        return SimpleNamespace(
            status=status,
            flags=flags,
            derived_vertices=5_000_000,
            worst_error_px=0.7,
            hidden_items=3,
        )

    assert _xform.coord_state_diagnostic("v", state(0, _xform.COORD_ATTACH_TESSELLATED), dvz) == ()
    assert _xform.coord_state_diagnostic("v", state(3), dvz) == ()
    (unsupported,) = _xform.coord_state_diagnostic("v", state(1), dvz)
    assert unsupported.startswith(CoordTransformDiagnosticCode.ATTACH_UNSUPPORTED.value)
    (budget,) = _xform.coord_state_diagnostic("v", state(2), dvz)
    assert budget.startswith("GSP_ATTACH_TESSELLATION_BUDGET_EXCEEDED") and "5000000" in budget
    flags = _xform.COORD_ATTACH_DEPTH_LIMITED | _xform.COORD_ATTACH_ITEMS_HIDDEN
    depth, hidden = _xform.coord_state_diagnostic("v", state(0, flags), dvz)
    assert depth.startswith("GSP_ATTACH_TESSELLATION_DEPTH_LIMITED")
    assert hidden.startswith("GSP_ATTACH_PROJECTED_ITEMS_HIDDEN") and "3 items" in hidden


def test_coord_state_readback_is_a_no_op_without_projection():
    # No-projection identity: the post-frame read-back never touches the renderer or runtime.
    renderer = SimpleNamespace()
    assert _xform.projected_attachment_diagnostics(renderer, axes2_scene()) == ()


# ---------------------------------------------------------------------------------------------
# Native (GPU lane): lowering evidence with an explicit grant
# ---------------------------------------------------------------------------------------------


def _lowering_session():
    """A session on a runtime that itself advertises ``transform.polar.v1`` (no grant).

    In the native qualification lane an unqualified runtime is a failure, not a skip.
    """
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    advertised = session.capabilities.layout_capability.view2d_transforms
    if TRANSFORM_POLAR_CAPABILITY not in advertised:
        reasons = _xform.datoviz_xform_diagnostics(session._dvz)
        session.close()
        pytest.fail(f"runtime does not advertise transform.polar.v1: {'; '.join(reasons)}")
    return session


@pytest.fixture
def xform_shots():
    root = os.environ.get("GSP_XFORM_SHOTS_DIR")

    def save(name: str, png: bytes) -> None:
        if root:
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, f"{name}.png"), "wb") as handle:
                handle.write(png)

    return save


def _render(scene):
    from gsp_datoviz._fixed_aspect import native_plot_rect

    session = _lowering_session()
    try:
        renderer = session.render(scene)
        png = bytes(session.capture())
        plot = native_plot_rect(renderer.dvz, renderer.panel)
        diagnostics = session.diagnostics
    finally:
        session.close()
    return png, plot, diagnostics


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _centroid(image, centre, channel, radius=12):
    x0, y0 = int(centre[0]) - radius, int(centre[1]) - radius
    win = image[y0 : y0 + 2 * radius + 1, x0 : x0 + 2 * radius + 1, :3].astype(float)
    other = np.max(np.delete(win, channel, axis=2), axis=2)
    mask = (win[:, :, channel] - other) > 100
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (x0 + float(xs.mean()) + 0.5, y0 + float(ys.mean()) + 0.5)


def _pixels(view, plot, data, scale=1.0):
    return plane_to_plot_px(view, plot, view_project(view, np.asarray(data, float))) * scale


@native
@pytest.mark.parametrize("device_scale", [1.0, 2.0])
def test_native_markers_land_on_the_core_oracle(device_scale, xform_shots):
    canvas = CanvasSize.host_logical_px(480, 480).with_requested_device_scale(device_scale)
    scene = polar_scene(canvas_size=canvas)
    png, plot, diagnostics = _render(scene)
    xform_shots(f"polar_dpr{device_scale:g}", png)
    image = _image(png)
    assert image.shape[:2] == (round(480 * device_scale), round(480 * device_scale))
    assert plot.height == pytest.approx(plot.width, abs=1.0)
    for centre in _pixels(scene.views2d[0], plot, MARKERS, device_scale):
        found = _centroid(image, centre, 0, radius=round(12 * device_scale))
        assert found is not None, centre
        assert math.hypot(found[0] - centre[0], found[1] - centre[1]) < 0.75 * device_scale
    assert not any(item.startswith("GSP_ATTACH_") for item in diagnostics), diagnostics


@native
@pytest.mark.parametrize("interpolation", [Interpolation.DATA, Interpolation.CHORD])
def test_native_data_edges_follow_the_projection(interpolation, xform_shots):
    scene = polar_scene(interpolation=interpolation)
    png, plot, _ = _render(scene)
    xform_shots(f"ring_{interpolation.value}", png)
    image = _image(png)
    view = scene.views2d[0]
    arc = _pixels(view, plot, [[math.pi / 4, RING_R]])[0]
    chord = _pixels(view, plot, [[math.pi / 4, RING_R * math.cos(math.pi / 4)]])[0]
    on, off = (arc, chord) if interpolation is Interpolation.DATA else (chord, arc)
    assert _centroid(image, on, 2, radius=3) is not None
    assert _centroid(image, off, 2, radius=3) is None


@native
def test_native_sector_uses_the_tight_box_and_clips_to_the_region(xform_shots):
    view = sector_view()
    scene = polar_scene(view=view)
    png, plot, _ = _render(scene)
    xform_shots("sector", png)
    from gsp.protocol import projected_box_ratio

    assert plot.height / plot.width == pytest.approx(projected_box_ratio(view), abs=0.01)
    image = _image(png)
    (inside,) = _pixels(view, plot, [[math.pi / 2, 6.0]])
    assert _centroid(image, inside, 0) is not None


@native
def test_native_image_is_sampled_through_the_inverse(xform_shots):
    colors = np.array(
        [[[255, 0, 0, 255], [0, 255, 0, 255]], [[0, 0, 255, 255], [255, 255, 0, 255]]],
        dtype=np.uint8,
    )
    visual = ImageVisual(
        id="visual:image",
        image=colors,
        extent=(0.0, 2 * math.pi, 1.0, 10.0),
        coordinate_space=CoordinateSpace.DATA,
        origin=ImageOrigin.UPPER,
    )
    view = polar_view()
    scene = single_panel_scene(id="scene:img", view2d=view, visuals=(visual,), canvas_size=CANVAS)
    png, plot, _ = _render(scene)
    xform_shots("image", png)
    image = _image(png)
    for column in range(2):
        for row in range(2):
            theta = (column + 0.5) * math.pi
            r = 10.0 - (row + 0.5) * 4.5
            x, y = _pixels(view, plot, [[theta, r]])[0]
            assert tuple(image[int(y), int(x)]) == tuple(colors[row, column]), (row, column)


@native
def test_native_budget_overflow_is_an_attachment_diagnostic_not_a_frame_failure(xform_shots):
    # XF1 (found at d0d136fdc, where it failed the whole frame): a BUDGET_EXCEEDED DATA
    # attachment next to a drawn visual is skipped alone and reported; the frame continues.
    view = polar_view(x_range=(0.0, 2.0e5))
    spiral = PathVisual(
        id="visual:huge",
        positions=np.array([[0.0, 3.0], [2.0e5, 3.0]]),
        path_lengths=(2,),
        colors=np.array([BLUE], dtype=np.uint8),
        widths=1.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    control = markers(np.array([[0.0, 8.0]]))
    scene = single_panel_scene(
        id="scene:budget",
        view2d=view,
        visuals=(spiral, control),
        attachments=(
            VisualAttachment(spiral.id, view.panel_id, view.id, interpolation=Interpolation.DATA),
            VisualAttachment(control.id, view.panel_id, view.id),
        ),
        canvas_size=CANVAS,
    )
    png, plot, diagnostics = _render(scene)
    xform_shots("budget", png)
    assert any(
        item.startswith("GSP_ATTACH_TESSELLATION_BUDGET_EXCEEDED: 'visual:huge'")
        for item in diagnostics
    ), diagnostics
    found = _centroid(_image(png), _pixels(view, plot, [[0.0, 8.0]])[0], 0)
    assert found is not None


def _families():
    import numpy as _np
    from gsp.protocol import MarkerShape, MarkerVisual, PixelVisual, TextVisual, VectorVisual

    black = _np.array([[0, 0, 0, 255]], dtype=_np.uint8)
    return {
        "points": (markers(_np.array([[0.5, 5.0]])), Interpolation.CHORD),
        "path_data": (polar_scene().visuals[0], Interpolation.DATA),
        "segment": (_segment(), Interpolation.CHORD),
        "triangles_data": (_primitive(PrimitiveTopology.TRIANGLE_LIST), Interpolation.DATA),
        "lines_chord": (_primitive(PrimitiveTopology.LINE_LIST), Interpolation.CHORD),
        "mesh": (_mesh(), Interpolation.CHORD),
        "pixel": (
            PixelVisual(
                id="visual:pix", positions=_np.array([[1.0, 4.0]]), colors=black, pixel_size_px=4.0
            ),
            Interpolation.CHORD,
        ),
        "marker": (
            MarkerVisual(
                id="visual:mk",
                positions=_np.array([[1.0, 6.0]]),
                shape=list(MarkerShape)[0],
                fill_colors=black,
                sizes=10.0,
                coordinate_space=CoordinateSpace.DATA,
            ),
            Interpolation.CHORD,
        ),
        "vector": (
            VectorVisual(
                id="visual:vec",
                positions=_np.array([[1.0, 3.0]]),
                vectors=_np.array([[0.5, 2.0]]),
                colors=black,
                coordinate_space=CoordinateSpace.DATA,
            ),
            Interpolation.CHORD,
        ),
        "text": (
            TextVisual(
                id="visual:txt",
                positions=_np.array([[2.0, 5.0]]),
                texts=("hi",),
                coordinate_space=CoordinateSpace.DATA,
            ),
            Interpolation.CHORD,
        ),
    }


@native
@pytest.mark.parametrize("family", sorted(_families()))
def test_native_every_family_draws_on_a_polar_panel_without_frame_failure(family):
    visual, interpolation = _families()[family]
    scene = _data_scene(visual, interpolation)
    png, _, diagnostics = _render(scene)
    assert _image(png).shape[:2] == (480, 480)
    assert not any(item.startswith("GSP_ATTACH_") for item in diagnostics), diagnostics


# ---------------------------------------------------------------------------------------------
# Raw projected navigation: refused by name before any mutation (ARCH-XFORM-1 v1)
# ---------------------------------------------------------------------------------------------

_NAV_REFUSED = CoordTransformDiagnosticCode.PROJECTED_FIELD_UNSUPPORTED.value
_NAV_PLOT = LogicalPixelRect(0.0, 0.0, 400.0, 400.0)


class _RecordingDvz:
    """Records every native attribute access: a refused navigation reaches no Datoviz call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str):
        self.calls.append(name)
        return lambda *args, **kwargs: 0


def _cartesian_view(panel_id: str = "panel:cartesian") -> View2D:
    return View2D(id=f"view:{panel_id}", panel_id=panel_id, x_range=(0.0, 10.0), y_range=(0.0, 5.0))


def _raw_renderer(active: View2D, *others: View2D):
    """A raw renderer whose ``active`` panel is selected; panel states keep every view."""
    from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer

    renderer = object.__new__(DatovizV04ProtocolRenderer)
    renderer.dvz = _RecordingDvz()
    renderer.panel = "native-panel"
    renderer.panel_id = active.panel_id
    renderer.view = active
    renderer._panel_states = {
        view.panel_id: SimpleNamespace(view=view, panel=f"native-{view.panel_id}")
        for view in (active, *others)
    }
    return renderer


def _navigation_cases():
    polar = polar_view()
    panned = pan_view2d(polar, _NAV_PLOT, 30.0, 0.0)
    cartesian = _cartesian_view()
    onto_polar_panel = _cartesian_view(polar.panel_id)
    return {
        # The F1 reproducer: a GSP pan of the shown polar view.
        "pan-active-polar": ((polar,), panned, polar.id),
        # A Cartesian view sent to the active polar panel.
        "cartesian-onto-active-polar": ((polar,), onto_polar_panel, polar.id),
        # A polar pan while another (Cartesian) panel is active.
        "polar-while-cartesian-active": ((cartesian, polar), panned, polar.id),
        # A Cartesian view for the inactive polar panel: only its stored view says projected.
        "cartesian-onto-stored-polar": ((cartesian, polar), onto_polar_panel, polar.id),
    }


@pytest.mark.parametrize("case", sorted(_navigation_cases()))
def test_raw_projected_navigation_is_refused_before_any_mutation(case):
    views, incoming, named = _navigation_cases()[case]
    renderer = _raw_renderer(*views)
    before = dict(vars(renderer))
    stored = {pid: state.view for pid, state in renderer._panel_states.items()}
    assert incoming.x_range != views[-1].x_range or incoming.kind != views[-1].kind
    with pytest.raises(DatovizV04Unsupported, match=_NAV_REFUSED) as refused:
        renderer.apply_retained_view2d_navigation(incoming)
    assert repr(named) in str(refused.value)
    assert "refused in v1" in str(refused.value)
    # Atomic: no renderer attribute rebound or added, no panel view replaced, no native call.
    after = vars(renderer)
    assert after.keys() == before.keys()
    assert all(after[name] is value for name, value in before.items())
    assert {pid: state.view for pid, state in renderer._panel_states.items()} == stored
    assert all(renderer._panel_states[pid].view is view for pid, view in stored.items())
    assert renderer.dvz.calls == []


def test_cartesian_navigation_passes_the_projected_guard():
    cartesian = _cartesian_view()
    panned = pan_view2d(cartesian, _NAV_PLOT, 30.0, -12.0)
    assert panned.x_range != cartesian.x_range
    # Single Cartesian panel, and a Cartesian panel beside a projected one.
    for renderer in (_raw_renderer(cartesian), _raw_renderer(cartesian, polar_view())):
        assert _xform.refuse_projected_navigation(renderer, panned) is None
        assert renderer.dvz.calls == []
    twin = _cartesian_view("panel:twin")
    renderer = _raw_renderer(twin, cartesian, polar_view())
    assert _xform.refuse_projected_navigation(renderer, pan_view2d(twin, _NAV_PLOT, 5, 5)) is None


@native
def test_native_refused_projected_navigation_keeps_image_query_and_native_view(xform_shots):
    from gsp_datoviz._fixed_aspect import native_plot_rect

    from conformance import polar_support as ps

    scene = ps.query_scene(image=False)
    view = scene.views2d[0]
    request = QueryRequest(
        id="query:polar-navigation",
        panel_id=view.panel_id,
        coordinate=(float(MARKERS[1, 0]), float(MARKERS[1, 1])),
        coordinate_space=QueryCoordinateSpace.DATA,
        requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE),
    )
    session = _lowering_session()
    try:
        renderer = session.render(scene)
        dvz = renderer.dvz

        def native_state():
            desc = dvz.dvz_coord_transform_desc()
            assert dvz.dvz_panel_coord_transform(renderer.panel, ctypes.byref(desc))
            polar = dvz.DvzPolarAxesState()
            polar.struct_size = ctypes.sizeof(polar)
            axes = renderer._gsp_polar_axes[view.panel_id]
            assert dvz.dvz_polar_axes_state(axes, ctypes.byref(polar))
            view2d = dvz.DvzPanelView2DState()
            view2d.struct_size = ctypes.sizeof(view2d)
            assert dvz.dvz_panel_view2d_state(renderer.panel, ctypes.byref(view2d))
            return {
                "domains": (tuple(view2d.domain_x), tuple(view2d.domain_y)),
                "view2d": bytes(view2d),
                "transform": bytes(desc),
                "polar_axes": bytes(polar),
                "plot": native_plot_rect(dvz, renderer.panel),
            }

        before_png = bytes(session.capture())
        before_query = session.query(request)
        before_state = native_state()
        shown = renderer.view
        before_attrs = dict(vars(renderer))
        panned = pan_view2d(shown, before_state["plot"], 30.0, 0.0)
        assert panned.x_range != shown.x_range
        with pytest.raises(DatovizV04Unsupported, match=_NAV_REFUSED):
            renderer.apply_retained_view2d_navigation(panned)
        assert renderer.view is shown
        assert all(vars(renderer)[name] is value for name, value in before_attrs.items())
        after_state = native_state()
        after_png = bytes(session.capture())
        after_query = session.query(request)
    finally:
        session.close()
    xform_shots("polar_navigation_refused_before", before_png)
    xform_shots("polar_navigation_refused_after", after_png)
    # The native ranges are the authored (theta, r) ranges before and after the refusal.
    assert before_state["domains"] == (view.x_range, view.y_range)
    assert after_state == before_state
    assert after_png == before_png
    assert before_query.status is QueryStatus.HIT
    assert before_query.data_coordinate == pytest.approx(tuple(MARKERS[1]), rel=1e-9)
    assert repr(after_query) == repr(before_query)


# ---------------------------------------------------------------------------------------------
# Enabling live navigation on a projected panel: refused before any panel, router or subscription
# ---------------------------------------------------------------------------------------------

_POLAR_PANEL = "panel:main"


def _interactive_renderer(*, two_panels: bool):
    """The real renderer on the recording interactive fake, with a polar ``panel:main`` active.

    The fake cannot lower a projection, so the panels are created Cartesian and the polar view
    is then stored as ``panel:main``'s view: the guard only reads the stored and active views.
    """
    from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
    from test_datoviz_v04_protocol_renderer import FakeDatovizV04WithInteractive

    class MultiPanelInteractive(FakeDatovizV04WithInteractive):
        def __init__(self):
            super().__init__()
            self.panel_index = 0

        def dvz_panel(self, figure, desc):
            self.panel_index += 1
            panel = f"panel-{self.panel_index}"
            self.calls.append(("panel", figure, desc.x, desc.y, desc.width, desc.height, panel))
            return panel

    fake = MultiPanelInteractive()
    placeholder = View2D("view:placeholder", _POLAR_PANEL)
    if two_panels:
        layout = ExplicitPanelLayoutV1(
            (
                PanelPlacement(_POLAR_PANEL, NormalizedRenderTargetRect(0.0, 0.0, 0.5, 1.0)),
                PanelPlacement("panel:cartesian", NormalizedRenderTargetRect(0.5, 0.0, 0.5, 1.0)),
            )
        )
        renderer = DatovizV04ProtocolRenderer(
            dvz=fake, panel_id=_POLAR_PANEL, panel_layout=layout, view=placeholder
        )
        renderer.add_retained_panel(
            panel_id="panel:cartesian", panel_layout=layout, view=_cartesian_view(), view3d=None
        )
    else:
        renderer = DatovizV04ProtocolRenderer(dvz=fake, view=placeholder)
    renderer.activate_panel(_POLAR_PANEL)
    renderer.view = polar_view()
    renderer._store_active_panel_state()
    return renderer, fake


def _enable_refusal_cases():
    polar = polar_view()
    return {
        # The requested view is projected (explicit, or the active view by default).
        "requested-polar": (True, None, polar),
        "default-active-polar": (True, None, None),
        "requested-polar-while-cartesian-active": (True, "panel:cartesian", polar),
        # A Cartesian-looking replacement aimed at a projected panel (active, stored, sole).
        "cartesian-onto-active-polar": (True, None, _cartesian_view(_POLAR_PANEL)),
        "cartesian-onto-stored-polar": (True, "panel:cartesian", _cartesian_view(_POLAR_PANEL)),
        "cartesian-onto-sole-polar-panel": (False, None, _cartesian_view("panel:elsewhere")),
    }


@pytest.mark.parametrize("case", sorted(_enable_refusal_cases()))
def test_enabling_projected_navigation_is_refused_before_any_mutation(case):
    two_panels, active, requested = _enable_refusal_cases()[case]
    renderer, fake = _interactive_renderer(two_panels=two_panels)
    if active is not None:
        renderer.activate_panel(active)
    before = dict(vars(renderer))
    states = dict(renderer._panel_states)
    navigations = dict(renderer.live_navigations)
    calls = list(fake.calls)
    with pytest.raises(DatovizV04Unsupported, match=_NAV_REFUSED) as refused:
        renderer.enable_gsp_view2d_navigation(requested)
    assert repr(polar_view().id) in str(refused.value)
    # Atomic: no attribute rebound or added, no panel state replaced or switched, no live
    # view, router or subscription, no controller, no native call.
    after = vars(renderer)
    assert after.keys() == before.keys()
    assert all(after[name] is value for name, value in before.items())
    assert renderer._panel_states == states
    assert all(renderer._panel_states[pid] is state for pid, state in states.items())
    assert renderer.live_navigations == navigations == {}
    assert renderer.live_navigation is None and renderer.live_view is None
    assert fake.input_callback is None
    assert fake.calls == calls


def test_cartesian_navigation_is_enabled_while_a_polar_panel_is_active():
    renderer, fake = _interactive_renderer(two_panels=True)
    polar = renderer._panel_states[_POLAR_PANEL]
    assert renderer.panel_id == _POLAR_PANEL and renderer.view.projected
    cartesian = _cartesian_view()
    navigation = renderer.enable_gsp_view2d_navigation(cartesian, controller_id="nav:right")
    assert navigation.view == cartesian
    assert renderer.panel_id == "panel:cartesian" and renderer.view == cartesian
    assert set(renderer.live_navigations) == {"panel:cartesian"}
    assert [call[0] for call in fake.calls if call[0] == "subscribe_event"] == ["subscribe_event"]
    assert fake.input_callback == navigation.handle_input_event
    # The polar panel keeps its stored view and gets no controller.
    assert renderer._panel_states[_POLAR_PANEL].view is polar.view
    assert _xform.refuse_projected_navigation_target(renderer, cartesian) is None


def _mixed_polar_cartesian_scene():
    from gsp import Scene

    from conformance import polar_support as ps

    polar = ps.query_scene(image=False)
    cartesian = _cartesian_view()
    point = PointVisual(
        "visual:cartesian",
        np.asarray([[5.0, 2.5]], np.float32),
        colors=np.asarray([[40, 40, 230, 255]], np.uint8),
        sizes=20,
        coordinate_space=CoordinateSpace.DATA,
    )
    return Scene(
        "scene:polar-cartesian",
        (Panel(_POLAR_PANEL), Panel(cartesian.panel_id)),
        ExplicitPanelLayoutV1(
            (
                PanelPlacement(_POLAR_PANEL, NormalizedRenderTargetRect(0.0, 0.0, 0.5, 1.0)),
                PanelPlacement(cartesian.panel_id, NormalizedRenderTargetRect(0.5, 0.0, 0.5, 1.0)),
            )
        ),
        visuals=(*polar.visuals, point),
        views2d=(*polar.views2d, cartesian),
        attachments=(
            *polar.attachments,
            VisualAttachment(point.id, cartesian.panel_id, cartesian.id),
        ),
        polar_axis_guides=polar.polar_axis_guides,
        canvas_size=CanvasSize.pixel_exact(960, 480),
    )


@native
@pytest.mark.parametrize("kind", ["single", "mixed"])
def test_native_refused_navigation_enable_keeps_image_query_native_view_and_router(
    kind, xform_shots
):
    from conformance import polar_support as ps

    scene = ps.query_scene(image=False) if kind == "single" else _mixed_polar_cartesian_scene()
    view = scene.views2d[0]
    assert view.projected and view.panel_id == _POLAR_PANEL
    request = QueryRequest(
        id="query:polar-enable",
        panel_id=_POLAR_PANEL,
        coordinate=(float(MARKERS[1, 0]), float(MARKERS[1, 1])),
        coordinate_space=QueryCoordinateSpace.DATA,
        requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE),
    )
    session = _lowering_session()
    try:
        renderer = session.render(scene)
        dvz = renderer.dvz

        def native_state():
            renderer.activate_panel(_POLAR_PANEL)
            view2d = dvz.DvzPanelView2DState()
            view2d.struct_size = ctypes.sizeof(view2d)
            assert dvz.dvz_panel_view2d_state(renderer.panel, ctypes.byref(view2d))
            desc = dvz.dvz_coord_transform_desc()
            assert dvz.dvz_panel_coord_transform(renderer.panel, ctypes.byref(desc))
            polar = dvz.DvzPolarAxesState()
            polar.struct_size = ctypes.sizeof(polar)
            assert dvz.dvz_polar_axes_state(
                renderer._gsp_polar_axes[_POLAR_PANEL], ctypes.byref(polar)
            )
            return {
                "domains": (tuple(view2d.domain_x), tuple(view2d.domain_y)),
                "view2d": bytes(view2d),
                "transform": bytes(desc),
                "polar_axes": bytes(polar),
            }

        before_png = bytes(session.capture())
        before_query = session.query(request)
        before_state = native_state()
        attempts = [view, None, _cartesian_view(_POLAR_PANEL)]
        if kind == "mixed":
            # A Cartesian panel active: the polar request and a replacement for the stored
            # polar panel are still refused.
            attempts += ["panel:cartesian", view, _cartesian_view(_POLAR_PANEL)]
        for attempt in attempts:
            if isinstance(attempt, str):
                renderer.activate_panel(attempt)
                continue
            shown, active = renderer.view, renderer.panel_id
            before_attrs = dict(vars(renderer))
            states = dict(renderer._panel_states)
            with pytest.raises(DatovizV04Unsupported, match=_NAV_REFUSED):
                renderer.enable_gsp_view2d_navigation(attempt)
            assert renderer.view is shown and renderer.panel_id == active
            assert all(vars(renderer)[name] is value for name, value in before_attrs.items())
            assert all(renderer._panel_states[pid] is state for pid, state in states.items())
            # No live view (so no input router), no controller, no subscription.
            assert renderer.live_view is None and renderer.live_navigation is None
            assert renderer.live_navigations == {}
        after_state = native_state()
        after_png = bytes(session.capture())
        after_query = session.query(request)
    finally:
        session.close()
    xform_shots(f"polar_enable_refused_{kind}_before", before_png)
    xform_shots(f"polar_enable_refused_{kind}_after", after_png)
    assert before_state["domains"] == (view.x_range, view.y_range)
    assert after_state == before_state
    assert after_png == before_png
    assert before_query.status is QueryStatus.HIT
    assert before_query.data_coordinate == pytest.approx(tuple(MARKERS[1]), rel=1e-9)
    assert repr(after_query) == repr(before_query)
