"""ARCH-AXES-2 stage 5: Datoviz lowering of twin domains, axis sides and secondary axes.

The b103249f2 runtime is probed but not advertised (native AXES-2 audit AX2-01..09 open);
native checkpoint 2 (f2ecc3d7d) carries the fixes and passes the layout + behaviour gate.

GPU-free tests cover the capability probe, named refusals, converter descriptors and the
attachment domain binding. Native tests (``GSP_NATIVE_AXIS_QUALIFICATION=1``) render offscreen
on the matched runtime and compare marker pixels, picks, navigation, device scales and reserve
bands with the analytic oracle and with the Matplotlib reference.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
import io
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    AXES2_CAPABILITIES,
    Axes2DiagnosticCode,
    AxisConverter,
    AxisDimension,
    LINEAR_SCALE,
    AxisSide,
    CanvasSize,
    ConverterStep,
    CoordinateSpace,
    LogicalPixelRect,
    MinorTickSpec,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryScope,
    TextVisual,
    TickSpec,
    VisualAttachment,
    navigate_axis_domains,
    pan_view2d,
    zoom_view2d_about,
)
from gsp_datoviz import _axes2
from gsp_datoviz._state import DatovizV04Unavailable, DatovizV04Unsupported

from conformance.axes2_support import (
    PRIMARY_POINTS,
    TWIN_POINTS,
    TWIN_RANGE,
    X_RANGE,
    Y_RANGE,
    axes2_guides,
    axes2_scene,
    axes2_view,
    twin_domain,
)

NATIVE = os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") == "1"
native = pytest.mark.skipif(
    not NATIVE, reason="native Datoviz capture runs in the GPU qualification lane"
)
SIZE = (640, 480)


@pytest.fixture
def axes2_shots():
    """Save captures to ``GSP_AXES2_SHOTS_DIR`` when set (qualification evidence)."""
    root = os.environ.get("GSP_AXES2_SHOTS_DIR")

    def save(name: str, png: bytes) -> None:
        if root:
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, f"{name}.png"), "wb") as handle:
                handle.write(png)

    return save


# ---------------------------------------------------------------------------------------------
# GPU-free: probe and advertisement
# ---------------------------------------------------------------------------------------------


def _qualified(datoviz) -> bool:
    return not _axes2._qualification_layout_diagnostics(datoviz)


def test_runtime_is_advertised_only_with_the_checkpoint2_audit_fixes():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_panel_add_axis"):
        pytest.skip("installed Datoviz predates ARCH-AXES-2")
    diagnostics = _axes2.datoviz_axes2_diagnostics(datoviz)
    if _qualified(datoviz):
        # Checkpoint 2: layout, GPU-free twin-text behaviour and converters all pass.
        assert diagnostics == ()
        assert _axes2._twin_text_placement_diagnostics(datoviz) == []
        assert _axes2.datoviz_axes2_capabilities(datoviz) == AXES2_CAPABILITIES
        return
    # b103249f2: symbols, record sizes and converters pass; the audit-fix layouts do not.
    assert diagnostics
    assert all(item.startswith("datoviz_axes2_unqualified:") for item in diagnostics)
    assert any(
        item.startswith("datoviz_axes2_unqualified:DvzTextPlacement=72!=80") for item in diagnostics
    )
    assert any("DvzGuideLayout=208!=224" in item for item in diagnostics)
    assert _axes2.datoviz_axes2_capabilities(datoviz) == ()


def test_native_converters_match_the_gsp_reference_without_a_device():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_axis_convert_forward"):
        pytest.skip("installed Datoviz predates ARCH-AXES-2")
    for converter in _axes2._PROBE_CONVERTERS:
        assert _axes2._converter_round_trip_matches(datoviz, converter)


def test_capability_snapshot_advertises_view2d_axes_only_on_a_qualified_runtime():
    from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

    bare = gsp_capability_snapshot_from_datoviz(None, dvz=None)
    assert bare.layout_capability.view2d_axes == ()
    assert "datoviz_axes2_diagnostics" in bare.metadata
    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    expected = AXES2_CAPABILITIES if _qualified(datoviz) else ()
    assert caps.layout_capability.view2d_axes == expected
    if not expected:
        assert caps.metadata["datoviz_axes2_diagnostics"]


def _record(size: int, names: tuple[str, ...] = ()) -> type:
    fields = [(name, ctypes.c_uint32) for name in names]
    pad = size - 4 * len(names)
    fields.append(("_pad", ctypes.c_ubyte * pad))
    return type("R", (ctypes.Structure,), {"_fields_": fields})


def _tail_record(size: int, names: tuple[str, ...], head: int) -> type:
    """A record whose ``names`` (uint32) start at byte ``head``."""
    fields = [("_head", ctypes.c_ubyte * head), *((name, ctypes.c_uint32) for name in names)]
    fields.append(("_pad", ctypes.c_ubyte * (size - head - 4 * len(names))))
    return type("R", (ctypes.Structure,), {"_fields_": fields})


def _fake_dvz(
    *, drop: str | None = None, sizes: dict[str, int] | None = None, v0: bool = False
) -> SimpleNamespace:
    names: dict[str, object] = {name: (lambda *a: 0) for name in _axes2.NATIVE_AXES2_SYMBOLS}
    names.update({name: i for i, name in enumerate(_axes2.NATIVE_AXES2_CONSTANTS)})
    fields = dict(_axes2.NATIVE_AXES2_RECORD_FIELDS)
    for record, size in _axes2.NATIVE_AXES2_RECORD_SIZES:
        names[record] = _record((sizes or {}).get(record, size), fields.get(record, ()))
    names["DvzTextPlacement"] = (
        _record(72) if v0 else _tail_record(80, ("domain_x", "domain_y"), 68)
    )
    identity = ("axis_role", "axis_side", "axis_domain")
    names["DvzGuideLayout"] = _record(208) if v0 else _tail_record(224, identity, 208)
    names["DvzGuideHit"] = _record(208) if v0 else _tail_record(224, identity, 208)
    if drop:
        names.pop(drop)
    return SimpleNamespace(**names)


def test_probe_refuses_missing_symbols_record_sizes_and_converter_mismatch():
    missing = _axes2.datoviz_axes2_diagnostics(_fake_dvz(drop="dvz_axis_set_side"))
    assert missing and "dvz_axis_set_side" in missing[0]
    size = _axes2.datoviz_axes2_diagnostics(_fake_dvz(sizes={"DvzAxisDesc": 128}))
    assert size and "DvzAxisDesc=128!=136" in size[0]
    # Pre-checkpoint-2 layouts (72-byte placement, 208-byte guide records): unqualified.
    old = _axes2.datoviz_axes2_diagnostics(_fake_dvz(v0=True))
    assert [item.split("=")[0] for item in old[:3]] == [
        "datoviz_axes2_unqualified:DvzTextPlacement",
        "datoviz_axes2_unqualified:DvzGuideLayout",
        "datoviz_axes2_unqualified:DvzGuideHit",
    ]
    # Layouts match, but the fake runtime cannot run the behaviour or converter probes.
    diagnostics = _axes2.datoviz_axes2_diagnostics(_fake_dvz())
    assert diagnostics[0].startswith("datoviz_axes2_unqualified:twin_text_probe_failed")
    assert diagnostics[-1].startswith("datoviz_axes2_converter_probe_failed")
    assert _axes2.datoviz_axes2_capabilities(_fake_dvz()) == ()


def test_twin_text_probe_rejects_a_runtime_that_ignores_the_domains():
    """Negative control: field layout alone is not qualification."""

    class Placement(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_uint32), ("mode", ctypes.c_int)] + [
            ("domain_x", ctypes.c_uint32),
            ("domain_y", ctypes.c_uint32),
        ]

    fake = SimpleNamespace(
        dvz_scene=lambda: object(),
        dvz_figure=lambda *a: object(),
        dvz_panel_full=lambda *a: object(),
        dvz_text=lambda *a: object(),
        dvz_text_placement=Placement,
        dvz_text_set_placement=lambda *a: 0,  # accepts twin text without a twin axis
        dvz_axis_desc=type(
            "Desc",
            (ctypes.Structure,),
            {"_fields_": [("dim", ctypes.c_int), ("role", ctypes.c_int), ("side", ctypes.c_int)]},
        ),
        dvz_panel_add_axis=lambda *a: 1,
        dvz_scene_destroy=lambda *a: None,
        DVZ_TEXT_PLACEMENT_DATA=1,
        DVZ_AXIS_ROLE_TWIN=1,
        DVZ_DIM_Y=1,
        DVZ_AXIS_SIDE_RIGHT=3,
    )
    assert _axes2._twin_text_placement_diagnostics(fake) == [
        "datoviz_axes2_unqualified:twin_text_accepted_without_twin_axis"
    ]


def test_native_convert_desc_maps_every_step_in_order():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_axis_convert_desc"):
        pytest.skip("installed Datoviz predates ARCH-AXES-2")
    converter = AxisConverter(
        (
            ConverterStep.affine(1.8, 32.0),
            ConverterStep.reciprocal(2.0),
            ConverterStep.log10(),
            ConverterStep.exp10(),
        )
    )
    desc = _axes2.native_convert_desc(datoviz, converter)
    assert desc.step_count == 4
    kinds = [desc.steps[i].kind for i in range(4)]
    assert kinds == [
        datoviz.DVZ_AXIS_CONVERT_AFFINE,
        datoviz.DVZ_AXIS_CONVERT_RECIPROCAL,
        datoviz.DVZ_AXIS_CONVERT_LOG10,
        datoviz.DVZ_AXIS_CONVERT_EXP10,
    ]
    assert (desc.steps[0].p[0], desc.steps[0].p[1]) == (1.8, 32.0)
    assert desc.steps[1].p[0] == 2.0
    values = np.array([1.0, 5.0, 40.0])
    native = _axes2._native_convert(datoviz, desc, values, inverse=False)
    np.testing.assert_allclose(native, converter.forward(values), rtol=1e-12)


# ---------------------------------------------------------------------------------------------
# GPU-free: preflight refusals and attachment binding
# ---------------------------------------------------------------------------------------------


def test_scene_is_refused_by_name_for_every_missing_capability():
    with pytest.raises(DatovizV04Unsupported) as error:
        _axes2.refuse_unrealized_axes2(axes2_scene(), (), consumed_layout=False)
    message = str(error.value)
    for code in (
        Axes2DiagnosticCode.MULTI_AXIS_NOT_SUPPORTED,
        Axes2DiagnosticCode.SECONDARY_AXIS_NOT_SUPPORTED,
        Axes2DiagnosticCode.AXIS_SIDE_NOT_SUPPORTED,
    ):
        assert code.value in message
    sides_only = axes2_scene(domain=False, secondary=False, x_side=AxisSide.TOP)
    with pytest.raises(DatovizV04Unsupported, match="GSP_GUIDE_AXIS_SIDE_NOT_SUPPORTED"):
        _axes2.refuse_unrealized_axes2(sides_only, (), consumed_layout=False)


def test_ordinary_2d_scenes_need_no_axes2_capability():
    plain = axes2_scene(domain=False, secondary=False)
    _axes2.refuse_unrealized_axes2(plain, (), consumed_layout=True)


def test_consumed_layout_and_extra_minor_ticks_are_refused_by_name():
    scene = axes2_scene()
    with pytest.raises(DatovizV04Unsupported, match="GSP_AXES2_FIELD_UNSUPPORTED.*consumed"):
        _axes2.refuse_unrealized_axes2(scene, AXES2_CAPABILITIES, consumed_layout=True)
    view = axes2_view()
    twin = twin_domain(view, scale=LINEAR_SCALE, range=(0.0, 100.0))
    guides = tuple(
        replace(g, tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()))
        if g.id == "guide:y2"
        else g
        for g in axes2_guides(view, twin, secondary=False)
    )
    minor = axes2_scene(view=view, domain=twin, guides=guides)
    with pytest.raises(DatovizV04Unsupported, match="minor ticks on extra axis guide"):
        _axes2.refuse_unrealized_axes2(minor, AXES2_CAPABILITIES, consumed_layout=False)


def test_unscaled_visual_on_a_log_twin_is_refused(monkeypatch):
    """Spheres and images stay refused on a log twin; text is drawn, and straight vectors
    are drawn only on a runtime that reports S1 vector anchors (paired proof, checkpoint 2)."""
    from gsp.protocol import ImageVisual, SphereVisual, VectorVisual
    from gsp_datoviz import _axis_scales

    scene = axes2_scene()
    text = TextVisual(
        id="visual:label",
        positions=np.array([[100.0, 10.0]]),
        texts=("tw",),
        coordinate_space=CoordinateSpace.DATA,
    )
    vector = VectorVisual(
        id="visual:vector",
        positions=np.array([[100.0, 10.0]]),
        vectors=np.array([[0.0, 90.0]]),
        colors=np.array([255, 0, 0, 255], dtype=np.uint8),
    )
    image = ImageVisual(
        id="visual:image",
        image=np.zeros((2, 2, 4), dtype=np.uint8),
        extent=(10.0, 20.0, 10.0, 100.0),
        coordinate_space=CoordinateSpace.DATA,
    )
    # Spheres are 3D-only (a View2D attachment is invalid); they stay in the refused set.
    assert _axes2._UNSCALED_TWIN_VISUAL_TYPES == (SphereVisual, ImageVisual)
    s1 = SimpleNamespace(name="S1 runtime")
    without_anchors = SimpleNamespace(name="runtime without S1 vector anchors")
    monkeypatch.setattr(_axis_scales, "anchor_families_ready", lambda dvz: dvz is s1)

    def bound(visual):
        return replace(
            scene,
            visuals=(*scene.visuals, visual),
            attachments=(
                *scene.attachments,
                VisualAttachment(visual.id, "panel:main", "view:axes2", y_domain_id="domain:y2"),
            ),
        )

    def refuse(visual, dvz):
        _axes2.refuse_unrealized_axes2(
            bound(visual), AXES2_CAPABILITIES, consumed_layout=False, dvz=dvz
        )

    for dvz in (None, without_anchors, s1):
        refuse(text, dvz)
        for visual in (image, vector):
            if visual is vector and dvz is s1:
                refuse(visual, dvz)
                continue
            name = type(visual).__name__
            with pytest.raises(DatovizV04Unsupported, match=f"{name} '{visual.id}' on a nonlinear"):
                refuse(visual, dvz)


def test_attach_domains_set_the_native_indices_for_data_only():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_panel_add_axis"):
        pytest.skip("installed Datoviz predates ARCH-AXES-2")
    from gsp_datoviz.native_api import _visual_attach_desc, attach_domains

    plain = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
    assert (plain.domain_x, plain.domain_y) == (0, 0)
    with attach_domains(0, 1):
        bound = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
        with pytest.raises(DatovizV04Unsupported, match="needs a DATA attachment"):
            _visual_attach_desc(datoviz, coord_space="view", z_layer=0)
    assert (bound.domain_x, bound.domain_y) == (0, 1)
    after = _visual_attach_desc(datoviz, coord_space="data", z_layer=0)
    assert (after.domain_x, after.domain_y) == (0, 0)


def test_attach_domains_refuse_an_old_attach_record():
    from gsp_datoviz.native_api import _apply_attach_domains, attach_domains

    with attach_domains(0, 1), pytest.raises(DatovizV04Unavailable, match="domain_x/domain_y"):
        _apply_attach_domains(SimpleNamespace(), "data")


def test_session_refuses_axes2_by_name_without_the_capability():
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    pytest.importorskip("datoviz")
    session = DatovizSession(request=SessionRequest())
    try:
        if session.capabilities.layout_capability.view2d_axes:
            pytest.skip("runtime is qualified for AXES-2")
        with pytest.raises(DatovizV04Unsupported) as error:
            session.render(axes2_scene())
        for code in (
            Axes2DiagnosticCode.MULTI_AXIS_NOT_SUPPORTED,
            Axes2DiagnosticCode.SECONDARY_AXIS_NOT_SUPPORTED,
            Axes2DiagnosticCode.AXIS_SIDE_NOT_SUPPORTED,
        ):
            assert code.value in str(error.value)
        with pytest.raises(DatovizV04Unsupported, match="GSP_GUIDE_AXIS_SIDE_NOT_SUPPORTED"):
            session.render(axes2_scene(domain=False, secondary=False, x_side=AxisSide.TOP))
    finally:
        session.close()


def _twin_bound_text(scene, *, domain_id="domain:y2"):
    text = TextVisual(
        id="visual:label",
        positions=np.array([[100.0, 10.0]]),
        texts=("tw",),
        coordinate_space=CoordinateSpace.DATA,
    )
    return replace(
        scene,
        visuals=(*scene.visuals, text),
        attachments=(
            *scene.attachments,
            VisualAttachment("visual:label", "panel:main", "view:axes2", y_domain_id=domain_id),
        ),
    )


def _colorbar_scene(scene, placement=None):
    from gsp.protocol import ColorbarGuide, ColorMapId, ColorMapRef, ColorScale, LinearNormalize

    scale = ColorScale(
        id="scale:c",
        colormap=ColorMapRef(ColorMapId.VIRIDIS),
        normalize=LinearNormalize(vmin=0.0, vmax=1.0),
    )
    bar = ColorbarGuide(
        id="colorbar:c", panel_id="panel:main", color_scale_id="scale:c", placement=placement
    )
    return replace(scene, color_scales=(scale,), colorbar_guides=(bar,))


def _partial_secondary_scene(converter, x_range):
    return axes2_scene(
        view=axes2_view(x_range=x_range),
        domain=False,
        secondary_converter=converter,
        primary_points=np.array([[max(x_range) / 2.0, 5.0]]),
    )


def test_audit_fixed_cases_pass_preflight_on_a_qualified_runtime():
    """AX2-01..04 refusals are gone: checkpoint 2 fixes them and the paired native tests
    below prove each case (twin text, log-parent ticks, same-side colorbar, partial guide)."""
    from conformance.axes2_support import log_parent_secondary_scene

    view = axes2_view()
    linear_twin = twin_domain(view, scale=LINEAR_SCALE, range=(0.0, 100.0))
    reciprocal = AxisConverter((ConverterStep.reciprocal(1.0),))
    for scene in (
        _twin_bound_text(axes2_scene(view=view, domain=linear_twin, secondary=False)),
        # Text on the log twin: native f17a670b8 text placement domains (paired proof below).
        _twin_bound_text(axes2_scene(secondary=False)),
        log_parent_secondary_scene(),
        _partial_secondary_scene(reciprocal, (-2.0, 8.0)),
        _colorbar_scene(axes2_scene(secondary=False)),
    ):
        _axes2.refuse_unrealized_axes2(scene, AXES2_CAPABILITIES, consumed_layout=False)


def test_twin_text_placement_binds_domains_or_refuses_an_old_record():
    from gsp_datoviz.native_api import apply_text_placement_domains, attach_domains

    placement = SimpleNamespace(domain_x=0, domain_y=0)
    assert apply_text_placement_domains(placement, "data") == (0, 0)
    with attach_domains(0, 1):
        assert apply_text_placement_domains(placement, "data") == (0, 1)
        assert (placement.domain_x, placement.domain_y) == (0, 1)
        with pytest.raises(DatovizV04Unsupported, match="needs a DATA attachment"):
            apply_text_placement_domains(placement, "axes")
        # A 72-byte (V0) placement record: refused by name, never drawn on the primary.
        with pytest.raises(DatovizV04Unavailable, match="DvzTextPlacement has no domain_x"):
            apply_text_placement_domains(SimpleNamespace(), "data")


def test_twin_text_never_shares_a_native_batch_with_primary_text():
    from gsp_datoviz._text_batches import NativeTextObjectState, TextBatchKey

    primary = NativeTextObjectState(panel_id="p", panel_key=1, mode=1, scene_anchor=0)
    twin = replace(primary, domain_y=1)
    assert TextBatchKey(primary, 10.0) != TextBatchKey(twin, 10.0)


# ---------------------------------------------------------------------------------------------
# Native offscreen qualification
# ---------------------------------------------------------------------------------------------


def _lowering_session():
    """A session that lowers AXES-2 even on an unqualified runtime (explicit test grant).

    The b103249f2 wheel is not advertised (native audit AX2-01..09 open). These native tests
    check the GSP lowering itself, so they grant the capability ids explicitly; this is
    lowering evidence, not native qualification. The paired qualification tests below use
    ``_product_render`` (no grant) and skip on unqualified runtimes.
    """
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    layout = replace(session.capabilities.layout_capability, view2d_axes=AXES2_CAPABILITIES)
    session.capabilities = replace(session.capabilities, layout_capability=layout)
    return session


def _render(scene, *, keep_open: bool = False):
    from gsp_datoviz._fixed_aspect import native_plot_rect

    session = _lowering_session()
    try:
        renderer = session.render(scene)
        png = bytes(renderer.capture_png_bytes())
        plot = native_plot_rect(renderer.dvz, renderer.panel)
        diagnostics = session.diagnostics
    except BaseException:
        session.close()
        raise
    if keep_open:
        return session, renderer, png, plot, diagnostics
    session.close()
    return png, plot, diagnostics


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _oracle(plot, points, *, view_x=X_RANGE, y_range=Y_RANGE, log=False):
    """Analytic pixel centres (logical px) of DATA points in a linear-x plot."""
    x = plot.x + plot.width * (points[:, 0] - view_x[0]) / (view_x[1] - view_x[0])
    if log:
        lo, hi = (math.log10(v) for v in y_range)
        fy = (np.log10(points[:, 1]) - lo) / (hi - lo)
    else:
        fy = (points[:, 1] - y_range[0]) / (y_range[1] - y_range[0])
    return list(zip(x, plot.y + plot.height * (1.0 - fy)))


def _centroid(image, centre, channel, radius=14):
    x0, y0 = int(centre[0]) - radius, int(centre[1]) - radius
    win = image[y0 : y0 + 2 * radius + 1, x0 : x0 + 2 * radius + 1, :3].astype(float)
    other = np.max(np.delete(win, channel, axis=2), axis=2)
    mask = (win[:, :, channel] - other) > 100
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (x0 + float(xs.mean()) + 0.5, y0 + float(ys.mean()) + 0.5)


def _assert_markers(image, plot, *, scale=1.0, twin=True, tol=0.75, **oracle):
    cases = [(PRIMARY_POINTS, 0, False, Y_RANGE)]
    if twin:
        cases.append((TWIN_POINTS, 1, True, oracle.pop("twin_range", TWIN_RANGE)))
    view_x = oracle.pop("view_x", X_RANGE)
    y_primary = oracle.pop("y_range", Y_RANGE)
    for points, channel, log, y_range in cases:
        for centre in _oracle(
            plot, points, view_x=view_x, y_range=y_primary if not log else y_range, log=log
        ):
            if not (plot.x < centre[0] < plot.x + plot.width):
                continue
            if not (plot.y < centre[1] < plot.y + plot.height):
                continue
            expected = (centre[0] * scale, centre[1] * scale)
            found = _centroid(image, expected, channel, radius=round(14 * scale))
            assert found is not None, f"no marker near {expected}"
            assert math.hypot(found[0] - expected[0], found[1] - expected[1]) < tol * scale


def _ink(image, plot, side, scale=1.0):
    x0, y0 = int(plot.x * scale), int(plot.y * scale)
    x1, y1 = int((plot.x + plot.width) * scale), int((plot.y + plot.height) * scale)
    band = {
        "top": image[: y0 - 2, x0:x1],
        "bottom": image[y1 + 2 :, x0:x1],
        "left": image[y0:y1, : x0 - 2],
        "right": image[y0:y1, x1 + 2 :],
    }[side][..., :3]
    # Dark ink on the white figure background.
    return int((band.max(axis=2) < 128).sum())


@native
def test_native_twin_and_secondary_markers_land_on_the_oracle(axes2_shots):
    png, plot, diagnostics = _render(axes2_scene())
    axes2_shots("twin_secondary", png)
    image = _image(png)
    _assert_markers(image, plot)
    for side in ("top", "bottom", "left", "right"):
        assert _ink(image, plot, side) > 50, side
    assert not any("CONVERTER_UNDEFINED" in item for item in diagnostics)


@native
def test_native_pick_reports_twin_units_for_twin_visuals():
    session, renderer, _, plot, _ = _render(axes2_scene(point_size_px=24.0), keep_open=True)
    try:
        cases = (
            (
                "visual:twin",
                TWIN_POINTS[1],
                _oracle(plot, TWIN_POINTS, log=True, y_range=TWIN_RANGE)[1],
            ),
            ("visual:primary", PRIMARY_POINTS[1], _oracle(plot, PRIMARY_POINTS)[1]),
        )
        for visual_id, data, (x, y) in cases:
            result = session.query(
                QueryRequest(
                    id=f"query:{visual_id}",
                    panel_id="panel:main",
                    coordinate=(float(x), float(y)),
                    coordinate_space=QueryCoordinateSpace.PANEL,
                    scope=QueryScope.DATA,
                    requested_payload=(QueryPayload.IDENTITY,),
                )
            )
            assert result.hit and result.visual_id == visual_id
            # Q1: the inverse is exact in the hit attachment's domains (twin units on a twin).
            px_x = (X_RANGE[1] - X_RANGE[0]) / plot.width
            assert result.data_coordinate[0] == pytest.approx(data[0], abs=0.5 * px_x)
            assert result.data_coordinate[1] == pytest.approx(data[1], rel=1e-3)
    finally:
        session.close()


@native
def test_native_navigation_moves_twin_domains_by_the_shared_rule(axes2_shots):
    session, renderer, _, plot, _ = _render(axes2_scene(), keep_open=True)
    try:
        scene = axes2_scene()
        view = scene.views2d[0]
        rect = LogicalPixelRect(plot.x, plot.y, plot.width, plot.height)
        for step, after in enumerate(
            (
                pan_view2d(view, rect, 64.0, -48.0),
                zoom_view2d_about(view, rect, (200.0, 300.0), 1.7, 0.6),
                view,  # reset returns every domain to its source range
            )
        ):
            renderer.apply_retained_view2d_navigation(after)
            (expected,) = navigate_axis_domains(view, after, scene.axis_domains)
            native = _axes2.native_visible_domain(renderer, AxisDimension.Y, 1)
            assert native == pytest.approx(expected.range, rel=1e-12)
            assert _axes2.axes2_panel_domains(renderer)[0].range == expected.range
            png = bytes(renderer.capture_png_bytes())
            axes2_shots(f"navigate_{step}", png)
            _assert_markers(
                _image(png),
                plot,
                view_x=after.x_range,
                y_range=after.y_range,
                twin_range=expected.range,
            )
        assert expected.range == TWIN_RANGE
    finally:
        session.close()


@native
@pytest.mark.parametrize("device_scale", [1.0, 2.0])
def test_native_markers_and_guides_scale_with_the_device(device_scale, axes2_shots):
    canvas = CanvasSize.host_logical_px(*SIZE).with_requested_device_scale(device_scale)
    png, plot, _ = _render(axes2_scene(canvas_size=canvas))
    axes2_shots(f"dpr{device_scale:g}", png)
    image = _image(png)
    assert image.shape[:2] == (round(SIZE[1] * device_scale), round(SIZE[0] * device_scale))
    _assert_markers(image, plot, scale=device_scale)
    for side in ("top", "right"):
        assert _ink(image, plot, side, device_scale) > 50 * device_scale


@native
def test_native_reserve_bands_follow_the_guide_sides(axes2_shots):
    plain_png, plain, _ = _render(axes2_scene(domain=False, secondary=False))
    full_png, full, _ = _render(axes2_scene())
    swapped_png, swapped, _ = _render(
        axes2_scene(domain=False, secondary=False, x_side=AxisSide.TOP, y_side=AxisSide.RIGHT)
    )
    hidden_png, hidden, _ = _render(axes2_scene(secondary=False, twin_guide=False))
    for name, png in (
        ("plain", plain_png),
        ("full", full_png),
        ("swapped", swapped_png),
        ("twin_no_guide", hidden_png),
    ):
        axes2_shots(f"reserve_{name}", png)
    # Top and right guides take their own bands: the plot shrinks from those sides.
    assert full.y > plain.y + 10 and full.x + full.width < plain.x + plain.width - 10
    assert full.y + full.height == pytest.approx(plain.y + plain.height, abs=1.0)
    # Primary guides moved to the top and right leave the bottom and left free.
    image = _image(swapped_png)
    assert _ink(image, swapped, "top") > 50 and _ink(image, swapped, "right") > 50
    assert swapped.y > plain.y + 10 and swapped.x < plain.x - 10
    # A twin without a guide keeps its domain but draws no right guide.
    image = _image(hidden_png)
    assert _ink(image, hidden, "right") == 0
    _assert_markers(image, hidden)


@native
def test_native_secondary_defined_range_is_drawn(axes2_shots):
    # Away from 0 the converter is defined everywhere: no diagnostic, a full guide.
    reciprocal = AxisConverter((ConverterStep.reciprocal(1.0),))
    view = axes2_view(x_range=(10.0, 360.0))
    png, plot, diagnostics = _render(
        axes2_scene(view=view, domain=False, secondary_converter=reciprocal)
    )
    axes2_shots("secondary_reciprocal", png)
    assert not any("CONVERTER_UNDEFINED" in item for item in diagnostics)
    assert _ink(_image(png), plot, "top") > 50


@native
def test_native_matches_the_matplotlib_reference_marker_fractions():
    """Both adapters put every marker at the same plot-relative fraction."""
    from gsp.backends import SessionRequest
    from gsp_matplotlib.session import MatplotlibSession

    scene = axes2_scene()
    png, plot, _ = _render(scene)
    image = _image(png)
    with MatplotlibSession(request=SessionRequest()) as session:
        reference = session.render(scene)
        mpl_png = session.capture()
        mpl_plot = reference.layout_snapshot.only_panel().plot_rect_px
    mpl_image = _image(mpl_png)
    for points, channel, log, y_range in (
        (PRIMARY_POINTS, 0, False, Y_RANGE),
        (TWIN_POINTS, 1, True, TWIN_RANGE),
    ):
        for native_c, mpl_c in zip(
            _oracle(plot, points, y_range=y_range, log=log),
            _oracle(mpl_plot, points, y_range=y_range, log=log),
        ):
            got = _centroid(image, native_c, channel)
            ref = _centroid(mpl_image, mpl_c, channel)
            assert got is not None and ref is not None
            frac = ((got[0] - plot.x) / plot.width, (got[1] - plot.y) / plot.height)
            mpl_frac = (
                (ref[0] - mpl_plot.x) / mpl_plot.width,
                (ref[1] - mpl_plot.y) / mpl_plot.height,
            )
            assert frac == pytest.approx(mpl_frac, abs=0.005)


# ---------------------------------------------------------------------------------------------
# Paired qualification on a qualified runtime (native checkpoint 2): product sessions, no
# capability override. Each case proves one lifted audit refusal (AX2-01..04).
# ---------------------------------------------------------------------------------------------


def _product_render(scene, *, keep_open: bool = False):
    """Render through the product capability path; skip unless the runtime is qualified."""
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    if session.capabilities.layout_capability.view2d_axes != AXES2_CAPABILITIES:
        session.close()
        pytest.skip("runtime is not qualified for AXES-2 (no paired qualification)")
    try:
        renderer = session.render(scene)
        png = bytes(renderer.capture_png_bytes())
        plot = native_plot_rect(renderer.dvz, renderer.panel)
    except BaseException:
        session.close()
        raise
    if keep_open:
        return session, renderer, png, plot
    diagnostics = tuple(session.diagnostics)
    session.close()
    return png, plot, diagnostics


def _guide_records(renderer) -> list[dict]:
    """Native guide layout records (DvzGuideLayout, axis identity included)."""
    dvz = renderer.dvz
    snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
    out = []
    try:
        for index in range(dvz.dvz_panel_frame_guide_count(snapshot)):
            record = dvz.DvzGuideLayout()
            if not dvz.dvz_panel_frame_guide_layout(snapshot, index, ctypes.byref(record)):
                continue
            box = record.box_px
            out.append(
                dict(
                    kind=int(record.kind),
                    part=int(record.part),
                    label=record.label.decode("utf-8", "replace"),
                    value=float(record.data_value) if record.has_data_value else None,
                    axis_role=int(record.axis_role),
                    axis_side=int(record.axis_side),
                    axis_domain=int(record.axis_domain),
                    has_axis=bool(record.has_axis),
                    box=(float(box.x), float(box.y), float(box.width), float(box.height)),
                )
            )
    finally:
        dvz.dvz_panel_frame_unref(snapshot)
    return out


def _axis_texts(records, dvz, role) -> list[dict]:
    return [
        r
        for r in records
        if r["has_axis"]
        and r["axis_role"] == int(role)
        and r["part"] == int(dvz.DVZ_GUIDE_PART_TEXT)
    ]


@native
def test_native_axis_identity_snapshots_name_twin_and_secondary_axes():
    """AX2-09: the 224-byte guide records name the axis role, side and domain."""
    session, renderer, _, _ = _product_render(axes2_scene(), keep_open=True)
    try:
        dvz = renderer.dvz
        records = _guide_records(renderer)
        twin = _axis_texts(records, dvz, dvz.DVZ_AXIS_ROLE_TWIN)
        secondary = _axis_texts(records, dvz, dvz.DVZ_AXIS_ROLE_SECONDARY)
        assert {r["axis_side"] for r in twin} == {int(dvz.DVZ_AXIS_SIDE_RIGHT)}
        assert {r["axis_domain"] for r in twin} == {1}
        assert "pressure" in {r["label"] for r in twin}
        # Twin ticks are in twin (log) units: decades over TWIN_RANGE.
        assert sorted(r["value"] for r in twin if r["value"] is not None) == pytest.approx(
            [1.0, 10.0, 100.0, 1000.0, 10000.0]
        )
        assert {r["axis_side"] for r in secondary} == {int(dvz.DVZ_AXIS_SIDE_TOP)}
        assert {r["axis_domain"] for r in secondary} == {0}
        assert "radians" in {r["label"] for r in secondary}
    finally:
        session.close()


@native
def test_native_log_parent_secondary_ticks_decades_like_the_reference(axes2_shots):
    """AX2-02 paired proof: native and reference both tick 1/x over log [0.02, 1] at the
    decades 1 and 10, at the parent pixel of each decade."""
    from gsp.backends import SessionRequest
    from gsp_matplotlib._axes2 import axes2_plan
    from gsp_matplotlib.session import MatplotlibSession

    from conformance.axes2_support import (
        LOG_PARENT_DECADES,
        LOG_PARENT_RANGE,
        log_parent_secondary_scene,
    )

    scene = log_parent_secondary_scene()
    session, renderer, png, plot = _product_render(scene, keep_open=True)
    try:
        axes2_shots("log_parent_secondary", png)
        dvz = renderer.dvz
        ticks = [
            r
            for r in _axis_texts(_guide_records(renderer), dvz, dvz.DVZ_AXIS_ROLE_SECONDARY)
            if r["value"] is not None
        ]
        assert sorted(r["value"] for r in ticks) == pytest.approx(list(LOG_PARENT_DECADES))
        lo, hi = (math.log10(v) for v in LOG_PARENT_RANGE)
        for record in ticks:
            parent = 1.0 / record["value"]
            expected_x = plot.x + plot.width * (math.log10(parent) - lo) / (hi - lo)
            x, _, w, _ = record["box"]
            assert x + w / 2.0 == pytest.approx(expected_x, abs=1.5)
    finally:
        session.close()
    with MatplotlibSession(request=SessionRequest()) as reference:
        result = reference.render(scene)
        secondary = axes2_plan(result.axes).secondary_axes["guide:x2"]
        a, b = sorted(secondary.get_xlim())
        mpl = [float(t) for t in secondary.get_xticks() if a <= t <= b]
    assert mpl == pytest.approx(list(LOG_PARENT_DECADES))


@native
@pytest.mark.parametrize(
    ("converter", "x_range"),
    [
        (AxisConverter((ConverterStep.reciprocal(1.0),)), (-2.0, 8.0)),
        (AxisConverter((ConverterStep.log10(),)), (0.0, 100.0)),
    ],
    ids=["reciprocal_across_zero", "log10_from_zero"],
)
def test_native_partial_secondary_follows_the_widest_piece_policy(converter, x_range, axes2_shots):
    """AX2-04 paired proof: spine and label stay, ticks only on the widest valid piece (12 px
    from the singular value), one diagnostic per transition, like the reference."""
    from gsp.protocol import secondary_guide_tick_piece

    scene = _partial_secondary_scene(converter, x_range)
    session, renderer, png, plot = _product_render(scene, keep_open=True)
    try:
        axes2_shots(f"partial_{converter.steps[0].kind.value}", png)
        dvz = renderer.dvz
        texts = _axis_texts(_guide_records(renderer), dvz, dvz.DVZ_AXIS_ROLE_SECONDARY)
        assert "radians" in {r["label"] for r in texts}
        assert _ink(_image(png), plot, "top") > 50  # spine, ticks and labels drawn
        values = [r["value"] for r in texts if r["value"] is not None]
        assert len(values) >= 2
        view = scene.views2d[0]
        guide = next(g for g in scene.axis_guides if g.id == "guide:x2")
        lo, hi = secondary_guide_tick_piece(view, guide, plot_extent_px=plot.width)
        parents = converter.inverse(np.asarray(values, dtype=np.float64))
        tol = 1e-6 * (hi - lo)
        assert all(lo - tol <= p <= hi + tol for p in parents), (lo, hi, parents)
        diagnostics = [
            item for item in session.diagnostics if "GSP_GUIDE_CONVERTER_UNDEFINED_RANGE" in item
        ]
        assert len(diagnostics) == 1 and "widest piece" in diagnostics[0]
        # Navigate to a defined range and back: one more diagnostic, never a hidden guide.
        defined = replace(view, x_range=(10.0, 100.0))
        renderer.apply_retained_view2d_navigation(defined)
        renderer.capture_png_bytes()
        renderer.apply_retained_view2d_navigation(view)
        back = bytes(renderer.capture_png_bytes())
        assert _ink(_image(back), plot, "top") > 50
        state = renderer.axes2_panels[renderer.panel_id]
        assert sum("CONVERTER_UNDEFINED_RANGE" in item for item in state.diagnostics) == 2
    finally:
        session.close()


@native
def test_native_same_side_colorbar_sits_outside_the_twin_guide(axes2_shots):
    """AX2-03 paired proof: a right colorbar next to the right twin guide is placed outside
    it (native 7d971b416): no box overlap, the plot shrinks, markers stay on the oracle."""
    scene = axes2_scene(secondary=False)
    _, plain, _ = _product_render(scene)
    session, renderer, png, plot = _product_render(_colorbar_scene(scene), keep_open=True)
    try:
        axes2_shots("same_side_colorbar", png)
        dvz = renderer.dvz
        records = _guide_records(renderer)
        twin = _axis_texts(records, dvz, dvz.DVZ_AXIS_ROLE_TWIN)
        bars = [r for r in records if r["kind"] == int(dvz.DVZ_GUIDE_KIND_COLORBAR)]
        assert twin and bars
        twin_right = max(r["box"][0] + r["box"][2] for r in twin)
        bar_left = min(r["box"][0] for r in bars)
        assert bar_left >= twin_right - 0.5, (bar_left, twin_right)
        assert plot.x + plot.width < plain.x + plain.width - 10
        _assert_markers(_image(png), plot)
    finally:
        session.close()


TWIN_TEXT_RANGE = (0.0, 100.0)
BLUE = (20, 40, 235, 255)


def _twin_text_scene(*, clip_panel: bool, twin_y: float = 70.0):
    from gsp.protocol import ClipScope, TextAnchorX, TextAnchorY

    view = axes2_view()
    twin = twin_domain(view, scale=LINEAR_SCALE, range=TWIN_TEXT_RANGE)
    base = axes2_scene(
        view=view, domain=twin, secondary=False, twin_points=np.array([[45.0, 50.0]])
    )
    text = TextVisual(
        id="visual:label",
        positions=np.array([[120.0, twin_y], [240.0, 30.0]]),
        texts=("O", "O"),
        coordinate_space=CoordinateSpace.DATA,
        rgba=np.array(BLUE, dtype=np.uint8),
        font_size_px=28.0,
        anchor_x=TextAnchorX.CENTER,
        anchor_y=TextAnchorY.CENTER,
    )
    attachment = VisualAttachment(
        "visual:label",
        "panel:main",
        view.id,
        y_domain_id=twin.id,
        clip_scope=ClipScope.PANEL if clip_panel else ClipScope.PLOT,
    )
    # Control: the same glyph bound to the primary domain, at the primary value of twin 30
    # (y = 3), so glyph metrics cancel out of the comparison.
    control = replace(text, id="visual:control", positions=np.array([[60.0, 3.0]]), texts=("O",))
    control_attachment = VisualAttachment(
        "visual:control", "panel:main", view.id, clip_scope=attachment.clip_scope
    )
    return replace(
        base,
        visuals=(*base.visuals, text, control),
        attachments=(*base.attachments, attachment, control_attachment),
    )


def _blue_centroid(image, centre, scale=1.0, radius=24):
    r = round(radius * scale)
    x0, y0 = max(int(centre[0] * scale) - r, 0), max(int(centre[1] * scale) - r, 0)
    win = image[y0 : y0 + 2 * r + 1, x0 : x0 + 2 * r + 1, :3].astype(float)
    mask = (win[:, :, 2] - np.max(win[:, :, :2], axis=2)) > 100
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return ((x0 + float(xs.mean()) + 0.5) / scale, (y0 + float(ys.mean()) + 0.5) / scale)


def _twin_text_oracle(plot, x, twin_y, *, view_x=X_RANGE, twin_range=TWIN_TEXT_RANGE):
    fx = (x - view_x[0]) / (view_x[1] - view_x[0])
    fy = (twin_y - twin_range[0]) / (twin_range[1] - twin_range[0])
    return (plot.x + plot.width * fx, plot.y + plot.height * (1.0 - fy))


@native
@pytest.mark.parametrize("batched", [True, False], ids=["batched", "per_string"])
@pytest.mark.parametrize("clip_panel", [False, True], ids=["plot_clip", "no_plot_clip"])
@pytest.mark.parametrize("device_scale", [1.0, 2.0])
def test_native_twin_text_follows_the_twin_domain(
    batched, clip_panel, device_scale, monkeypatch, axes2_shots
):
    """AX2-01 paired proof: DATA text bound to a twin lands at the twin oracle (never at the
    primary mapping), in both clip modes and both text paths, at DPR 1 and 2, and follows
    twin-domain navigation."""
    from gsp_datoviz._text_batches import NATIVE_TEXT_BATCHES_ENV

    monkeypatch.setenv(NATIVE_TEXT_BATCHES_ENV, "1" if batched else "0")
    # The second label sits just above the plot: drawn only without plot clipping.
    scene = _twin_text_scene(clip_panel=clip_panel, twin_y=103.0)
    canvas = CanvasSize.host_logical_px(*SIZE).with_requested_device_scale(device_scale)
    scene = replace(scene, canvas_size=canvas)
    session, renderer, png, plot = _product_render(scene, keep_open=True)
    tag = f"twin_text_{'batched' if batched else 'string'}_{'panel' if clip_panel else 'plot'}"
    try:
        axes2_shots(f"{tag}_dpr{device_scale:g}", png)
        image = _image(png)

        def relative_error(img, view_x, y_range, twin_range):
            """Twin label offset from its oracle minus the primary control label's offset."""
            target = _twin_text_oracle(plot, 240.0, 30.0, view_x=view_x, twin_range=twin_range)
            control_at = _twin_text_oracle(plot, 60.0, 3.0, view_x=view_x, twin_range=y_range)
            twin = _blue_centroid(img, target, device_scale)
            control = _blue_centroid(img, control_at, device_scale)
            assert twin is not None and control is not None
            return math.hypot(
                (twin[0] - target[0]) - (control[0] - control_at[0]),
                (twin[1] - target[1]) - (control[1] - control_at[1]),
            )

        assert relative_error(image, X_RANGE, Y_RANGE, TWIN_TEXT_RANGE) < 0.75
        # The label above the plot is drawn only without plot clipping (NO_PLOT_CLIP). Twin
        # y = 30 through the primary domain would land far above the plot instead.
        outside = _twin_text_oracle(plot, 120.0, 103.0)
        x0 = round((outside[0] - 20.0) * device_scale)
        x1 = round((outside[0] + 20.0) * device_scale)
        band = image[: max(round(plot.y * device_scale) - 1, 0), x0:x1, :3].astype(float)
        blue_above = int(((band[:, :, 2] - np.max(band[:, :, :2], axis=2)) > 100).sum())
        if clip_panel:
            assert blue_above > 20 * device_scale**2
        else:
            assert blue_above == 0
        # Navigation: pan the view; the twin domain moves by the shared rule, text follows.
        view = scene.views2d[0]
        rect = LogicalPixelRect(plot.x, plot.y, plot.width, plot.height)
        after = pan_view2d(view, rect, 40.0, -30.0)
        renderer.apply_retained_view2d_navigation(after)
        (moved,) = navigate_axis_domains(view, after, scene.axis_domains)
        png2 = bytes(renderer.capture_png_bytes())
        axes2_shots(f"{tag}_dpr{device_scale:g}_panned", png2)
        assert relative_error(_image(png2), after.x_range, after.y_range, moved.range) < 0.75
    finally:
        session.close()


def _log_twin_text_scene(*, clip_panel: bool):
    """DATA text bound to the log twin (TWIN_RANGE = [1, 1e4]) next to primary [0, 10]."""
    from gsp.protocol import ClipScope, TextAnchorX, TextAnchorY

    view = axes2_view()
    twin = twin_domain(view)  # log, TWIN_RANGE
    base = axes2_scene(view=view, domain=twin, secondary=False)
    text = TextVisual(
        id="visual:label",
        # Twin 100 is the plot middle on [1, 1e4]; twin 1.25e4 sits just above the plot.
        positions=np.array([[240.0, 100.0], [120.0, 1.25e4]]),
        texts=("O", "O"),
        coordinate_space=CoordinateSpace.DATA,
        rgba=np.array(BLUE, dtype=np.uint8),
        font_size_px=28.0,
        anchor_x=TextAnchorX.CENTER,
        anchor_y=TextAnchorY.CENTER,
    )
    scope = ClipScope.PANEL if clip_panel else ClipScope.PLOT
    attachment = VisualAttachment(
        "visual:label", "panel:main", view.id, y_domain_id=twin.id, clip_scope=scope
    )
    # Control: the same glyph on the primary domain at y = 2.5 (a quarter of [0, 10]).
    control = replace(text, id="visual:control", positions=np.array([[60.0, 2.5]]), texts=("O",))
    control_attachment = VisualAttachment("visual:control", "panel:main", view.id, clip_scope=scope)
    return replace(
        base,
        visuals=(*base.visuals, text, control),
        attachments=(*base.attachments, attachment, control_attachment),
    )


def _log_fraction(value, value_range):
    lo, hi = (math.log10(v) for v in value_range)
    return (math.log10(value) - lo) / (hi - lo)


@native
@pytest.mark.parametrize("batched", [True, False], ids=["batched", "per_string"])
@pytest.mark.parametrize("clip_panel", [False, True], ids=["plot_clip", "no_plot_clip"])
def test_native_log_twin_text_follows_the_twin_domain(
    batched, clip_panel, monkeypatch, axes2_shots
):
    """Lifted refusal: DATA text on a log twin domain lands at the twin's log oracle.

    The label at twin 100 on [1, 1e4] sits at the middle of the plot, never at the primary
    mapping of 100 on [0, 10] (far above the plot). The source pixel anchor is measured
    against a primary control glyph, so glyph metrics cancel. Both clip modes and both text
    paths are covered. A twin-only domain change and a pan move the label; the primary
    control stays put on the twin change.
    """
    from gsp_datoviz._text_batches import NATIVE_TEXT_BATCHES_ENV

    monkeypatch.setenv(NATIVE_TEXT_BATCHES_ENV, "1" if batched else "0")
    scene = replace(
        _log_twin_text_scene(clip_panel=clip_panel), canvas_size=CanvasSize.pixel_exact(*SIZE)
    )
    session, renderer, png, plot = _product_render(scene, keep_open=True)
    tag = f"log_twin_text_{'batched' if batched else 'string'}_{'panel' if clip_panel else 'plot'}"
    try:
        axes2_shots(tag, png)

        def anchor(x, fy, view_x=X_RANGE):
            fx = (x - view_x[0]) / (view_x[1] - view_x[0])
            return (plot.x + plot.width * fx, plot.y + plot.height * (1.0 - fy))

        def measure(img, twin_range, view_x=X_RANGE, y_range=Y_RANGE):
            target = anchor(240.0, _log_fraction(100.0, twin_range), view_x)
            control_at = anchor(60.0, (2.5 - y_range[0]) / (y_range[1] - y_range[0]), view_x)
            twin = _blue_centroid(img, target)
            control = _blue_centroid(img, control_at)
            assert twin is not None and control is not None, (target, control_at)
            error = math.hypot(
                (twin[0] - target[0]) - (control[0] - control_at[0]),
                (twin[1] - target[1]) - (control[1] - control_at[1]),
            )
            return error, control

        image = _image(png)
        error, control_before = measure(image, TWIN_RANGE)
        assert error < 0.75
        # Twin 1.25e4 is above the plot: drawn only without plot clipping (NO_PLOT_CLIP).
        outside = anchor(120.0, _log_fraction(1.25e4, TWIN_RANGE))
        band = image[
            : max(round(plot.y) - 1, 0), round(outside[0] - 20) : round(outside[0] + 20), :3
        ]
        band = band.astype(float)
        blue_above = int(((band[:, :, 2] - np.max(band[:, :, :2], axis=2)) > 100).sum())
        assert (blue_above > 20) if clip_panel else (blue_above == 0)

        # Twin-only domain change on the live panel: only the twin range moves.
        state = renderer.axes2_panels[renderer.panel_id]
        (domain,) = state.domains
        changed = replace(domain, range=(10.0, 1.0e5))
        _axes2._set_twin_domain(
            renderer.dvz, renderer.panel, changed, state.domain_index[domain.id], scale=False
        )
        png2 = bytes(renderer.capture_png_bytes())
        axes2_shots(f"{tag}_twin_only_change", png2)
        error, control_after = measure(_image(png2), changed.range)
        assert error < 0.75
        assert (
            math.hypot(control_after[0] - control_before[0], control_after[1] - control_before[1])
            < 0.25
        )
        _axes2._set_twin_domain(
            renderer.dvz, renderer.panel, domain, state.domain_index[domain.id], scale=False
        )

        # Navigation: pan; the log twin moves by the shared rule and the text follows.
        view = scene.views2d[0]
        rect = LogicalPixelRect(plot.x, plot.y, plot.width, plot.height)
        after = pan_view2d(view, rect, 40.0, -30.0)
        renderer.apply_retained_view2d_navigation(after)
        (moved,) = navigate_axis_domains(view, after, scene.axis_domains)
        png3 = bytes(renderer.capture_png_bytes())
        axes2_shots(f"{tag}_panned", png3)
        error, _ = measure(_image(png3), moved.range, after.x_range, after.y_range)
        assert error < 0.75
    finally:
        session.close()


TWIN_VECTOR_X = 200.0  # clear of the fixture markers
CLIPPED_VECTOR_X = 225.0
CONTROL_VECTOR_X = 135.0


def _log_twin_vector_scene():
    """Straight DATA vectors on the log twin ([1, 1e4]) next to a primary-domain control.

    - twin vector, tail 10 to head 1000: plot fractions 0.25 to 0.75 on the log twin;
    - twin vector, tail 100 to head 1e5: the head (fraction 1.25) is clipped at the plot top;
    - control on the primary [0, 10], tail 2.5 to head 7.5 (the same fractions, linear).
    """
    from gsp.protocol import VectorCap, VectorVisual

    view = axes2_view()
    twin = twin_domain(view)  # log, TWIN_RANGE
    base = axes2_scene(view=view, domain=twin, secondary=False)

    def vector(visual_id, x, tail, head):
        return VectorVisual(
            id=visual_id,
            positions=np.array([[x, tail]], dtype=np.float64),
            vectors=np.array([[0.0, head - tail]], dtype=np.float64),
            colors=np.array(BLUE, dtype=np.uint8),
            widths_px=4.0,
            start_cap=VectorCap.BUTT,
            end_cap=VectorCap.BUTT,
        )

    visuals = (
        vector("visual:twin-vector", TWIN_VECTOR_X, 10.0, 1000.0),
        vector("visual:clipped-vector", CLIPPED_VECTOR_X, 100.0, 1.0e5),
        vector("visual:control-vector", CONTROL_VECTOR_X, 2.5, 7.5),
    )
    attachments = (
        VisualAttachment("visual:twin-vector", "panel:main", view.id, y_domain_id=twin.id),
        VisualAttachment("visual:clipped-vector", "panel:main", view.id, y_domain_id=twin.id),
        VisualAttachment("visual:control-vector", "panel:main", view.id),
    )
    return replace(
        base,
        visuals=(*base.visuals, *visuals),
        attachments=(*base.attachments, *attachments),
    )


def _vector_ink(image, plot, x, view_x=X_RANGE):
    """(top, bottom, centre x) of the blue ink in a narrow column at DATA x (logical px)."""
    cx = plot.x + plot.width * (x - view_x[0]) / (view_x[1] - view_x[0])
    x0, x1 = round(cx) - 8, round(cx) + 9
    win = image[:, x0:x1, :3].astype(float)
    mask = (win[:, :, 2] - np.max(win[:, :, :2], axis=2)) > 100
    rows = np.nonzero(mask.any(axis=1))[0]
    if rows.size == 0:
        return None
    # Edge rows carry partial coverage; the ink spans [first row, last row + 1).
    xs = np.nonzero(mask)[1]
    return float(rows[0]), float(rows[-1] + 1), x0 + float(xs.mean()) + 0.5


def _y_at(plot, fraction):
    return plot.y + plot.height * (1.0 - fraction)


@native
def test_native_log_twin_vector_endpoints_follow_the_twin_domain(axes2_shots):
    """Lifted refusal: straight vectors on a log twin, both endpoints through the twin scale.

    Native S1 derives the tail and head in DATA and maps both through the attachment's
    chain; GSP passes the tail and ``head - tail`` unchanged. The endpoints land on the twin
    log oracle (never on a linear twin or on the primary mapping), a head beyond the twin
    range is clipped at the plot edge (PLOT scope), a twin-only domain change moves only the
    twin vectors, a pan moves them by the shared rule, the Matplotlib reference puts them at
    the same plot fractions, and the producer arrays are never modified.
    """
    from gsp.backends import SessionRequest
    from gsp_matplotlib.session import MatplotlibSession

    scene = replace(_log_twin_vector_scene(), canvas_size=CanvasSize.pixel_exact(*SIZE))
    vectors = {v.id: v for v in scene.visuals if v.id.endswith("-vector")}
    sources = {k: (v.positions.copy(), v.vectors.copy()) for k, v in vectors.items()}
    session, renderer, png, plot = _product_render(scene, keep_open=True)
    try:
        axes2_shots("log_twin_vector", png)

        def check(img, twin_range, view_x=X_RANGE, y_range=Y_RANGE, tol=1.0):
            ink = _vector_ink(img, plot, TWIN_VECTOR_X, view_x)
            assert ink is not None
            top, bottom, cx = ink
            assert top == pytest.approx(_y_at(plot, _log_fraction(1000.0, twin_range)), abs=tol)
            assert bottom == pytest.approx(_y_at(plot, _log_fraction(10.0, twin_range)), abs=tol)
            expected_x = plot.x + plot.width * (TWIN_VECTOR_X - view_x[0]) / (view_x[1] - view_x[0])
            assert cx == pytest.approx(expected_x, abs=0.75)
            control = _vector_ink(img, plot, CONTROL_VECTOR_X, view_x)
            assert control is not None
            fy = [(v - y_range[0]) / (y_range[1] - y_range[0]) for v in (7.5, 2.5)]
            assert control[0] == pytest.approx(_y_at(plot, fy[0]), abs=tol)
            assert control[1] == pytest.approx(_y_at(plot, fy[1]), abs=tol)
            return ink, control

        image = _image(png)
        _ink, control_before = check(image, TWIN_RANGE)
        # Not a linear twin: tail 10 on a linear [1, 1e4] would sit on the plot bottom edge.
        assert _ink[1] < _y_at(plot, 0.2)
        # The clipped vector runs from twin 100 (plot middle) up to the plot top, no further.
        clipped = _vector_ink(image, plot, CLIPPED_VECTOR_X)
        assert clipped is not None
        assert clipped[1] == pytest.approx(_y_at(plot, 0.5), abs=1.0)
        assert clipped[0] == pytest.approx(plot.y, abs=1.0)

        # Paired reference: the Matplotlib adapter puts the endpoints at the same fractions.
        with MatplotlibSession(request=SessionRequest()) as reference_session:
            reference = reference_session.render(scene)
            mpl_image = _image(reference_session.capture())
            mpl_plot = reference.layout_snapshot.only_panel().plot_rect_px
        for x in (TWIN_VECTOR_X, CONTROL_VECTOR_X):
            got = _vector_ink(image, plot, x)
            ref = _vector_ink(mpl_image, mpl_plot, x)
            assert got is not None and ref is not None
            for g, r in zip(got[:2], ref[:2]):
                assert (g - plot.y) / plot.height == pytest.approx(
                    (r - mpl_plot.y) / mpl_plot.height, abs=0.005
                )

        # Twin-only domain change: the twin vectors move, the primary control stays put.
        state = renderer.axes2_panels[renderer.panel_id]
        (domain,) = state.domains
        changed = replace(domain, range=(5.0, 5.0e4))
        _axes2._set_twin_domain(
            renderer.dvz, renderer.panel, changed, state.domain_index[domain.id], scale=False
        )
        png2 = bytes(renderer.capture_png_bytes())
        axes2_shots("log_twin_vector_twin_only_change", png2)
        _ink, control_after = check(_image(png2), changed.range)
        assert control_after[:2] == pytest.approx(control_before[:2], abs=0.25)
        _axes2._set_twin_domain(
            renderer.dvz, renderer.panel, domain, state.domain_index[domain.id], scale=False
        )

        # Navigation: pan; the log twin moves by the shared rule and the vectors follow.
        view = scene.views2d[0]
        rect = LogicalPixelRect(plot.x, plot.y, plot.width, plot.height)
        after = pan_view2d(view, rect, 40.0, -30.0)
        renderer.apply_retained_view2d_navigation(after)
        (moved,) = navigate_axis_domains(view, after, scene.axis_domains)
        png3 = bytes(renderer.capture_png_bytes())
        axes2_shots("log_twin_vector_panned", png3)
        check(_image(png3), moved.range, after.x_range, after.y_range)
    finally:
        session.close()
    for key, (positions, displacement) in sources.items():
        assert np.array_equal(vectors[key].positions, positions)
        assert np.array_equal(vectors[key].vectors, displacement)


@native
def test_native_twin_vector_panel_clip_scope_stays_refused_by_name():
    """Only DATA text has a PANEL clip scope in the Datoviz adapter; vectors keep PLOT."""
    from gsp.protocol import ClipScope

    scene = _log_twin_vector_scene()
    attachments = tuple(
        replace(a, clip_scope=ClipScope.PANEL) if a.visual_id == "visual:twin-vector" else a
        for a in scene.attachments
    )
    with pytest.raises(ValueError, match=r"does not support attachment clip scopes \['panel'\]"):
        _product_render(replace(scene, attachments=attachments))
