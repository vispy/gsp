"""ARCH-POLAR-1 P6: Datoviz lowering of PolarAxisGuide records and projected queries.

``guide.polar.v1`` is advertised only together with a qualified ``transform.polar.v1``. The
audited native pin (``d0d136fdc``, native polar audit PA1/PA2/PA3 and XF1 open) advertises
neither, so polar guide scenes are refused by name there.

GPU-free tests drive the lowering with the runtime's own ctypes records (``DvzAxisStyle``,
``DvzAxisTickPolicy``, ``DvzAxisTicks``, built by the native factories) and record the polar
axes calls. Native tests (``GSP_NATIVE_XFORM_QUALIFICATION=1``, one shared GPU lock) need a
runtime that itself advertises ``guide.polar.v1``; no capability is granted, and in that lane an
unqualified runtime fails instead of skipping.
"""

from __future__ import annotations

import ctypes
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    GUIDE_POLAR_CAPABILITY,
    TRANSFORM_QUERY_PAYLOAD_KIND,
    InverseStatus,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryPayload,
    QueryRequest,
    QueryResult,
    QueryScope,
    QueryStatus,
    StrokeDash,
    TickSpec,
    TickSpecKind,
    VisualFamily,
)
from gsp_datoviz import _polar_guides, _xform
from gsp_datoviz._state import DatovizV04Unsupported

import conformance.polar_support as ps

NATIVE = os.environ.get("GSP_NATIVE_XFORM_QUALIFICATION") == "1"
THEME, PX = 4.0 / 3.0, 1.0


def _datoviz_with_polar_axes():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_panel_polar_axes"):
        pytest.skip("installed Datoviz predates the native polar axes")
    return datoviz


# ---------------------------------------------------------------------------------------------
# GPU-free: probe and advertisement
# ---------------------------------------------------------------------------------------------


def test_polar_pin_is_probed_but_guide_polar_waits_for_a_qualified_transform():
    datoviz = _datoviz_with_polar_axes()
    if not _xform.datoviz_xform_diagnostics(datoviz):
        pytest.skip("installed Datoviz is qualified")
    diagnostics = _polar_guides.datoviz_polar_guide_diagnostics(datoviz)
    assert diagnostics[0] == "datoviz_polar_guide_needs_transform.polar.v1"
    assert any("PA2" in item for item in diagnostics[1:])
    assert _polar_guides.datoviz_polar_guide_capabilities(datoviz) == ()
    # The polar axes ABI itself matches the probe (sizes, style prefix and fields).
    for record, size in _polar_guides.NATIVE_POLAR_GUIDE_RECORD_SIZES:
        sizes = size if isinstance(size, tuple) else (size,)
        assert ctypes.sizeof(getattr(datoviz, record)) in sizes
    assert _polar_guides._style_prefix_gaps(datoviz) == []
    for record, names in _polar_guides.NATIVE_POLAR_GUIDE_RECORD_FIELDS:
        assert set(names) <= {f[0] for f in getattr(datoviz, record)._fields_}


def _record(size: int, names: tuple[str, ...] = ()) -> type:
    fields = [(name, ctypes.c_uint32) for name in names]
    fields.append(("_pad", ctypes.c_ubyte * (size - 4 * len(names))))
    return type("R", (ctypes.Structure,), {"_fields_": fields})


def _fake_probe_dvz(*, drop=None, sizes=None, fields=True) -> SimpleNamespace:
    names: dict[str, object] = {n: (lambda *a: 0) for n in _polar_guides.NATIVE_POLAR_GUIDE_SYMBOLS}
    names.update({n: i for i, n in enumerate(_polar_guides.NATIVE_POLAR_GUIDE_CONSTANTS)})
    record_fields = dict(_polar_guides.NATIVE_POLAR_GUIDE_RECORD_FIELDS) if fields else {}
    for record, size in (
        *_polar_guides.NATIVE_POLAR_GUIDE_RECORD_SIZES,
        _polar_guides.NATIVE_POLAR_GUIDE_STYLE_PREFIX,
    ):
        size = size[-1] if isinstance(size, tuple) else size
        names[record] = _record((sizes or {}).get(record, size), record_fields.get(record, ()))
    if drop:
        names.pop(drop)
    return SimpleNamespace(**names)


def test_tick_policy_size_is_versioned(monkeypatch):
    monkeypatch.setattr(_xform, "datoviz_xform_diagnostics", lambda dvz: ())
    # Matrix guides (DESIGN-r2) append major_locator, ticks slice 3a the label format and
    # MultipleLocator fields: V3 (168), V4 (176) and V5 (224) all qualify.
    for size in (168, 176, 224):
        dvz = _fake_probe_dvz(sizes={"DvzAxisTickPolicy": size})
        assert not any(
            "DvzAxisTickPolicy" in item
            for item in _polar_guides.datoviz_polar_guide_diagnostics(dvz)
        )
    other = _polar_guides.datoviz_polar_guide_diagnostics(
        _fake_probe_dvz(sizes={"DvzAxisTickPolicy": 160})
    )
    assert "datoviz_polar_guide_record_size:DvzAxisTickPolicy=160!=168|176|224" in other


def test_probe_needs_transform_symbols_sizes_and_fields(monkeypatch):
    # Without a qualified transform nothing is advertised, whatever the polar axes ABI.
    assert _polar_guides.datoviz_polar_guide_capabilities(_fake_probe_dvz()) == ()
    monkeypatch.setattr(_xform, "datoviz_xform_diagnostics", lambda dvz: ())
    # Symbols, sizes and fields alone advertise nothing: the fake runtime cannot behave.
    assert _polar_guides.datoviz_polar_guide_capabilities(_fake_probe_dvz()) == ()
    unqualified = _polar_guides.datoviz_polar_guide_diagnostics(_fake_probe_dvz())
    assert unqualified and unqualified[0].startswith("datoviz_polar_guide_unqualified:")
    monkeypatch.setattr(_polar_guides, "_behaviour_gaps", lambda dvz: [])
    assert _polar_guides.datoviz_polar_guide_capabilities(_fake_probe_dvz()) == (
        GUIDE_POLAR_CAPABILITY,
    )
    old = _polar_guides.datoviz_polar_guide_diagnostics(
        _fake_probe_dvz(drop="dvz_polar_axes_state")
    )
    assert old == ("datoviz_polar_guide_api_missing:dvz_polar_axes_state",)
    size = _polar_guides.datoviz_polar_guide_diagnostics(
        _fake_probe_dvz(sizes={"DvzPolarAxesState": 40})
    )
    assert "DvzPolarAxesState=40!=48" in size[0]
    absent = _polar_guides.datoviz_polar_guide_diagnostics(_fake_probe_dvz(fields=False))
    assert any("DvzPolarAxesState:struct_size" in item for item in absent)


def test_probe_accepts_an_appended_style_version_but_not_a_shorter_one(monkeypatch):
    # DvzAxisStyle is versioned by struct_size: a longer record with the written fields inside
    # the first 416 bytes is the same ABI (ARCH-AXES-2 appended 96 bytes); a shorter one is not.
    monkeypatch.setattr(_xform, "datoviz_xform_diagnostics", lambda dvz: ())
    monkeypatch.setattr(_polar_guides, "_behaviour_gaps", lambda dvz: [])
    longer = _fake_probe_dvz(sizes={"DvzAxisStyle": 512})
    assert _polar_guides.datoviz_polar_guide_diagnostics(longer) == ()
    shorter = _polar_guides.datoviz_polar_guide_diagnostics(
        _fake_probe_dvz(sizes={"DvzAxisStyle": 400})
    )
    assert shorter == ("datoviz_polar_guide_record_size:DvzAxisStyle=400<416",)
    names = dict(_polar_guides.NATIVE_POLAR_GUIDE_RECORD_FIELDS)["DvzAxisStyle"]
    moved = type(
        "R",
        (ctypes.Structure,),
        {"_fields_": [("_head", ctypes.c_ubyte * 416), *((n, ctypes.c_uint32) for n in names)]},
    )
    fake = _fake_probe_dvz()
    fake.DvzAxisStyle = moved
    outside = _polar_guides.datoviz_polar_guide_diagnostics(fake)
    assert outside[0].startswith("datoviz_polar_guide_record_prefix:DvzAxisStyle:tick_size_px")


def test_behaviour_gate_runs_cpu_only_and_silences_the_cartesian_refusal_log(capfd):
    datoviz = _datoviz_with_polar_axes()
    gaps = _polar_guides._behaviour_gaps(datoviz)
    captured = capfd.readouterr()
    assert "POLAR coordinate projection" not in captured.err
    assert all(item.startswith("datoviz_polar_guide_unqualified:") for item in gaps)
    if not _xform.datoviz_xform_diagnostics(datoviz):
        assert gaps == []


def test_capability_snapshot_advertises_guide_polar_only_when_qualified():
    from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

    bare = gsp_capability_snapshot_from_datoviz(None, dvz=None)
    assert bare.layout_capability.view2d_projected_guides == ()
    assert bare.metadata["datoviz_polar_guide_diagnostics"]
    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    expected = _polar_guides.datoviz_polar_guide_capabilities(datoviz)
    assert caps.layout_capability.view2d_projected_guides == expected
    if expected:
        assert caps.layout_capability.view2d_transforms
    else:
        assert caps.metadata["datoviz_polar_guide_diagnostics"]


def test_missing_guide_capability_is_refused_by_name_and_reason():
    with pytest.raises(DatovizV04Unsupported) as error:
        _polar_guides.refuse_unrealized_polar_guides(
            ps.guide_scene(), (), _fake_probe_dvz(drop="dvz_panel_polar_axes")
        )
    message = str(error.value)
    assert message.startswith("GSP_POLAR_GUIDE_UNSUPPORTED: backend lacks guide.polar.v1")
    assert "datoviz_polar_guide" in message
    # A scene without a polar guide needs nothing.
    _polar_guides.refuse_unrealized_polar_guides(
        ps.guide_scene().__class__(
            **{
                **{f: getattr(ps.guide_scene(), f) for f in ps.guide_scene().__dataclass_fields__},
                "polar_axis_guides": (),
            }
        ),
        (),
        None,
    )


def test_session_on_the_polar_pin_refuses_a_guide_scene_before_resources():
    datoviz = _datoviz_with_polar_axes()
    if _polar_guides.datoviz_polar_guide_capabilities(datoviz):
        pytest.skip("installed Datoviz is qualified")
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(DatovizV04Unsupported, match="UNSUPPORTED"):
            session.render(ps.guide_scene())
        assert session._renderers == []


# ---------------------------------------------------------------------------------------------
# GPU-free: lowering with the runtime's records and recorded polar axes calls
# ---------------------------------------------------------------------------------------------


class _Recorder:
    """Real ``DvzAxis*`` records and factories; polar axes calls are recorded."""

    def __init__(self, datoviz, *, null_axes=False):
        self._dvz = datoviz
        self.calls: list[tuple] = []
        self.null_axes = null_axes
        self.axes = ctypes.c_void_p(0x1234)

    def __getattr__(self, name):
        if name.startswith("dvz_polar_axes_") or name == "dvz_panel_polar_axes":

            def call(*args):
                self.calls.append((name, *args))
                if name == "dvz_panel_polar_axes":
                    return None if self.null_axes else self.axes
                return 0

            return call
        return getattr(self._dvz, name)

    def named(self, name):
        return [call[1:] for call in self.calls if call[0] == name]


def test_lowering_maps_every_guide_field(monkeypatch):
    datoviz = _datoviz_with_polar_axes()
    dvz = _Recorder(datoviz)
    guide = ps.guide(
        theta_ticks=TickSpec(target_count=5),
        r_ticks=TickSpec(
            kind=TickSpecKind.EXPLICIT, explicit_values=(3.0, 6.0), explicit_labels=("a", "b")
        ),
        rlabel_position_rad=math.radians(40.0),
        r_grid_visible=False,
        style=ps.STYLE,
    )
    axes = _polar_guides.apply_polar_guide(
        dvz, "panel", ps.full_view(), guide, theme_scale=THEME, px_scale=2.0
    )
    assert axes is dvz.axes
    x, y = datoviz.DVZ_DIM_X, datoviz.DVZ_DIM_Y
    policies = {call[1]: call[2]._obj for call in dvz.named("dvz_polar_axes_set_tick_policy")}
    assert policies[x].target_count == 5
    assert policies[x].min_pixel_spacing == pytest.approx(100.0 * 0.75 * THEME)
    ticks = dict((call[1], call[2]) for call in dvz.named("dvz_polar_axes_set_ticks"))
    assert ticks[x] is None  # automatic angle ticks: the native generator
    record = ticks[y]._obj
    assert record.count == 2
    assert [record.values[i] for i in range(2)] == [3.0, 6.0]
    assert [record.labels[i] for i in range(2)] == [b"a", b"b"]
    assert dict((c[1], c[2]) for c in dvz.named("dvz_polar_axes_set_grid")) == {x: True, y: False}
    styles = {call[1]: call[2]._obj for call in dvz.named("dvz_polar_axes_set_style")}
    for dim, style in styles.items():
        assert style.tick_size_px == pytest.approx(16.0 * 2.0)
        assert style.tick_gap_px == pytest.approx(8.0 * 2.0)
        assert style.grid_width == pytest.approx(2.0 * 2.0)
        assert tuple(style.grid_color) == (26, 153, 51, 254)
        assert not style.show_major_ticks and style.show_tick_labels
        assert style.show_spine is (dim == x)
    assert styles[x].spine_width == pytest.approx(3.0 * 2.0)
    assert tuple(styles[x].spine_color) == (153, 26, 128, 255)
    assert dvz.named("dvz_polar_axes_set_rlabel_angle") == [(axes, math.radians(40.0))]
    assert dvz.named("dvz_polar_axes_set_navigation") == [(axes, 0)]
    assert dvz.named("dvz_polar_axes_set_visible") == [(axes, True)]


def test_default_style_is_matplotlib_polar_and_none_ticks_are_empty():
    datoviz = _datoviz_with_polar_axes()
    dvz = _Recorder(datoviz)
    guide = ps.guide(theta_ticks=TickSpec(kind=TickSpecKind.NONE))
    _polar_guides.apply_polar_guide(
        dvz, "panel", ps.full_view(), guide, theme_scale=THEME, px_scale=PX
    )
    styles = {call[1]: call[2]._obj for call in dvz.named("dvz_polar_axes_set_style")}
    style = styles[datoviz.DVZ_DIM_X]
    assert style.tick_size_px == pytest.approx(10.0 * THEME)
    assert style.tick_gap_px == pytest.approx(3.5 * THEME)
    assert style.grid_width == pytest.approx(0.8 * THEME)
    assert style.spine_width == pytest.approx(0.8 * THEME)
    assert tuple(style.grid_color) == (176, 176, 176, 254)
    assert tuple(style.spine_color) == (0, 0, 0, 255)
    assert tuple(style.major_tick_color) == (0, 0, 0, 255)
    ticks = dict((call[1], call[2]) for call in dvz.named("dvz_polar_axes_set_ticks"))
    assert ticks[datoviz.DVZ_DIM_X]._obj.count == 0
    assert ticks[datoviz.DVZ_DIM_Y] is None


def test_grid_dash_uses_the_shared_gpu_dash_and_zero_spine_hides_it():
    datoviz = _datoviz_with_polar_axes()
    style = _polar_guides.polar_axis_style(
        datoviz,
        replace_style(grid_dash=StrokeDash((6.0, 4.0)), spine_width_px=0.0),
        angle=True,
        theme_scale=THEME,
        px_scale=PX,
    )
    assert not style.show_spine
    dash = style.grid_dash
    assert int(dash.count) == 2
    assert [float(dash.pattern_px[i]) for i in range(2)] == [6.0, 4.0]


def replace_style(**fields):
    from dataclasses import replace

    return replace(ps.STYLE, **fields)


def test_log_radius_ticks_map_numticks():
    datoviz = _datoviz_with_polar_axes()
    dvz = _Recorder(datoviz)
    guide = ps.guide(r_ticks=TickSpec.auto_log(numticks=4, minor_visible=False))
    _polar_guides.apply_polar_guide(
        dvz, "panel", ps.log_view(), guide, theme_scale=THEME, px_scale=PX
    )
    policies = {call[1]: call[2]._obj for call in dvz.named("dvz_polar_axes_set_tick_policy")}
    assert policies[datoviz.DVZ_DIM_Y].log_numticks == 4


def test_refused_polar_axes_are_a_named_refusal():
    datoviz = _datoviz_with_polar_axes()
    with pytest.raises(DatovizV04Unsupported, match="GSP_POLAR_GUIDE_UNSUPPORTED"):
        _polar_guides.apply_polar_guide(
            _Recorder(datoviz, null_axes=True),
            "panel",
            ps.full_view(),
            ps.guide(),
            theme_scale=THEME,
            px_scale=PX,
        )


def _fake_renderer(dvz):
    return SimpleNamespace(
        dvz=dvz,
        panel="panel",
        _native_theme_scale=lambda: THEME,
        _canvas_px_scale=lambda: PX,
    )


def test_lifecycle_hides_keeps_settings_and_reapplies():
    datoviz = _datoviz_with_polar_axes()
    dvz = _Recorder(datoviz)
    renderer = _fake_renderer(dvz)
    scene = ps.guide_scene()
    without = scene.__class__(
        **{**{f: getattr(scene, f) for f in scene.__dataclass_fields__}, "polar_axis_guides": ()}
    )
    # No guide and no axes yet: the native polar axes are never created.
    _polar_guides.configure_polar_guide_panel(renderer, without, "panel:main")
    assert dvz.calls == []
    _polar_guides.configure_polar_guide_panel(renderer, scene, "panel:main")
    assert len(dvz.named("dvz_panel_polar_axes")) == 1
    _polar_guides.configure_polar_guide_panel(renderer, without, "panel:main")
    assert dvz.named("dvz_polar_axes_set_visible")[-1] == (dvz.axes, False)
    changed = scene.__class__(
        **{
            **{f: getattr(scene, f) for f in scene.__dataclass_fields__},
            "polar_axis_guides": (ps.explicit_guide(),),
        }
    )
    _polar_guides.configure_polar_guide_panel(renderer, changed, "panel:main")
    assert len(dvz.named("dvz_panel_polar_axes")) == 1  # reapplied on the same axes
    assert dvz.named("dvz_polar_axes_set_visible")[-1] == (dvz.axes, True)
    assert dvz.named("dvz_polar_axes_set_rlabel_angle")[-1] == (dvz.axes, math.radians(45.0))


def test_state_diagnostics_are_named_and_never_failures():
    estimated = SimpleNamespace(status=0, flags=_polar_guides.POLAR_AXES_STATE_TEXT_ESTIMATED)
    (text,) = _polar_guides.polar_state_diagnostic("view:polar", estimated)
    assert text.startswith("GSP_POLAR_GUIDE_TEXT_ESTIMATED")
    (undrawn,) = _polar_guides.polar_state_diagnostic(
        "view:polar", SimpleNamespace(status=2, flags=0)
    )
    assert undrawn.startswith("GSP_POLAR_GUIDE_UNSUPPORTED") and "status 2" in undrawn
    assert (
        _polar_guides.polar_state_diagnostic("view:polar", SimpleNamespace(status=0, flags=0)) == ()
    )


def test_state_readback_is_a_no_op_without_guides():
    scene = ps.guide_scene()
    without = scene.__class__(
        **{**{f: getattr(scene, f) for f in scene.__dataclass_fields__}, "polar_axis_guides": ()}
    )
    assert _polar_guides.polar_guide_diagnostics(object(), without) == ()


# ---------------------------------------------------------------------------------------------
# GPU-free: projected queries
# ---------------------------------------------------------------------------------------------


class _QueryDvz:
    DVZ_PANEL_COORD_FIGURE_PX = 0
    DVZ_PANEL_COORD_PANEL_PX = 1
    DVZ_PANEL_COORD_DATA = 4

    def __init__(self, readout, *, pixel=(200.0, 120.0)):
        self.readout = readout
        self.pixel = pixel

    def dvz_panel_position_to_data(self, panel, space, src, out):
        assert space == self.DVZ_PANEL_COORD_PANEL_PX
        out[0], out[1] = self.readout
        return True

    def dvz_panel_transform_point(self, panel, src, dst, xy, out):
        out[0], out[1] = self.pixel if dst == self.DVZ_PANEL_COORD_PANEL_PX else (xy[0], xy[1])
        return True


def _query_renderer(readout, hit=True):
    calls = []

    def query_panel(request):
        calls.append(request)
        if not hit:
            return QueryResult(request.id, QueryStatus.MISS, False, request.coordinate)
        return QueryResult(
            request.id,
            QueryStatus.HIT,
            True,
            request.coordinate,
            visual_id="visual:markers",
            visual_family=VisualFamily.POINT,
            item_id=1,
            visual_coordinate=(math.pi / 2.0, 6.0),
        )

    renderer = SimpleNamespace(
        dvz=_QueryDvz(readout),
        panel="panel",
        activate_panel=lambda pid: None,
        query_panel=query_panel,
    )
    return renderer, calls


def _request(**fields):
    base = dict(
        id="query:polar",
        panel_id="panel:main",
        coordinate=(200.0, 120.0),
        coordinate_space=QueryCoordinateSpace.PANEL,
        requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE),
    )
    base.update(fields)
    return QueryRequest(**base)


def test_projected_query_fills_the_exact_native_readout(monkeypatch):
    from gsp.protocol import LogicalPixelRect
    from gsp_datoviz import _fixed_aspect

    monkeypatch.setattr(
        _fixed_aspect, "native_plot_rect", lambda dvz, panel: LogicalPixelRect(40, 40, 400, 400)
    )
    scene = ps.query_scene(image=False)
    view = scene.views2d[0]
    renderer, calls = _query_renderer((math.pi / 2.0, 5.97))
    result = _polar_guides.query_projected_panel(renderer, scene, view, _request())
    assert result.status is QueryStatus.HIT and result.item_id == 1
    assert result.data_coordinate == (math.pi / 2.0, 5.97)
    assert result.extension_payload_kind == TRANSFORM_QUERY_PAYLOAD_KIND
    assert result.extension_payload.inverse_status is InverseStatus.EXACT
    assert result.extension_payload.data_coord == (math.pi / 2.0, 5.97)
    # The native item query asks for identity only, in panel pixels.
    assert calls[0].requested_payload == (QueryPayload.IDENTITY,)
    assert calls[0].coordinate_space is QueryCoordinateSpace.PANEL
    data = _polar_guides.query_projected_panel(
        renderer,
        scene,
        view,
        _request(coordinate=(1.5, 6.0), coordinate_space=QueryCoordinateSpace.DATA),
    )
    assert data.status is QueryStatus.HIT
    assert calls[1].coordinate == (200.0, 120.0)
    assert data.panel_coordinate == (1.5, 6.0)


def test_projected_query_misses_outside_the_region_without_a_native_query():
    scene = ps.query_scene(image=False)
    view = scene.views2d[0]
    for readout in ((1.0, 0.5), (1.0, 10.5)):  # the hole and beyond the spine
        renderer, calls = _query_renderer(readout)
        result = _polar_guides.query_projected_panel(renderer, scene, view, _request())
        assert result.status is QueryStatus.MISS and calls == []


def test_projected_query_refuses_guides_and_unreported_payloads_by_name():
    scene = ps.query_scene(image=False)
    view = scene.views2d[0]
    renderer, _ = _query_renderer((1.0, 5.0))
    for request in (
        _request(scope=QueryScope.GUIDES),
        _request(scope=QueryScope.ALL_RENDERED),
        _request(requested_payload=(QueryPayload.IDENTITY, QueryPayload.COLOR)),
        _request(hit_policy=QueryHitPolicy.ALL),
    ):
        result = _polar_guides.query_projected_panel(renderer, scene, view, request)
        assert result.status is QueryStatus.UNSUPPORTED
        assert result.diagnostic.startswith("GSP_POLAR_QUERY_UNSUPPORTED")
    # The hit policy is refused before the read-out, so a miss does not hide it.
    renderer, calls = _query_renderer((1.0, 0.5))
    result = _polar_guides.query_projected_panel(
        renderer, scene, view, _request(hit_policy=QueryHitPolicy.ALL)
    )
    assert result.status is QueryStatus.UNSUPPORTED and calls == []


# ---------------------------------------------------------------------------------------------
# Native (GPU lane): only on a runtime that itself advertises guide.polar.v1
# ---------------------------------------------------------------------------------------------


def _qualified_runtime():
    if not NATIVE:
        pytest.skip("native Datoviz capture runs in the GPU qualification lane")
    datoviz = _datoviz_with_polar_axes()
    reasons = _polar_guides.datoviz_polar_guide_diagnostics(datoviz)
    if reasons:
        pytest.fail(f"runtime does not advertise guide.polar.v1: {'; '.join(reasons)}")
    return datoviz


@pytest.mark.parametrize(
    "name",
    ["full", "sector", "log", "negative_origin", "explicit", "styled"],
)
def test_native_guide_variants_draw_without_frame_failure(name):
    _qualified_runtime()
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    scene = {
        "full": lambda: ps.guide_scene(),
        "sector": lambda: ps.guide_scene(ps.sector_guide_view()),
        "log": lambda: ps.guide_scene(ps.log_view(), ps.log_guide()),
        "negative_origin": lambda: ps.guide_scene(ps.negative_origin_view()),
        "explicit": lambda: ps.guide_scene(polar_guide=ps.explicit_guide()),
        "styled": lambda: ps.guide_scene(polar_guide=ps.styled_guide()),
    }[name]()
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        png = bytes(session.capture())
        state = renderer.dvz.DvzPolarAxesState()
        state.struct_size = ctypes.sizeof(state)
        axes = renderer._gsp_polar_axes["panel:main"]
        assert renderer.dvz.dvz_polar_axes_state(axes, ctypes.byref(state))
        assert int(state.status) == 0
        assert int(state.theta_tick_count) > 0 or name == "explicit"
    root = os.environ.get("GSP_POLAR_SHOTS_DIR")
    if root:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, f"native_{name}.png"), "wb") as handle:
            handle.write(png)


def test_native_query_reports_the_exact_theta_r():
    _qualified_runtime()
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    scene = ps.query_scene(image=False)
    with DatovizSession(request=SessionRequest()) as session:
        session.render(scene)
        session.capture()
        result = session.query(
            _request(coordinate=(math.pi / 2.0, 6.0), coordinate_space=QueryCoordinateSpace.DATA)
        )
    assert result.status is QueryStatus.HIT
    assert result.data_coordinate == pytest.approx((math.pi / 2.0, 6.0), rel=1e-9)
    assert result.extension_payload.inverse_status is InverseStatus.EXACT
    assert np.isfinite(result.extension_payload.plot_ndc).all()


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("kind", ["full", "sector"])
def test_native_title_clears_the_top_angle_label(kind, scale):
    # The native title sits its gap above the polar top band (angle labels and spine), so no
    # guide ink is drawn inside the title ink at either device scale.
    _qualified_runtime()
    import io

    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    scene = ps.titled_scene(kind, device_scale=scale)
    with DatovizSession(request=SessionRequest()) as session:
        session.render(scene)
        png = bytes(session.capture())
    image = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    ink = ps.title_ink_collisions(image)
    assert ink["guide_ink_inside"] == 0
    assert ink["gap_px"] >= 2.0 * scale
    assert ink["title_box"][1] > 0
    root = os.environ.get("GSP_POLAR_SHOTS_DIR")
    if root:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, f"native_title_{kind}_x{scale:g}.png"), "wb") as handle:
            handle.write(png)
