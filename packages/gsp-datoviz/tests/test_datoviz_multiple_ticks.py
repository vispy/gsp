"""Ticks slice 3a: auto-multiple-v1 ticks and label formats lowered onto Datoviz."""

import ctypes
import os
from types import SimpleNamespace

import pytest
from gsp.protocol import AxisDimension, AxisGuide, AxisSide, TickLabelFormat, TickSpec
from gsp_datoviz._axis_scales import (
    COMMITTED_TICKS_MISMATCH,
    COMMITTED_TICKS_REFUSED,
    COMMITTED_TICKS_STALE,
    LABEL_FORMAT_CAPABILITY,
    MAXN_TICKS_CAPABILITY,
    MINOR_NEAR_MAJOR,
    MIRROR_CAPABILITY,
    MULTIPLE_TICKS_CAPABILITY,
    MULTIPLE_TICKS_UNSUPPORTED,
    MaxnCheck,
    apply_log_tick_policy,
    auto_log_spec,
    committed_spec,
    multiple_ticks_ready,
    private_axis_capabilities,
    refuse_unrealized_minor_ticks,
    shows_minor_ticks,
    verify_committed_major_ticks,
)
from gsp_datoviz._state import DatovizV04Unsupported

MINUS = "\N{MINUS SIGN}"
MAJORS = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
LABELS = ("0", "20", "40", "60", "80", "100")
MINORS = tuple(float(v) for v in range(5, 100, 5) if v % 20)


class _Policy(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("target_count", ctypes.c_uint32),
        ("min_pixel_spacing", ctypes.c_float),
        ("log_numticks", ctypes.c_uint32),
        ("minor_locator", ctypes.c_int),
        ("minor_ndivs", ctypes.c_uint32),
        ("minor_sub_count", ctypes.c_uint32),
        ("minor_subs", ctypes.c_double * 16),
        ("major_locator", ctypes.c_uint32),
        ("label_format", ctypes.c_uint32),
        ("label_decimals", ctypes.c_int32),
        ("label_ascii_minus", ctypes.c_uint32),
        ("label_symbol", ctypes.c_char * 8),
        ("label_xmax", ctypes.c_double),
        ("major_base", ctypes.c_double),
        ("major_offset", ctypes.c_double),
        ("minor_base", ctypes.c_double),
    ]


class _State(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
        ("reason", ctypes.c_uint32),
        ("locator", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("values", ctypes.c_double * 32),
        ("labels", (ctypes.c_char * 32) * 32),
    ]


class _Minor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
        ("resolved", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
        ("requested", ctypes.c_uint32),
        ("capacity", ctypes.c_uint32),
        ("values", ctypes.c_double * 128),
    ]


def _dvz(*, ready=True, status=1, values=MAJORS, labels=LABELS, minors=MINORS, generation=4):
    def state_query(axis, ref):
        state = ctypes.cast(ref, ctypes.POINTER(_State)).contents
        state.status, state.generation, state.count = status, generation, len(values)
        for i, (v, t) in enumerate(zip(values, labels)):
            state.values[i] = v
            state.labels[i].value = t.encode("utf-8")
        return 0

    def minor_query(axis, ref):
        state = ctypes.cast(ref, ctypes.POINTER(_Minor)).contents
        assert state.struct_size == ctypes.sizeof(_Minor)
        state.status, state.resolved, state.count = 0, 1, len(minors)
        for i, v in enumerate(minors):
            state.values[i] = v
        return 0

    ns = SimpleNamespace(
        DvzAxisTickPolicy=_Policy,
        dvz_axis_scale_desc=lambda: None,
        dvz_panel_set_scale=lambda *a: 0,
        DvzAxisScaleDesc=type("D", (ctypes.Structure,), {"_fields_": [("b", ctypes.c_byte * 40)]}),
        dvz_axis_tick_policy=lambda: _Policy(ctypes.sizeof(_Policy), 6, 100.0, 0, 0, 4),
        dvz_axis_minor_tick_state=minor_query,
        dvz_axis_set_minor_ticks=lambda *a: 0,
        DvzAxisMinorTickState=_Minor,
        DvzAxisMajorTickState=_State,
        dvz_axis_major_tick_state=state_query,
        DVZ_AXIS_MINOR_LOCATOR_AUTO=1,
        DVZ_AXIS_MINOR_STATUS_OK=0,
        DVZ_AXIS_MINOR_STATUS_OVERFLOW=1,
        DVZ_AXIS_MAJOR_STATUS_OK=1,
        DVZ_AXIS_MAJOR_LOCATOR_MAXN_INTEGER_V1=1,
    )
    if ready:
        ns.DVZ_AXIS_MAJOR_LOCATOR_MULTIPLE_V1 = 2
        ns.DVZ_AXIS_MINOR_LOCATOR_MULTIPLE = 2
        ns.DVZ_AXIS_LABEL_FORMAT_FIXED_V1 = 1
        ns.DVZ_AXIS_LABEL_FORMAT_PERCENT_V1 = 2
    return ns


def _spec(**kw):
    args = dict(
        base=20.0,
        offset=0.0,
        label_format=TickLabelFormat.fixed(0),
        source_values=MAJORS,
        source_labels=LABELS,
        minor_base=5.0,
        source_minor_values=MINORS,
    )
    args.update(kw)
    return TickSpec.auto_multiple(**args)


def _view(x_range=(0.0, 100.0), y_range=(0.0, 0.35)):
    return SimpleNamespace(x_range=x_range, y_range=y_range)


def _check(spec=None, axis_name="x", view=None):
    return MaxnCheck("g:x", "panel:a", object(), spec or _spec(), view or _view(), axis_name)


def test_capabilities_follow_the_runtime():
    assert multiple_ticks_ready(_dvz())
    assert not multiple_ticks_ready(_dvz(ready=False)) and not multiple_ticks_ready(None)
    caps = private_axis_capabilities(_dvz())
    assert MULTIPLE_TICKS_CAPABILITY in caps and LABEL_FORMAT_CAPABILITY in caps
    assert MAXN_TICKS_CAPABILITY in caps and MIRROR_CAPABILITY not in caps


def test_policy_lowering():
    dvz = _dvz()
    spec = _spec(offset=-1.25)
    assert auto_log_spec(spec) is spec and shows_minor_ticks(spec) and committed_spec(spec)
    policy = dvz.dvz_axis_tick_policy()
    policy.min_pixel_spacing = 45.0
    apply_log_tick_policy(policy, spec, dvz)
    assert (policy.major_locator, policy.major_base, policy.major_offset) == (2, 20.0, -1.25)
    assert (policy.minor_locator, policy.minor_base) == (2, 5.0)
    assert (policy.label_format, policy.label_decimals, policy.label_ascii_minus) == (1, 0, 0)
    assert policy.min_pixel_spacing == 100.0  # theme spacing undone (defaults)
    pct = TickSpec(label_format=TickLabelFormat.percent(1.0, None, "%", ascii_minus=True))
    assert auto_log_spec(pct) is pct and not shows_minor_ticks(pct) and committed_spec(pct)
    policy = dvz.dvz_axis_tick_policy()
    policy.min_pixel_spacing = 45.0
    apply_log_tick_policy(policy, pct, dvz)
    assert policy.major_locator == 0 and policy.min_pixel_spacing == 45.0  # NICE keeps theme
    assert (policy.label_format, policy.label_decimals, policy.label_xmax) == (2, -1, 1.0)
    assert policy.label_symbol == b"%" and policy.label_ascii_minus == 1
    assert not committed_spec(TickSpec()) and not committed_spec(None)
    with pytest.raises(DatovizV04Unsupported, match=MULTIPLE_TICKS_UNSUPPORTED):
        apply_log_tick_policy(dvz.dvz_axis_tick_policy(), spec, _dvz(ready=False))


def test_preflight_refuses_what_the_runtime_lacks():
    guide = AxisGuide("g:x", "v", AxisDimension.X, AxisSide.BOTTOM, tick_spec=_spec())
    refuse_unrealized_minor_ticks(_dvz(), (guide,))
    with pytest.raises(DatovizV04Unsupported, match=MULTIPLE_TICKS_UNSUPPORTED):
        refuse_unrealized_minor_ticks(_dvz(ready=False), (guide,))


def test_committed_state_gates_every_readback():
    check = _check()
    verify_committed_major_ticks(_dvz(), [check])
    assert check.generation == 4
    for status in (2, 3, 0):
        with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_REFUSED):
            verify_committed_major_ticks(_dvz(status=status), [_check()])
    for kwargs in (
        {"values": MAJORS[:-1], "labels": LABELS[:-1]},
        {"values": (-0.0,) + MAJORS[1:]},  # bytes, not equality
        {"labels": ("0.0",) + LABELS[1:]},
        {"minors": MINORS[:-1]},
        {"minors": (5.000000000000001,) + MINORS[1:]},
    ):
        with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_MISMATCH):
            verify_committed_major_ticks(_dvz(**kwargs), [_check()])
    navigated = _check()
    navigated.navigated = True
    with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_STALE):
        verify_committed_major_ticks(_dvz(), [navigated])


def test_formatted_automatic_labels_follow_the_reference_rule():
    values = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30000000000000004, 0.35000000000000003)
    fmt = TickLabelFormat.percent(1.0)
    good = tuple(fmt.format(v, 0.0, 0.35) for v in values)
    assert good[1] == "5.0%" and good[6] == "30.0%"  # span 35%: one decimal
    spec = TickSpec(label_format=fmt)
    verify_committed_major_ticks(_dvz(values=values, labels=good), [_check(spec, "y")])
    bad = ("0%",) + good[1:]  # wrong decimals for the view
    with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_MISMATCH):
        verify_committed_major_ticks(_dvz(values=values, labels=bad), [_check(spec, "y")])


def test_minor_within_twice_the_tolerance_of_a_major_is_refused():
    # Matplotlib keeps 0.99985*k (1.5e-4 from k > tol 1e-4), within 2 * tol: ambiguous.
    majors = tuple(float(v) for v in range(11))
    labels = tuple(str(int(v)) for v in majors)
    minors = (0.99985, 1.9997000000000003)
    spec = _spec(
        base=1.0,
        source_values=majors,
        source_labels=labels,
        minor_base=0.99985,
        source_minor_values=minors,
    )
    dvz = _dvz(values=majors, labels=labels, minors=minors)
    with pytest.raises(DatovizV04Unsupported, match=MINOR_NEAR_MAJOR):
        verify_committed_major_ticks(dvz, [_check(spec, view=_view(x_range=(0.0, 10.0)))])


# ------------------------------------------------------------------ native lane


def _native_scene(x_spec, y_spec, *, x_range=(0.0, 100.0), y_range=(0.0, 0.35)):
    from gsp.protocol import (
        CanvasSize,
        ExplicitPanelLayoutV1,
        NormalizedRenderTargetRect,
        Panel,
        PanelPlacement,
        View2D,
    )
    from gsp.scene import Scene

    view = View2D("view:a", "panel:a", x_range=x_range, y_range=y_range)
    return Scene(
        "scene:multiple",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        views2d=(view,),
        axis_guides=(
            AxisGuide("g:x", view.id, AxisDimension.X, AxisSide.BOTTOM, tick_spec=x_spec),
            AxisGuide("g:y", view.id, AxisDimension.Y, AxisSide.LEFT, tick_spec=y_spec),
        ),
        canvas_size=CanvasSize.pixel_exact(400, 400),
    )


def _capture(scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    try:
        return session.render(scene).capture_png_bytes()
    finally:
        session.close()


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)
def test_native_multiple_and_percent_publish_only_the_source_reading():
    import datoviz

    if not multiple_ticks_ready(datoviz):
        pytest.skip("Datoviz runtime predates ticks slice 3a")
    pct = TickSpec(label_format=TickLabelFormat.percent(1.0))
    png = _capture(_native_scene(_spec(), pct))
    assert png
    plain = _capture(_native_scene(TickSpec(), TickSpec()))
    assert plain != png
    wrong = _spec(source_labels=("0",) + LABELS[1:-1] + ("100.0",))
    with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_MISMATCH):
        _capture(_native_scene(wrong, pct))
    shifted = _spec(source_minor_values=MINORS[1:])
    with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_MISMATCH):
        _capture(_native_scene(shifted, pct))
    # Over the committed capacity: the native axis refuses and publication fails closed.
    many = _spec(base=1.0, source_values=MAJORS, minor_base=None, source_minor_values=())
    with pytest.raises(DatovizV04Unsupported, match=COMMITTED_TICKS_REFUSED):
        _capture(_native_scene(many, pct))
