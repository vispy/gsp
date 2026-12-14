"""Matrix guides (DESIGN-r2) lowered onto Datoviz MAXN ticks and axis mirrors."""

import ctypes
import os
from types import SimpleNamespace

import pytest
from gsp.protocol import AxisDimension, AxisGuide, AxisSide, TickSpec
from gsp_datoviz._axis_scales import (
    MAXN_TICKS_CAPABILITY,
    MAXN_TICKS_MISMATCH,
    MAXN_TICKS_REFUSED,
    MAXN_TICKS_STALE,
    MAXN_TICKS_UNSUPPORTED,
    MIRROR_CAPABILITY,
    MIRROR_UNSUPPORTED,
    MaxnCheck,
    apply_axis_mirror,
    apply_log_tick_policy,
    auto_log_spec,
    maxn_ticks_ready,
    mirror_ready,
    private_axis_capabilities,
    refuse_unrealized_minor_ticks,
    shows_minor_ticks,
    verify_committed_major_ticks,
)
from gsp_datoviz._state import DatovizV04Unsupported

MINUS = "−"
VALUES = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
LABELS = (f"{MINUS}5", "0", "5", "10", "15", "20")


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


class _Mirror(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("parts", ctypes.c_uint32),
    ]


def _dvz(*, maxn=True, mirror=True, status=1, values=VALUES, labels=LABELS, generation=3):
    calls = []

    def state_query(axis, ref):
        state = ctypes.cast(ref, ctypes.POINTER(_State)).contents
        assert state.struct_size == ctypes.sizeof(_State)
        state.status, state.generation, state.count = status, generation, len(values)
        for i, (v, t) in enumerate(zip(values, labels)):
            state.values[i] = v
            state.labels[i].value = t.encode("utf-8")
        return 0

    def set_mirror(axis, ref):
        desc = ctypes.cast(ref, ctypes.POINTER(_Mirror)).contents
        calls.append(("mirror", axis, desc.parts))
        return 0

    ns = SimpleNamespace(
        calls=calls,
        DvzAxisTickPolicy=_Policy,
        dvz_axis_tick_policy=lambda: _Policy(ctypes.sizeof(_Policy), 0, 0.0),
        dvz_axis_scale_desc=lambda: None,
        dvz_panel_set_scale=lambda *a: 0,
        DvzAxisScaleDesc=type("D", (ctypes.Structure,), {"_fields_": [("b", ctypes.c_byte * 40)]}),
        dvz_axis_minor_tick_state=lambda *a: 0,
        dvz_axis_set_minor_ticks=lambda *a: 0,
        DvzAxisMinorTickState=_State,
        DVZ_AXIS_MINOR_LOCATOR_AUTO=1,
        DVZ_AXIS_MINOR_STATUS_OVERFLOW=2,
        DVZ_AXIS_MAJOR_STATUS_OK=1,
    )
    if maxn:
        ns.DvzAxisMajorTickState = _State
        ns.dvz_axis_major_tick_state = state_query
        ns.DVZ_AXIS_MAJOR_LOCATOR_MAXN_INTEGER_V1 = 1
    if mirror:
        ns.dvz_axis_set_mirror = set_mirror
        ns.dvz_axis_mirror_desc = lambda: _Mirror(ctypes.sizeof(_Mirror), 0, 0)
        ns.DVZ_AXIS_MIRROR_MAJOR_MARKS = 1
        ns.DVZ_AXIS_MIRROR_SPINE = 2
    return ns


def _spec(values=VALUES, labels=LABELS):
    return TickSpec.auto_maxn_integer(values, labels)


def _check(spec=None):
    return MaxnCheck("g:x", "panel:a", object(), spec or _spec(), object())


def test_private_capabilities_follow_the_runtime():
    assert private_axis_capabilities(_dvz()) == (MAXN_TICKS_CAPABILITY, MIRROR_CAPABILITY)
    assert private_axis_capabilities(_dvz(maxn=False)) == (MIRROR_CAPABILITY,)
    assert private_axis_capabilities(_dvz(mirror=False)) == (MAXN_TICKS_CAPABILITY,)
    assert not maxn_ticks_ready(None) and not mirror_ready(None)


def test_maxn_policy_is_parameter_free():
    dvz = _dvz()
    spec = _spec()
    assert auto_log_spec(spec) is spec and not shows_minor_ticks(spec)
    policy = dvz.dvz_axis_tick_policy()
    policy.min_pixel_spacing = 45.0  # the provider's theme spacing, undone for MAXN
    policy.target_count = 9
    apply_log_tick_policy(policy, spec, dvz)
    assert policy.major_locator == 1
    assert policy.min_pixel_spacing == 0.0 and policy.target_count == 0
    with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_UNSUPPORTED):
        apply_log_tick_policy(dvz.dvz_axis_tick_policy(), spec, _dvz(maxn=False))


def test_preflight_refuses_what_the_runtime_lacks():
    maxn = AxisGuide("g:x", "v", AxisDimension.X, AxisSide.TOP, tick_spec=_spec())
    mirrored = AxisGuide("g:x", "v", AxisDimension.X, AxisSide.TOP, mirror_tick_marks=True)
    refuse_unrealized_minor_ticks(_dvz(), (maxn, mirrored))
    with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_UNSUPPORTED):
        refuse_unrealized_minor_ticks(_dvz(maxn=False), (maxn,))
    with pytest.raises(DatovizV04Unsupported, match=MIRROR_UNSUPPORTED):
        refuse_unrealized_minor_ticks(_dvz(mirror=False), (mirrored,))


def test_mirror_parts_are_lowered_and_cleared():
    dvz = _dvz()
    for marks, spine, parts in (
        (True, True, 3),
        (True, False, 1),
        (False, True, 2),
        (False, False, 0),
    ):
        guide = AxisGuide(
            "g",
            "v",
            AxisDimension.X,
            AxisSide.TOP,
            mirror_tick_marks=marks,
            mirror_spine_visible=spine,
        )
        apply_axis_mirror(dvz, "axis", guide)
        assert dvz.calls[-1] == ("mirror", "axis", parts)
    plain = AxisGuide("g", "v", AxisDimension.X, AxisSide.TOP)
    apply_axis_mirror(_dvz(mirror=False), "axis", plain)  # nothing to mirror: no call needed
    with pytest.raises(DatovizV04Unsupported, match=MIRROR_UNSUPPORTED):
        apply_axis_mirror(
            _dvz(mirror=False),
            "axis",
            AxisGuide("g", "v", AxisDimension.X, AxisSide.TOP, mirror_tick_marks=True),
        )
    refused = _dvz()
    refused.dvz_axis_set_mirror = lambda axis, ref: 1
    with pytest.raises(Exception, match="refused the mirror"):
        apply_axis_mirror(
            refused,
            "axis",
            AxisGuide("g", "v", AxisDimension.X, AxisSide.TOP, mirror_spine_visible=True),
        )


def test_committed_ticks_gate_every_readback():
    check = _check()
    verify_committed_major_ticks(_dvz(), [check])
    assert check.generation == 3
    for status in (2, 3, 0):  # REFUSED, PENDING, NOT_APPLICABLE
        with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_REFUSED):
            verify_committed_major_ticks(_dvz(status=status), [_check()])
    with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_REFUSED):
        verify_committed_major_ticks(_dvz(generation=0), [_check()])
    mismatches = (
        {"values": VALUES[:-1], "labels": LABELS[:-1]},
        {"values": (-5.0, -0.0, 5.0, 10.0, 15.0, 20.0)},  # bytes, not equality
        {"values": (-5.0, 0.0, 5.0, 10.0, 15.0, 20.000000000000004)},
        {"labels": ("-5",) + LABELS[1:]},  # ASCII hyphen instead of U+2212
    )
    for kwargs in mismatches:
        with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_MISMATCH):
            verify_committed_major_ticks(_dvz(**kwargs), [_check()])
    navigated = _check()
    navigated.navigated = True
    with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_STALE):
        verify_committed_major_ticks(_dvz(), [navigated])


# ------------------------------------------------------------------ native lane


def _native_scene(x_spec, y_spec, *, mirror=True, y_range=(19.5, -0.5)):
    from gsp.protocol import (
        CanvasSize,
        ExplicitPanelLayoutV1,
        NormalizedRenderTargetRect,
        Panel,
        PanelPlacement,
        View2D,
    )
    from gsp.scene import Scene

    view = View2D("view:a", "panel:a", x_range=(-0.5, 19.5), y_range=y_range)
    return Scene(
        "scene:matrix",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        views2d=(view,),
        axis_guides=(
            AxisGuide(
                "g:x",
                view.id,
                AxisDimension.X,
                AxisSide.TOP,
                tick_spec=x_spec,
                mirror_tick_marks=mirror,
                mirror_spine_visible=mirror,
            ),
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
def test_native_matrix_guides_publish_only_the_source_reading():
    import datoviz

    if not (maxn_ticks_ready(datoviz) and mirror_ready(datoviz)):
        pytest.skip("Datoviz runtime predates matrix guides")
    good = _spec()
    with_mirror = _capture(_native_scene(good, good))
    without = _capture(_native_scene(good, good, mirror=False))
    assert with_mirror and without and with_mirror != without
    wrong = _spec(VALUES, ("-5",) + LABELS[1:])
    with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_MISMATCH):
        _capture(_native_scene(wrong, good))
    # A view outside the MAXN domain commits nothing: publication fails closed.
    with pytest.raises(DatovizV04Unsupported, match=MAXN_TICKS_REFUSED):
        _capture(_native_scene(good, _spec((120.0,), ("120",)), y_range=(120.1, 120.0)))
