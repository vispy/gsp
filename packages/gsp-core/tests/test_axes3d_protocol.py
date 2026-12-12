"""ARCH-3D-1 stage 3D-5: DataBox3D, Axes3DGuide, serialization, capabilities and the rule."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
from gsp.protocol import (
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    Axes3DDiagnosticCode,
    Axes3DError,
    Axes3DGuide,
    Axes3DGuideStyle,
    Axis3DSpec,
    Camera3D,
    DataBox3D,
    DataBox3DError,
    FarSideRule,
    GuideQueryPolicy,
    MinorTickKind,
    MinorTickSpec,
    Orbit3DPayload,
    Pan3DPayload,
    PerspectiveProjection3D,
    TickSpec,
    TickSpecKind,
    View2D,
    View3D,
    axes3d_required_capabilities,
    data_box3d_float32_offset_ratio,
    negotiate_axes3d_capabilities,
    orbit_view3d,
    pan_view3d,
    project_view3d_data_point,
    resolve_axes3d_axis_ticks,
    resolve_axes3d_selection,
    resolve_view3d_axes3d_selection,
    resolve_view3d_projection_snapshot,
    unproject_view3d_plot_ndc_point,
)
from gsp.protocol import axes3d_rule
from gsp.scene import Scene

from conformance.axes3d_support import (
    PROTOTYPE_DIST,
    PROTOTYPE_EXPECTED,
    PROTOTYPE_FOV,
    PROTOTYPE_H,
    PROTOTYPE_HALF,
    PROTOTYPE_LIMITS,
    PROTOTYPE_W,
    axes3d_scene,
    orbit_view3d as orbit_fixture,
    prototype_view3d,
)
from conformance.p038_support import single_panel_scene

CASES = Path(__file__).resolve().parents[3] / "conformance/fixtures/axes3d/record_cases.json"
LIMITS = ((-3.0, 3.0), (-2.0, 2.0), (-1.0, 1.5))


def _view(**fields) -> View3D:
    base = dict(
        id="view:axes3d",
        panel_id="panel:main",
        camera=Camera3D(eye=(4.0, -3.0, 2.5), target=(0.5, 0.5, 0.5), up=(0.0, 0.0, 1.0)),
        projection=PerspectiveProjection3D(fov_y_degrees=35.0, near_far=(0.1, 50.0)),
    )
    base.update(fields)
    return View3D(**base)


# ---------------------------------------------------------------------------------------------
# DataBox3D
# ---------------------------------------------------------------------------------------------


def test_data_box_maps_data_into_box_world_and_back_in_float64():
    box = DataBox3D(limits=((1.0e9, 1.0e9 + 2.0), (-2.0, 2.0), (0.0, 10.0)), box_aspect=(1, 2, 0.5))
    assert box.limits[0] == (1.0e9, 1.0e9 + 2.0)
    assert all(type(v) is float for pair in box.limits for v in pair)
    assert box.box_aspect == (1.0, 2.0, 0.5)
    assert box.data_to_world((1.0e9 + 0.5, 0.0, 10.0)) == (0.25, 1.0, 0.5)
    world = box.data_to_world((1.0e9 + 1.75, -1.0, 2.5))
    assert box.world_to_data(world) == pytest.approx((1.0e9 + 1.75, -1.0, 2.5), abs=1e-6, rel=0)
    assert box.centre == (1.0e9 + 1.0, 0.0, 5.0)
    assert data_box3d_float32_offset_ratio(box) == pytest.approx(5.0e8 + 1.0)


@pytest.mark.parametrize(
    "limits, aspect",
    [
        (((1.0, 0.0), (0, 1), (0, 1)), (1, 1, 1)),
        (((0.0, 0.0), (0, 1), (0, 1)), (1, 1, 1)),
        (((0.0, math.inf), (0, 1), (0, 1)), (1, 1, 1)),
        (((0.0, math.nan), (0, 1), (0, 1)), (1, 1, 1)),
        (((0, 1), (0, 1)), (1, 1, 1)),
        (((0, 1), (0, 1), (0, 1)), (1, 0, 1)),
        (((0, 1), (0, 1), (0, 1)), (1, -1, 1)),
        (((0, 1), (0, 1), (0, 1)), (1, 1)),
        (((True, 2), (0, 1), (0, 1)), (1, 1, 1)),
        (((-1.7e308, 1.7e308), (0, 1), (0, 1)), (1, 1, 1)),
        (((0, 1e-320), (0, 1), (0, 1)), (1, 1, 1)),
    ],
)
def test_data_box_refuses_invalid_limits_and_aspects(limits, aspect):
    with pytest.raises(DataBox3DError) as error:
        DataBox3D(limits=limits, box_aspect=aspect)
    assert str(error.value).startswith("view3d_data_box_invalid:")


def test_view3d_data_box_projects_through_the_box_and_unprojects_to_data():
    box = DataBox3D(limits=((10.0, 20.0), (-5.0, 5.0), (100.0, 101.0)), box_aspect=(1, 1, 0.6))
    view = _view(data_box=box)
    plain = _view()
    point = (12.5, 1.0, 100.75)
    world = box.data_to_world(point)
    assert project_view3d_data_point(view, point, aspect_ratio=1.5) == pytest.approx(
        project_view3d_data_point(plain, world, aspect_ratio=1.5), abs=1e-15
    )
    ndc = project_view3d_data_point(view, point, aspect_ratio=1.5)
    assert unproject_view3d_plot_ndc_point(view, ndc, aspect_ratio=1.5) == pytest.approx(
        point, abs=1e-9
    )


def test_view3d_data_box_extends_snapshot_identity_only_when_present():
    plain = _view()
    boxed = _view(data_box=DataBox3D(limits=LIMITS))
    other = _view(data_box=DataBox3D(limits=LIMITS, box_aspect=(1, 1, 0.5)))
    ids = {
        resolve_view3d_projection_snapshot(
            view, layout_snapshot_id="layout:a"
        ).view_projection_snapshot_id
        for view in (plain, boxed, other)
    }
    assert len(ids) == 3
    assert resolve_view3d_projection_snapshot(
        plain, layout_snapshot_id="layout:a"
    ) == resolve_view3d_projection_snapshot(
        replace(boxed, data_box=None), layout_snapshot_id="layout:a"
    )


def test_view3d_navigation_preserves_the_data_box():
    view = _view(data_box=DataBox3D(limits=LIMITS, box_aspect=(1, 1, 0.7)))
    assert orbit_view3d(view, Orbit3DPayload(0.2, -0.1)).data_box == view.data_box
    assert pan_view3d(view, Pan3DPayload(0.1, 0.2)).data_box == view.data_box


def test_view3d_refuses_a_non_data_box():
    with pytest.raises(TypeError):
        _view(data_box=LIMITS)


# ---------------------------------------------------------------------------------------------
# Axes3DGuide records
# ---------------------------------------------------------------------------------------------


def _codes_case(case):
    record = case["record"]
    parse = Axes3DGuide.from_dict if record == "guide" else DataBox3D.from_dict
    if case["expect"] == "ok":
        parsed = parse(case["payload"])
        assert parsed.to_dict() == case["payload"]
        return
    with pytest.raises((Axes3DError, DataBox3DError)) as error:
        parse(case["payload"])
    assert error.value.code.value == case["expect"], case["name"]


@pytest.mark.parametrize(
    "case", json.loads(CASES.read_text())["cases"], ids=lambda case: case["name"]
)
def test_record_fixture_cases(case):
    _codes_case(case)


def test_fixture_payloads_round_trip_through_json_exactly():
    cases = json.loads(CASES.read_text())["cases"]
    for case in cases:
        if case["expect"] != "ok":
            continue
        parse = Axes3DGuide.from_dict if case["record"] == "guide" else DataBox3D.from_dict
        first = parse(case["payload"])
        again = parse(json.loads(json.dumps(first.to_dict(), allow_nan=False)))
        assert again == first


def test_guide_float64_limits_survive_serialization_bit_for_bit():
    limits = ((1.0e6 + 0.1, 1.0e6 + 0.30000000000000004), (-1e-300, 1e-300), (0.1, 0.7))
    guide = Axes3DGuide(id="guide:a", view_id="view:a", limits=limits)
    text = json.dumps(guide.to_dict())
    parsed = Axes3DGuide.from_dict(json.loads(text))
    assert parsed.limits == limits
    assert [v.hex() for pair in parsed.limits for v in pair] == [
        v.hex() for pair in limits for v in pair
    ]


def test_guide_defaults_follow_the_adr():
    guide = Axes3DGuide(id="guide:a", view_id="view:a", limits=LIMITS)
    assert guide.vertical_axis.value == "z"
    assert guide.query_policy is GuideQueryPolicy.NON_QUERYABLE
    for axis in guide.axes:
        assert axis.tick_spec.kind is TickSpecKind.AUTO_LINEAR_NICE_V0
        assert (axis.axis_visible, axis.grid_visible, axis.pane_visible) == (True, True, True)
        assert axis.pane_color is None and axis.label_text is None
    assert guide.style == Axes3DGuideStyle()
    assert all(value is None for value in guide.to_dict()["style"].values())


@pytest.mark.parametrize(
    "spec",
    [
        TickSpec.auto_log(),
        TickSpec(kind=TickSpecKind.NONE),
        TickSpec(kind=TickSpecKind.BACKEND_ADAPTED),
        TickSpec(minor=MinorTickSpec(kind=MinorTickKind.AUTO_LINEAR_V1)),
        TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(0.0, math.nan)),
    ],
)
def test_axis_refuses_tick_specs_outside_v1(spec):
    with pytest.raises(Axes3DError) as error:
        Axis3DSpec(tick_spec=spec)
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID


def test_guide_refuses_queryable_and_non_z_vertical_axis():
    with pytest.raises(Axes3DError) as error:
        Axes3DGuide(id="g", view_id="v", limits=LIMITS, query_policy=GuideQueryPolicy.QUERYABLE)
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_QUERY_UNSUPPORTED
    with pytest.raises(Axes3DError) as error:
        Axes3DGuide(id="g", view_id="v", limits=LIMITS, vertical_axis="y")  # type: ignore[arg-type]
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_VERTICAL_AXIS_UNSUPPORTED


@pytest.mark.parametrize(
    "fields",
    [
        {"tick_length_px": -0.5},
        {"grid_width_px": math.inf},
        {"tick_width_px": True},
        {"grid_color": (1.0, 1.0, 1.0)},
        {"axis_line_color": (0.0, 0.0, 0.0, 1.5)},
    ],
)
def test_style_refuses_invalid_values(fields):
    with pytest.raises(Axes3DError) as error:
        Axes3DGuideStyle(**fields)
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_STYLE_INVALID


def test_records_are_immutable_and_do_not_alias_producer_sequences():
    limits = [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]]
    guide = Axes3DGuide(id="g", view_id="v", limits=limits)  # type: ignore[arg-type]
    limits[0][1] = 9.0
    assert guide.limits[0] == (0.0, 1.0)
    with pytest.raises(AttributeError):
        guide.limits = LIMITS  # type: ignore[misc]
    array = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
    box = DataBox3D(limits=array)  # type: ignore[arg-type]
    array[0, 1] = 5.0
    assert box.limits[0] == (0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Scene validation and capability negotiation
# ---------------------------------------------------------------------------------------------


def test_scene_accepts_one_guide_per_view_with_matching_limits():
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS)
    scene = axes3d_scene(view)
    assert scene.axes3d_guides[0].view_id == view.id
    assert axes3d_required_capabilities(scene.views3d, scene.axes3d_guides) == (
        AXES3D_GUIDE_CAPABILITY,
        DATA_BOX3D_CAPABILITY,
    )


def test_scene_refuses_mismatched_duplicate_and_misplaced_guides():
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS)
    shifted = Axes3DGuide(id="guide:a", view_id=view.id, limits=((-3, 3), (-2, 2), (-1, 1.6)))
    with pytest.raises(Axes3DError) as error:
        axes3d_scene(view, guide=shifted)
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_LIMITS_MISMATCH

    scene = axes3d_scene(view)
    second = Axes3DGuide(id="guide:b", view_id=view.id, limits=LIMITS)
    with pytest.raises(Axes3DError) as error:
        replace(scene, axes3d_guides=(*scene.axes3d_guides, second))
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_DUPLICATE_FOR_VIEW

    view2d = View2D("view:2d", "panel:main", x_range=(0, 1), y_range=(0, 1))
    with pytest.raises(Axes3DError) as error:
        single_panel_scene(
            id="scene:2d",
            view2d=view2d,
            axes3d_guides=(Axes3DGuide(id="guide:c", view_id=view2d.id, limits=LIMITS),),
        )
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_REQUIRES_VIEW3D

    with pytest.raises(Axes3DError) as error:
        replace(
            scene, axes3d_guides=(Axes3DGuide(id="panel:main", view_id=view.id, limits=LIMITS),)
        )
    assert error.value.code is Axes3DDiagnosticCode.AXES3D_RECORD_INVALID


def test_guide_without_data_box_is_valid_in_core():
    view = _view()
    scene = single_panel_scene(
        id="scene:a",
        view3d=view,
        axes3d_guides=(Axes3DGuide(id="guide:a", view_id=view.id, limits=LIMITS),),
    )
    assert axes3d_required_capabilities(scene.views3d, scene.axes3d_guides) == (
        AXES3D_GUIDE_CAPABILITY,
    )


def test_existing_scenes_need_no_new_capability():
    scene = single_panel_scene(id="scene:a", view3d=_view())
    assert scene.axes3d_guides == ()
    assert axes3d_required_capabilities(scene.views3d, scene.axes3d_guides) == ()
    assert negotiate_axes3d_capabilities(scene.views3d, scene.axes3d_guides, ()) == ()


def test_negotiation_names_every_missing_capability():
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS)
    scene = axes3d_scene(view)
    missing = negotiate_axes3d_capabilities(scene.views3d, scene.axes3d_guides, ())
    assert [item.split(":")[0] for item in missing] == [
        "view3d_data_box_not_supported",
        "axes3d_not_supported",
    ]
    assert (
        negotiate_axes3d_capabilities(
            scene.views3d, scene.axes3d_guides, (DATA_BOX3D_CAPABILITY, AXES3D_GUIDE_CAPABILITY)
        )
        == ()
    )
    assert isinstance(scene, Scene)


# ---------------------------------------------------------------------------------------------
# axes3d_far_panes_v1 rule port
# ---------------------------------------------------------------------------------------------


class _PrototypeView:
    """The reference self-test camera, verbatim in behaviour (data -> scene (X, Z, -Y))."""

    def __init__(self, az, el, ortho):
        a, e = math.radians(az), math.radians(el)
        d = PROTOTYPE_DIST
        self.eye_s = (
            d * math.cos(e) * math.cos(a),
            d * math.sin(e),
            -d * math.cos(e) * math.sin(a),
        )
        f = tuple(-v / d for v in self.eye_s)
        r = _norm(_cross(f, (0.0, 1.0, 0.0)))
        self.r, self.u, self.f, self.ortho = r, _cross(r, f), f, ortho
        self.s = [
            PROTOTYPE_HALF[i] * 2.0 / (hi - lo) for i, (lo, hi) in enumerate(PROTOTYPE_LIMITS)
        ]
        self.m = [0.5 * (lo + hi) for lo, hi in PROTOTYPE_LIMITS]
        ex, ey, ez = self.eye_s
        s, m = self.s, self.m
        eye_d = (m[0] + ex / s[0], m[1] - ez / s[1], m[2] + ey / s[2])
        fwd_d = (f[0] * s[0], -f[2] * s[1], f[1] * s[2])
        self.camera = _Camera(eye_d, fwd_d)

    def scene(self, p):
        u = [(p[i] - self.m[i]) * self.s[i] for i in range(3)]
        return (u[0], u[2], -u[1])


class _Camera:
    def __init__(self, eye, forward):
        self.eye, self._forward = eye, forward

    def basis(self):
        return type("_Basis", (), {"forward": self._forward})()


def _norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _prototype_project(view, p):
    d = tuple(a - b for a, b in zip(view.scene(p), view.eye_s))
    x, y, z = (sum(a * b for a, b in zip(d, axis)) for axis in (view.r, view.u, view.f))
    aspect = PROTOTYPE_W / PROTOTYPE_H
    if view.ortho:
        return (x / aspect, y, 0.0)
    t = math.tan(PROTOTYPE_FOV / 2.0)
    return (x / (z * t * aspect), y / (z * t), 0.0)


def _check_expected(selection, expected, label):
    checked = 0
    for axis, (far, edge, rot) in expected.items():
        got = selection[axis]
        assert got.far_side == far, (label, axis, got)
        assert got.tick_edge == edge, (label, axis, got)
        assert rot is None or abs(got.label_rotation_deg - rot) <= 0.051, (label, axis, got)
        checked += 1
    return checked


@pytest.mark.parametrize("rule", list(FarSideRule))
def test_port_reproduces_the_reference_self_test(rule):
    checked = 0
    for kind, cases in PROTOTYPE_EXPECTED.items():
        for (az, el), expected in cases.items():
            view = _PrototypeView(az, el, kind == "ortho")
            selection = resolve_axes3d_selection(
                view,
                PROTOTYPE_LIMITS,
                (PROTOTYPE_W, PROTOTYPE_H),
                _prototype_project,
                perspective=kind == "persp",
                far_side_rule=rule,
            )
            checked += _check_expected(selection, expected, (kind, az, el))
    assert checked == 30


def test_gsp_view3d_with_data_box_reproduces_the_prototype_logs():
    checked = 0
    for kind, cases in PROTOTYPE_EXPECTED.items():
        for (az, el), expected in cases.items():
            view = prototype_view3d(az, el, ortho=kind == "ortho")
            selection = resolve_view3d_axes3d_selection(
                view, PROTOTYPE_LIMITS, (PROTOTYPE_W, PROTOTYPE_H)
            )
            checked += _check_expected(selection, expected, (kind, az, el))
    assert checked == 30


def test_eye_slab_amendment_fixes_a_panned_perspective_target():
    # Audit F3: the eye sits beyond the x = lo face while the camera looks towards -x (panned
    # target), so forward depth picks the lo face, which faces the eye; the eye slab keeps the
    # geometric back face, hi.
    view = View3D(
        id="view:f3",
        panel_id="panel:main",
        camera=Camera3D(eye=(-0.2, -3.0, 0.5), target=(-2.0, 0.0, 0.5), up=(0.0, 0.0, 1.0)),
        projection=PerspectiveProjection3D(fov_y_degrees=60.0, near_far=(0.05, 20.0)),
        data_box=DataBox3D(limits=LIMITS),
    )
    eye_data = view.data_box.world_to_data(view.camera.eye)
    assert eye_data[0] < LIMITS[0][0]
    amended = resolve_view3d_axes3d_selection(view, LIMITS, (800, 600))
    draft = resolve_view3d_axes3d_selection(
        view, LIMITS, (800, 600), far_side_rule=FarSideRule.FORWARD_DEPTH
    )
    assert amended is not None and draft is not None
    assert amended["x"].far_side == 1
    assert draft["x"].far_side == 0


def test_rotation_sweep_eye_slab_equals_forward_depth_for_centred_targets():
    for perspective in (True, False):
        for az in range(0, 360, 15):
            for el in (-60, 0, 30, 89):
                view = orbit_fixture(
                    azimuth_deg=az, elevation_deg=el, limits=LIMITS, perspective=perspective
                )
                a = resolve_view3d_axes3d_selection(view, LIMITS, (800, 600))
                b = resolve_view3d_axes3d_selection(
                    view, LIMITS, (800, 600), far_side_rule=FarSideRule.FORWARD_DEPTH
                )
                assert a == b, (perspective, az, el)
                for sel in a.values():
                    assert -75.0 < sel.label_rotation_deg <= 105.0
                    assert 2 <= sel.tick_target <= 6


def test_box_behind_the_eye_plane_fails_selection_in_both_projections():
    for perspective in (True, False):
        view = orbit_fixture(
            azimuth_deg=30, elevation_deg=20, limits=LIMITS, distance=0.3, perspective=perspective
        )
        assert resolve_view3d_axes3d_selection(view, LIMITS, (800, 600)) is None
        far = orbit_fixture(
            azimuth_deg=30, elevation_deg=20, limits=LIMITS, distance=5.0, perspective=perspective
        )
        assert resolve_view3d_axes3d_selection(far, LIMITS, (800, 600)) is not None


def test_end_on_axis_hides_labels_and_lowers_tick_target():
    view = orbit_fixture(azimuth_deg=0.0, elevation_deg=1.0, limits=LIMITS, perspective=False)
    selection = resolve_view3d_axes3d_selection(view, LIMITS, (800, 600))
    assert selection["x"].edge_length_px < 40.0
    assert selection["x"].labels_hidden
    assert selection["x"].tick_target == 2


def test_axis_ticks_use_the_view_target_for_auto_and_pass_explicit_through():
    auto = resolve_axes3d_axis_ticks(Axis3DSpec(), (-3.0, 3.0), 2)
    dense = resolve_axes3d_axis_ticks(Axis3DSpec(), (-3.0, 3.0), 6)
    assert len(auto.values) < len(dense.values)
    explicit = Axis3DSpec(
        tick_spec=TickSpec(
            kind=TickSpecKind.EXPLICIT, explicit_values=(1e6, 1e6 + 0.5), explicit_labels=("a", "b")
        )
    )
    ticks = resolve_axes3d_axis_ticks(explicit, (1e6, 1e6 + 1.0), 2)
    assert ticks.values == (1e6, 1e6 + 0.5) and ticks.labels == ("a", "b")


def test_generated_labels_stay_distinct_on_large_offset_axes():
    from gsp.protocol.ticks import resolve_ticks

    # Ordinary axes keep the shared formatter's labels unchanged.
    base = resolve_axes3d_axis_ticks(Axis3DSpec(), (-3.0, 3.0), 4)
    shared = resolve_ticks(replace(Axis3DSpec().tick_spec, target_count=4), (-3.0, 3.0))
    assert base.labels == shared.labels
    offset = resolve_axes3d_axis_ticks(Axis3DSpec(), (1.0e6, 1.0e6 + 6.0), 4)
    assert len(set(offset.labels)) == len(offset.labels)
    assert offset.labels[0] == "1000000" and all(
        float(t) == v for t, v in zip(offset.labels, offset.values)
    )
    half = resolve_axes3d_axis_ticks(Axis3DSpec(), (5.0e7, 5.0e7 + 2.5), 6)
    assert len(set(half.labels)) == len(half.labels)
    assert "50000000.5" in half.labels
    # User labels are kept even when they repeat.
    user = Axis3DSpec(
        tick_spec=TickSpec(
            kind=TickSpecKind.EXPLICIT, explicit_values=(1.0, 2.0), explicit_labels=("x", "x")
        )
    )
    assert resolve_axes3d_axis_ticks(user, (0.0, 3.0), 2).labels == ("x", "x")
    assert axes3d_rule.distinct_tick_labels((1.0e6, 1.0e6 + 2.0)) == ("1000000", "1000002")


@pytest.mark.parametrize(
    ("limits", "target", "labels"),
    [
        # Kept: the unshifted digits where one-digit exponent labels would repeat.
        ((10000.0, 20000.0), 5, ("10000", "12000", "14000", "16000", "18000", "20000")),
        ((0.0, 25000.0), 5, ("0", "5000", "10000", "15000", "20000", "25000")),
        ((0.0, 5000.0), 5, ("0", "1e+03", "2e+03", "3e+03", "4e+03", "5e+03")),
        # Fixed: labels read back as their ticks (were 0.8/1.2/1.8 and 1000.0003/1000.0008).
        ((math.log10(3.6), 2.0), 6, ("0.75", "1.0", "1.25", "1.5", "1.75", "2.0")),
        ((1000.0, 1000.001), 4, ("1000", "1000.00025", "1000.0005", "1000.00075", "1000.001")),
    ],
)
def test_generated_3d_labels_are_exact_and_keep_their_existing_form(limits, target, labels):
    ticks = resolve_axes3d_axis_ticks(Axis3DSpec(), limits, target)
    assert ticks.labels == labels
    for value, label in zip(ticks.values, ticks.labels):
        assert abs(float(label) - value) <= 1e-9 * max(1.0, abs(value))


def test_label_helpers_match_the_reference_self_test():
    for deg in (-90.0, -75.0, -74.9, 0.0, 89.7, 90.0, 104.9, 105.0, 180.0, 270.0):
        f = axes3d_rule.fold_label_angle(deg)
        assert -75.0 < f <= 105.0 and abs(math.sin(math.radians(f - deg))) < 1e-9, deg
    assert axes3d_rule.tick_label_anchor((0.0, 1.0)) == (0.5, 0.0)
    assert axes3d_rule.tick_label_anchor((-1.0, 0.0)) == (1.0, 0.5)
    assert axes3d_rule.cull_tick_labels([(0, 0, 10, 10), (5, 5, 15, 15), (20, 0, 30, 10)]) == [0, 2]
    assert axes3d_rule.counter_rotate_offset((1.0, 0.0), 90.0) == pytest.approx((0.0, 1.0))
    assert axes3d_rule.REFERENCE_SOURCE_SHA256.startswith("d3b95b49")


def test_selection_is_roll_invariant_in_data_axes():
    """Z vertical: a rolled camera still runs the rule on DATA axes, not screen axes."""
    view = orbit_fixture(azimuth_deg=-60, elevation_deg=28, limits=LIMITS)
    basis = view.camera.basis()
    rolled = replace(
        view,
        camera=Camera3D(
            eye=view.camera.eye,
            target=view.camera.target,
            up=tuple(0.8 * u + 0.6 * r for u, r in zip(basis.true_up, basis.right)),
        ),
    )
    a = resolve_view3d_axes3d_selection(view, LIMITS, (800, 600))
    b = resolve_view3d_axes3d_selection(rolled, LIMITS, (800, 600))
    assert {k: v.far_side for k, v in a.items()} == {k: v.far_side for k, v in b.items()}
    assert a["z"].label_rotation_deg != pytest.approx(b["z"].label_rotation_deg)
