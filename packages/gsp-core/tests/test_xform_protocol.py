"""ARCH-XFORM-1 X4: coordinate transform registry, projected views and interpolation.

GSP-VIEW-022 (VIEW2D_PROJECTED + CoordinateTransform registry), GSP-VIEW-023 (attachment
interpolation) and GSP-SCENE-058 (per-entry capability negotiation).
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gsp.protocol import (
    TRANSFORM_POLAR_CAPABILITY,
    TRANSFORM_REGISTRY,
    AspectAdjustable,
    AspectPolicy,
    AxisConverter,
    AxisDimension,
    AxisDomain,
    AxisGuide,
    AxisScale,
    AxisSide,
    ConverterStep,
    CoordinateSpace,
    CoordinateTransform,
    CoordTransformDiagnosticCode,
    CoordTransformError,
    Interpolation,
    LogicalPixelRect,
    PointVisual,
    TransformKind,
    View2D,
    ViewKind,
    VisualAttachment,
    fixed_aspect_box_ratio,
    fixed_aspect_plot_rect,
    negotiate_xform_capabilities,
    plot_box_ratio,
    polar_forward,
    polar_inverse,
    projected_box,
    projected_readout,
    projected_region_contains,
    plane_to_plot_px,
    transform_entry,
    view_project,
    view_unproject,
    xform_required_capabilities,
)
from gsp.protocol.capabilities import LayoutCapability

from conformance.axes2_support import axes2_scene, axes2_view
from conformance.p038_support import single_panel_scene
from conformance.view_links_support import shared_x_scene
from conformance.xform_support import (
    COMPASS,
    MARKERS,
    RING,
    polar_scene,
    polar_view,
    sector_view,
)

FIXTURES = Path(__file__).resolve().parents[3] / "conformance" / "fixtures" / "xform"


def _code(error: pytest.ExceptionInfo[BaseException]) -> str:
    return str(error.value).split(":", 1)[0]


# ---------------------------------------------------------------------------------------------
# Registry and records
# ---------------------------------------------------------------------------------------------


def test_registry_is_closed_with_one_polar_entry() -> None:
    assert set(TRANSFORM_REGISTRY) == {TransformKind.POLAR}
    entry = transform_entry("polar")
    assert entry.capability == TRANSFORM_POLAR_CAPABILITY == "transform.polar.v1"
    assert [(p.name, p.native_index) for p in entry.params] == [
        ("theta_offset", 0),
        ("theta_direction", 1),
        ("r_origin", 2),
    ]
    with pytest.raises(TypeError):
        TRANSFORM_REGISTRY[TransformKind.AFFINE_2D] = entry  # type: ignore[index]
    for kind in ("affine-2d", "affine-3d", "logit", "asinh", "mollweide"):
        with pytest.raises(CoordTransformError) as error:
            transform_entry(kind)
        assert _code(error) == "GSP_TRANSFORM_UNSUPPORTED_KIND"


def test_coordinate_transform_is_canonical_immutable_and_hashable() -> None:
    a = CoordinateTransform(TransformKind.POLAR, {})
    b = CoordinateTransform("polar", {"theta_offset": 0, "theta_direction": 1})
    assert a == b and hash(a) == hash(b) and a == CoordinateTransform.polar()
    assert dict(a.params) == {"theta_offset": 0.0, "theta_direction": 1.0}
    assert a.param("r_origin") is None
    assert len({a, b, CoordinateTransform.polar(theta_direction=-1.0)}) == 2
    with pytest.raises(TypeError):
        a.params["theta_offset"] = 1.0  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        a.kind = TransformKind.AFFINE_2D  # type: ignore[misc]
    source = {"theta_offset": 0.5}
    c = CoordinateTransform(TransformKind.POLAR, source)
    source["theta_offset"] = 9.0
    assert c.params["theta_offset"] == 0.5
    assert a != CoordinateTransform.polar(r_origin=0.0)
    assert CoordinateTransform.polar(r_origin=0.0).native_params()[:3] == (0.0, 1.0, 0.0)
    slots = CoordinateTransform.polar(theta_offset=1.0, theta_direction=-1.0).native_params()
    assert slots[:2] == (1.0, -1.0) and math.isnan(slots[2]) and slots[3:] == (0.0,) * 5


@pytest.mark.parametrize(
    "params",
    [
        {"theta_direction": 0.0},
        {"theta_direction": 0.5},
        {"theta_direction": True},
        {"theta_offset": math.nan},
        {"theta_offset": math.inf},
        {"theta_offset": 2.0e6},
        {"r_origin": math.nan},
        {"r_origin": "0"},
        {"theta_zero_location": "N"},
        {"rlabel_position": 22.5},
    ],
)
def test_coordinate_transform_rejects_invalid_params(params: dict[str, Any]) -> None:
    with pytest.raises(CoordTransformError) as error:
        CoordinateTransform(TransformKind.POLAR, params)
    assert error.value.code is CoordTransformDiagnosticCode.PARAMS_INVALID


def test_record_fixtures_round_trip_or_fail_with_their_code() -> None:
    cases = json.loads((FIXTURES / "record_cases.json").read_text())
    seen = {"positive": 0, "negative": 0}
    for case in cases:
        build = {"coordinate_transform": CoordinateTransform.from_dict, "projected_view": _view}
        if case["expect"] == "valid":
            value = build[case["record"]](case["data"])
            if case["record"] == "coordinate_transform":
                assert value.to_dict() == case["data"], case["name"]
                assert json.loads(json.dumps(value.to_dict())) == case["data"]
            seen["positive"] += 1
        else:
            with pytest.raises(ValueError) as error:
                build[case["record"]](case["data"])
            assert str(error.value).startswith(case["expect"]), (case["name"], str(error.value))
            seen["negative"] += 1
    assert seen["positive"] >= 10 and seen["negative"] >= 25


def _view(data: dict[str, Any]) -> View2D:
    scales = {"linear": AxisScale(), "log": AxisScale.log(), "symlog": AxisScale.symlog()}
    projection = data["projection"]
    return View2D(
        id="view:v",
        panel_id="panel:p",
        kind=data["kind"],
        projection=None if projection is None else CoordinateTransform.from_dict(projection),
        x_range=tuple(data["x_range"]),
        y_range=tuple(data["y_range"]),
        aspect_policy=data["aspect_policy"],
        x_scale=scales[data["x_scale"]],
        y_scale=scales[data["y_scale"]],
    )


def test_interpolation_values_and_attachment_default() -> None:
    assert [item.value for item in Interpolation] == ["chord", "data"]
    attachment = VisualAttachment("visual:a", "panel:p", "view:v")
    assert attachment.interpolation is Interpolation.CHORD
    assert VisualAttachment("visual:a", "panel:p", interpolation="data").interpolation is (
        Interpolation.DATA
    )
    for bad in ("geodesic", 1, None):
        with pytest.raises(CoordTransformError) as error:
            VisualAttachment("visual:a", "panel:p", interpolation=bad)  # type: ignore[arg-type]
        assert _code(error) == "GSP_ATTACH_INTERPOLATION_INVALID"


def test_layout_capability_view2d_transforms_field() -> None:
    assert LayoutCapability().view2d_transforms == ()
    cap = LayoutCapability(view2d_transforms=["transform.polar.v1"])  # type: ignore[arg-type]
    assert cap.view2d_transforms == ("transform.polar.v1",)
    with pytest.raises(ValueError, match="view2d_transforms"):
        LayoutCapability(view2d_transforms=("",))


# ---------------------------------------------------------------------------------------------
# Registry math (float64)
# ---------------------------------------------------------------------------------------------


def test_polar_entry_forward_inverse_round_trip_to_1e12() -> None:
    rng = np.random.default_rng(7)
    theta = rng.uniform(-50.0, 50.0, 2000)
    rho = rng.uniform(1e-6, 1e6, 2000)
    plane = polar_forward(theta, rho)
    back = polar_inverse(plane[:, 0], plane[:, 1], theta_min=-50.0)
    turns = np.round((back[:, 0] - theta) / (2.0 * math.pi))
    np.testing.assert_allclose(back[:, 0] - turns * 2.0 * math.pi, theta, rtol=0, atol=1e-11)
    np.testing.assert_allclose(back[:, 1], rho, rtol=1e-12)
    assert np.all((back[:, 0] >= -50.0) & (back[:, 0] < -50.0 + 2.0 * math.pi))


def test_polar_entry_hides_negative_radius_and_out_of_domain_angles() -> None:
    out = polar_forward([0.0, 1.0, 2.0e6, math.nan], [-1e-9, 1.0, 1.0, 1.0])
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()
    assert np.isnan(out[2]).all() and np.isnan(out[3]).all()


def test_pole_reads_as_theta_min_and_r_origin() -> None:
    view = polar_view()
    pole = view_project(view, np.array([[3.0, 0.0]]))  # r_origin = 0 is the pole
    np.testing.assert_allclose(pole, [[0.0, 0.0]], atol=1e-15)
    np.testing.assert_array_equal(view_unproject(view, np.array([[1e-14, 0.0]])), [[0.0, 0.0]])
    sector = sector_view()
    np.testing.assert_array_equal(view_unproject(sector, np.zeros((1, 2))), [[math.pi / 6.0, 0.0]])


def test_compass_view_places_known_points() -> None:
    plane = view_project(polar_view(), MARKERS)
    # Zero up, clockwise: theta=0 -> +y, pi/2 -> +x, pi -> -y, 3pi/2 -> -x.
    np.testing.assert_allclose(
        plane, [[0.0, 8.0], [6.0, 0.0], [0.0, -4.0], [-2.0, 0.0]], atol=1e-12
    )


def test_view_round_trip_with_log_radius_offset_and_direction() -> None:
    view = polar_view(
        projection=CoordinateTransform.polar(theta_offset=0.7, theta_direction=-1.0),
        x_range=(-1.0, 3.0),
        y_range=(1.0, 1.0e3),
        y_scale=AxisScale.log(),
    )
    rng = np.random.default_rng(3)
    data = np.column_stack([rng.uniform(-1.0, 3.0, 500), 10.0 ** rng.uniform(0.0, 3.0, 500)])
    back = view_unproject(view, view_project(view, data))
    np.testing.assert_allclose(back[:, 0], data[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(back[:, 1], data[:, 1], rtol=1e-12)


def test_view_math_never_modifies_producer_arrays() -> None:
    view = polar_view()
    data = MARKERS.copy()
    data.setflags(write=False)
    before = data.copy()
    view_project(view, data)
    projected_region_contains(view, data)
    scene = polar_scene()
    assert np.array_equal(data, before)
    (visual,) = [v for v in scene.visuals if v.id == "visual:ring"]
    assert np.array_equal(visual.positions, RING) and not visual.positions.flags.writeable


# ---------------------------------------------------------------------------------------------
# Tight projected box (native fit, not Matplotlib's square sector padding)
# ---------------------------------------------------------------------------------------------


def _brute_box(view: View2D) -> tuple[float, float, float, float]:
    t0, t1 = view.x_range
    r0, r1 = view.y_range
    theta, r = np.meshgrid(np.linspace(t0, t1, 20001), np.linspace(r0, r1, 3))
    plane = view_project(view, np.column_stack([theta.ravel(), r.ravel()]))
    plane = plane[np.isfinite(plane).all(axis=1)]
    return plane[:, 0].min(), plane[:, 0].max(), plane[:, 1].min(), plane[:, 1].max()


@pytest.mark.parametrize(
    "view",
    [
        polar_view(),
        sector_view(),
        sector_view(projection=CoordinateTransform.polar(theta_offset=0.4, theta_direction=-1.0)),
        sector_view(x_range=(-0.3, 0.3), y_range=(2.0, 10.0)),
        sector_view(projection=CoordinateTransform.polar(r_origin=-2.0), x_range=(1.0, 5.5)),
        polar_view(
            y_range=(1.0, 1.0e3),
            y_scale=AxisScale.log(),
            projection=CoordinateTransform.polar(theta_offset=math.pi / 2, theta_direction=-1.0),
        ),
        polar_view(x_range=(0.0, 9.0 * math.pi)),
    ],
)
def test_projected_box_matches_dense_sampling(view: View2D) -> None:
    np.testing.assert_allclose(projected_box(view), _brute_box(view), atol=1e-5)


def test_quarter_sector_box_is_tight_and_full_turn_is_square() -> None:
    quarter = sector_view(x_range=(0.0, math.pi / 2.0), y_range=(0.0, 1.0))
    assert projected_box(quarter) == pytest.approx((0.0, 1.0, 0.0, 1.0))
    assert plot_box_ratio(quarter) == pytest.approx(1.0)
    half = sector_view(x_range=(0.0, math.pi), y_range=(0.0, 1.0))
    assert projected_box(half) == pytest.approx((-1.0, 1.0, 0.0, 1.0))
    assert fixed_aspect_box_ratio(half) == pytest.approx(0.5)
    plot = fixed_aspect_plot_rect(half, LogicalPixelRect(0.0, 0.0, 400.0, 400.0))
    assert (plot.width, plot.height) == pytest.approx((400.0, 200.0))
    assert plot.y == pytest.approx(100.0)  # centred by the default anchor
    assert plot_box_ratio(polar_view()) == pytest.approx(1.0)


def test_readout_is_exact_float64_through_plot_pixels() -> None:
    view = sector_view()
    plot = fixed_aspect_plot_rect(view, LogicalPixelRect(10.0, 20.0, 300.0, 300.0))
    data = np.array([[1.0, 3.0], [2.0, 9.5], [math.pi / 6.0 + 1e-9, 0.5]])
    pixels = plane_to_plot_px(view, plot, view_project(view, data))
    back = projected_readout(view, plot, pixels)
    np.testing.assert_allclose(back, data, rtol=1e-12, atol=1e-12)
    assert projected_region_contains(view, data).all()
    outside = np.array([[0.0, 3.0], [1.0, 11.0], [3.0, 1.0]])
    assert not projected_region_contains(view, outside).any()


# ---------------------------------------------------------------------------------------------
# View validation and no-projection identity
# ---------------------------------------------------------------------------------------------


def test_linear_views_keep_their_identity() -> None:
    view = View2D(id="view:v", panel_id="panel:p", x_range=(0.0, 4.0), y_range=(0.0, 2.0))
    assert view.kind is ViewKind.VIEW2D_LINEAR and view.projection is None
    assert not view.projected
    eq = replace(view, aspect_policy=AspectPolicy.EQUAL)
    assert fixed_aspect_box_ratio(eq) == pytest.approx(0.5)
    assert plot_box_ratio(view) is None
    scene = axes2_scene()
    assert xform_required_capabilities(scene) == ()
    assert negotiate_xform_capabilities(scene, ()) == ()
    assert all(a.interpolation is Interpolation.CHORD for a in scene.attachments)


def test_view_kind_strings_coerce_and_unknown_kinds_fail() -> None:
    assert polar_view(kind="view2d-projected").kind is ViewKind.VIEW2D_PROJECTED
    with pytest.raises(ValueError, match="unknown View2D kind"):
        polar_view(kind="view2d-polar")
    with pytest.raises(TypeError, match="projection"):
        polar_view(projection={"kind": "polar"})


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"aspect_policy": AspectPolicy.AUTO}, "GSP_VIEW2D_PROJECTED_ASPECT"),
        ({"data_aspect": 2.0}, "GSP_VIEW2D_PROJECTED_ASPECT"),
        ({"aspect_adjustable": AspectAdjustable.DATALIM}, "GSP_VIEW2D_PROJECTED_ASPECT"),
        (
            {"aspect_adjustable": AspectAdjustable.DATALIM, "box_aspect": 1.0},
            "GSP_VIEW2D_PROJECTED_ASPECT",
        ),
        ({"x_scale": AxisScale.log(), "x_range": (0.1, 3.0)}, "GSP_POLAR_THETA_SCALE"),
        ({"x_scale": AxisScale.symlog()}, "GSP_POLAR_THETA_SCALE"),
        ({"x_range": (3.0, 0.0)}, "GSP_POLAR_THETA_DOMAIN"),
        ({"x_range": (0.0, 1.5e6)}, "GSP_POLAR_THETA_DOMAIN"),
        ({"y_range": (10.0, 1.0)}, "GSP_POLAR_R_REVERSED"),
        ({"projection": CoordinateTransform.polar(r_origin=10.0)}, "GSP_POLAR_R_ORIGIN"),
        (
            {
                "projection": CoordinateTransform.polar(r_origin=-1.0),
                "y_range": (1.0, 10.0),
                "y_scale": AxisScale.log(),
            },
            "GSP_POLAR_R_ORIGIN",
        ),
        ({"projection": None}, "GSP_VIEW2D_PROJECTION_INVALID"),
        ({"kind": ViewKind.VIEW2D_LINEAR}, "GSP_VIEW2D_PROJECTION_INVALID"),
        ({"kind": ViewKind.VIEW3D_CAMERA}, "GSP_VIEW2D_PROJECTION_INVALID"),
    ],
)
def test_projected_view_refusals(overrides: dict[str, Any], code: str) -> None:
    with pytest.raises(ValueError) as error:
        polar_view(**overrides)
    assert _code(error) == code


def test_angle_scale_with_nonlinear_radius_is_accepted() -> None:
    view = polar_view(y_range=(0.0, 100.0), y_scale=AxisScale.symlog(linthresh=1.0))
    assert view.projection == COMPASS


# ---------------------------------------------------------------------------------------------
# Scene rules: guides, twins, secondary axes, links, 3D and interpolation
# ---------------------------------------------------------------------------------------------


def test_polar_scene_is_valid_and_needs_the_entry_capability() -> None:
    scene = polar_scene()
    assert xform_required_capabilities(scene) == ("transform.polar.v1",)
    assert negotiate_xform_capabilities(scene, ("transform.polar.v1",)) == ()
    (refusal,) = negotiate_xform_capabilities(scene, ("view2d.scale.log.v1",))
    assert refusal == "GSP_VIEW2D_TRANSFORM_UNSUPPORTED: backend lacks transform.polar.v1"


@pytest.mark.parametrize("converter", [None, AxisConverter((ConverterStep.affine(180 / math.pi),))])
def test_projected_view_refuses_cartesian_and_secondary_guides(
    converter: AxisConverter | None,
) -> None:
    view = polar_view()
    guide = AxisGuide(
        "guide:x",
        view.id,
        AxisDimension.X,
        AxisSide.TOP if converter else AxisSide.BOTTOM,
        converter=converter,
    )
    with pytest.raises(CoordTransformError) as error:
        polar_scene(view=view, axis_guides=(guide,))
    assert error.value.code is CoordTransformDiagnosticCode.PROJECTED_GUIDE
    assert ("secondary axis" in str(error.value)) is (converter is not None)


def test_projected_view_refuses_twin_domains_and_links() -> None:
    view = polar_view()
    domain = AxisDomain("domain:r2", view.id, AxisDimension.Y, (0.0, 1.0))
    with pytest.raises(ValueError, match="projected views refuse"):
        polar_scene(view=view, axis_domains=(domain,))
    linked = shared_x_scene()
    top = linked.view("view:top")
    projected = polar_view(id=top.id, panel_id=top.panel_id)
    with pytest.raises(ValueError, match="GSP_VIEW2D_ASPECT_UNSUPPORTED"):
        replace(linked, views2d=(projected, linked.view("view:bottom")), axis_guides=())


def test_data_interpolation_needs_a_data_visual_on_a_view2d() -> None:
    assert polar_scene(interpolation=Interpolation.DATA)
    # Cartesian views accept DATA interpolation without effect (SHARED_FOUNDATIONS F1).
    linear = axes2_view()
    visual = PointVisual(
        id="visual:p",
        positions=np.zeros((1, 2)),
        colors=np.zeros((1, 4), dtype=np.uint8),
        sizes=4.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    attach = VisualAttachment("visual:p", linear.panel_id, linear.id, interpolation="data")
    single_panel_scene(id="scene:s", view2d=linear, visuals=(visual,), attachments=(attach,))
    ndc = replace(visual, coordinate_space=CoordinateSpace.NDC)
    with pytest.raises(CoordTransformError) as error:
        single_panel_scene(
            id="scene:s",
            view2d=linear,
            visuals=(ndc,),
            attachments=(VisualAttachment("visual:p", linear.panel_id, interpolation="data"),),
        )
    assert error.value.code is CoordTransformDiagnosticCode.INTERPOLATION_INVALID
