"""ARCH-POLAR-1 P6 core: PolarAxisGuide records, scene rules, negotiation and layout reference.

GSP-SCENE-059 / ADR-0045.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
from gsp.protocol import (
    GUIDE_POLAR_CAPABILITY,
    TRANSFORM_POLAR_CAPABILITY,
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisScale,
    AxisSide,
    CoordinateTransform,
    LogicalPixelRect,
    PolarAxisGuide,
    PolarGuideDiagnosticCode,
    PolarGuideError,
    PolarGuideMetrics,
    StrokeDash,
    TickDirection,
    TickSpec,
    TickSpecKind,
    format_theta,
    negotiate_polar_guide_capabilities,
    negotiate_xform_capabilities,
    plane_to_plot_px,
    polar_frame,
    polar_guide_for_view,
    polar_guide_layout,
    polar_guide_required_capabilities,
    polar_overflow_reserve,
    projected_box_ratio,
    resolve_polar_guide_layout,
    view_project,
)
from gsp.protocol.capabilities import LayoutCapability

from conformance.axes2_support import axes2_scene, axes2_view
from conformance.polar_support import (
    STYLE,
    explicit_guide,
    full_view,
    guide,
    guide_scene,
    log_guide,
    log_view,
    negative_origin_view,
    sector_guide_view,
    styled_guide,
)
from conformance.xform_support import polar_scene

FIXTURES = Path(__file__).resolve().parents[3] / "conformance" / "fixtures" / "polar"
METRICS = PolarGuideMetrics(font_size_px=13.0, tick_gap_px=5.0, spine_width_px=1.0)
PLOT = LogicalPixelRect(40.0, 30.0, 400.0, 400.0)


def measure(text: str) -> tuple[float, float]:
    """A deterministic monospace measure: 7 px per character, 12 px tall."""
    return 7.0 * len(text), 12.0


# ---------------------------------------------------------------------------------------------
# Records and serialization
# ---------------------------------------------------------------------------------------------


def test_guide_defaults_follow_matplotlib_polar_axes():
    value = guide()
    assert value.theta_ticks == TickSpec() and value.r_ticks == TickSpec()
    assert value.rlabel_position_rad == pytest.approx(math.radians(22.5))
    assert value.theta_grid_visible and value.r_grid_visible
    assert value.style == AxisGuideStyle()
    with pytest.raises(FrozenInstanceError):
        value.rlabel_position_rad = 0.0  # type: ignore[misc]


def test_record_fixture_cases_round_trip_or_refuse_by_code():
    cases = json.loads((FIXTURES / "guide_record_cases.json").read_text())
    positive = negative = 0
    for case in cases:
        if case["expect"] == "valid":
            value = PolarAxisGuide.from_dict(case["data"])
            assert value.to_dict() == case["data"], case["name"]
            assert json.loads(json.dumps(value.to_dict())) == case["data"]
            positive += 1
        else:
            with pytest.raises(ValueError) as error:
                PolarAxisGuide.from_dict(case["data"])
            assert str(error.value).startswith(case["expect"]), (case["name"], str(error.value))
            negative += 1
    assert positive >= 10 and negative >= 30


@pytest.mark.parametrize("factory", [guide, explicit_guide, styled_guide, log_guide])
def test_records_round_trip_exactly(factory):
    value = factory()
    data = value.to_dict()
    assert PolarAxisGuide.from_dict(json.loads(json.dumps(data))) == value


@pytest.mark.parametrize(
    ("style", "field"),
    [
        (AxisGuideStyle(axis_label_font_size_px=12.0), "axis_label_font_size_px"),
        (AxisGuideStyle(axis_label_padding_px=2.0), "axis_label_padding_px"),
        (AxisGuideStyle(guide_margin_px=2.0), "guide_margin_px"),
        (AxisGuideStyle(tick_length_px=3.0), "tick_length_px"),
        (AxisGuideStyle(tick_width_px=1.0), "tick_width_px"),
        (AxisGuideStyle(tick_rgba=(0.0, 0.0, 0.0, 1.0)), "tick_rgba"),
        (AxisGuideStyle(minor_tick_length_px=1.0), "minor_tick_length_px"),
        (AxisGuideStyle(tick_dash=StrokeDash((2.0, 2.0))), "tick_dash"),
        (AxisGuideStyle(spine_dash=StrokeDash((2.0, 2.0))), "spine_dash"),
        (AxisGuideStyle(tick_direction=TickDirection.IN), "tick_direction"),
    ],
)
def test_style_fields_without_polar_meaning_are_refused_by_name(style, field):
    with pytest.raises(PolarGuideError) as error:
        guide(style=style)
    assert error.value.code is PolarGuideDiagnosticCode.STYLE_UNSUPPORTED
    assert field in str(error.value)


def test_python_only_record_errors_are_named():
    with pytest.raises(PolarGuideError, match="GSP_POLAR_GUIDE_TICKS_INVALID.*minor"):
        guide(r_ticks=TickSpec.auto_log())  # minor_visible=True by default
    with pytest.raises(PolarGuideError, match="GSP_POLAR_GUIDE_TICKS_INVALID.*finite"):
        guide(r_ticks=TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(1.0, math.inf)))
    with pytest.raises(PolarGuideError, match="RECORD_INVALID.*TickSpec"):
        guide(theta_ticks="auto")  # type: ignore[arg-type]
    with pytest.raises(PolarGuideError, match="RECORD_INVALID.*AxisGuideStyle"):
        guide(style={})  # type: ignore[arg-type]
    with pytest.raises(PolarGuideError, match="rlabel_position_rad"):
        guide(rlabel_position_rad=math.nan)
    with pytest.raises(ValueError):
        guide(id="not an id")


# ---------------------------------------------------------------------------------------------
# Scene rules, default identity and negotiation
# ---------------------------------------------------------------------------------------------


def test_scenes_without_guides_keep_their_identity():
    scene = polar_scene()
    assert scene.polar_axis_guides == ()
    assert polar_guide_required_capabilities(scene) == ()
    assert negotiate_polar_guide_capabilities(scene, ()) == ()
    assert polar_guide_for_view(scene, "view:polar") is None
    assert axes2_scene().polar_axis_guides == ()


@pytest.mark.parametrize(
    "view",
    [full_view(), sector_guide_view(), negative_origin_view(), log_view()],
    ids=["full", "sector", "negative-origin", "log"],
)
def test_guides_attach_to_polar_projected_views(view):
    polar = log_guide(view.id) if view.y_scale.kind.value == "log" else guide(view.id)
    scene = guide_scene(view, polar)
    assert scene.polar_axis_guides == (polar,)
    assert polar_guide_for_view(scene, view.id) is polar
    assert polar_guide_required_capabilities(scene) == (GUIDE_POLAR_CAPABILITY,)


def test_guide_on_a_cartesian_view_is_refused():
    view = axes2_view()
    with pytest.raises(PolarGuideError) as error:
        axes2_scene().__class__(
            id="scene:x",
            panels=axes2_scene().panels,
            panel_layout=axes2_scene().panel_layout,
            views2d=(view,),
            polar_axis_guides=(guide(view.id),),
        )
    assert error.value.code is PolarGuideDiagnosticCode.GUIDE_VIEW


def test_scene_rules_refuse_atomically():
    scene = guide_scene()
    with pytest.raises(PolarGuideError, match="GSP_POLAR_GUIDE_VIEW"):
        replace(scene, polar_axis_guides=(guide("view:missing"),))
    with pytest.raises(PolarGuideError, match="GSP_POLAR_GUIDE_DUPLICATE"):
        replace(scene, polar_axis_guides=(guide(), guide(id="guide:second")))
    with pytest.raises(PolarGuideError, match="ids must be unique"):
        replace(scene, polar_axis_guides=(guide(), guide()))
    with pytest.raises(PolarGuideError, match="collides"):
        replace(scene, polar_axis_guides=(guide(id="visual:ring"),))
    with pytest.raises(TypeError, match="PolarAxisGuide"):
        replace(scene, polar_axis_guides=(guide().to_dict(),))
    assert scene.polar_axis_guides == (guide(),)


def test_radius_tick_kind_follows_the_radius_scale():
    with pytest.raises(PolarGuideError, match="auto-log-v1 radius ticks on a linear"):
        guide_scene(full_view(), log_guide())
    with pytest.raises(PolarGuideError, match="auto-linear-nice-v0 radius ticks on a log"):
        guide_scene(log_view(), guide())
    symlog = full_view(projection=CoordinateTransform.polar(), y_scale=AxisScale.symlog())
    with pytest.raises(PolarGuideError, match="auto-linear-nice-v0 radius ticks on a symlog"):
        guide_scene(symlog, guide())
    guide_scene(symlog, guide(r_ticks=TickSpec.auto_symlog()), with_data=False)
    with pytest.raises(PolarGuideError, match="explicit radius ticks lie outside the log"):
        guide_scene(
            log_view(),
            guide(r_ticks=TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(0.0, 10.0))),
        )


def test_cartesian_axis_guides_stay_refused_on_projected_views():
    with pytest.raises(ValueError, match="GSP_VIEW2D_PROJECTED_GUIDE.*PolarAxisGuide"):
        polar_scene(
            axis_guides=(AxisGuide("guide:x", "view:polar", AxisDimension.X, AxisSide.BOTTOM),)
        )


def test_negotiation_names_each_missing_capability():
    scene = guide_scene()
    assert negotiate_polar_guide_capabilities(scene, ()) == (
        "GSP_POLAR_GUIDE_UNSUPPORTED: backend lacks guide.polar.v1",
    )
    assert negotiate_polar_guide_capabilities(scene, (GUIDE_POLAR_CAPABILITY,)) == ()
    # The guide never relaxes the projection capability.
    assert negotiate_xform_capabilities(scene, (GUIDE_POLAR_CAPABILITY,)) == (
        "GSP_VIEW2D_TRANSFORM_UNSUPPORTED: backend lacks transform.polar.v1",
    )
    assert negotiate_xform_capabilities(scene, (TRANSFORM_POLAR_CAPABILITY,)) == ()
    caps = LayoutCapability(view2d_projected_guides=[GUIDE_POLAR_CAPABILITY])
    assert caps.view2d_projected_guides == (GUIDE_POLAR_CAPABILITY,)
    with pytest.raises(ValueError, match="view2d_projected_guides"):
        LayoutCapability(view2d_projected_guides=("",))


# ---------------------------------------------------------------------------------------------
# Layout reference: ticks, formatter, labels, geometry, reserves
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("span", "theta", "text"),
    [
        (360.0, 0.0, "0°"),
        (360.0, math.pi / 4.0, "45°"),
        (90.0, -1e-14, "0°"),
        (2.0, 0.0175, "1.0°"),
    ],
)
def test_theta_formatter_matches_matplotlib(span, theta, text):
    assert format_theta(theta, span) == text


def test_theta_formatter_digits_match_matplotlib_theta_formatter():
    matplotlib = pytest.importorskip("matplotlib.projections.polar")
    formatter = matplotlib.ThetaFormatter()

    class _Axis:
        def __init__(self, span):
            self.span = span

        def get_view_interval(self):
            return (0.0, math.radians(self.span))

    for span in (360.0, 90.0, 20.0, 5.0, 2.0, 0.5):
        formatter.axis = _Axis(span)
        for degrees in (0.0, 0.25, 1.0, 45.0, 123.5):
            theta = math.radians(degrees)
            assert format_theta(theta, span) == formatter(theta), (span, degrees)


def test_full_circle_angle_ticks_are_every_45_degrees_from_the_minimum():
    layout = polar_guide_layout(full_view(), guide(), PLOT, measure, METRICS)
    assert layout.theta_ticks.values == pytest.approx([k * math.pi / 4.0 for k in range(8)])
    assert layout.theta_ticks.labels == tuple(f"{45 * k}°" for k in range(8))
    shifted = full_view(x_range=(0.5, 0.5 + 2.0 * math.pi))
    values = polar_guide_layout(shifted, guide(), PLOT, measure, METRICS).theta_ticks.values
    assert values[0] == pytest.approx(0.5)


def test_crowded_full_circle_labels_thin_by_stride():
    tiny = LogicalPixelRect(0.0, 0.0, 60.0, 60.0)
    roomy = polar_guide_layout(full_view(), guide(), tiny, lambda t: (20.0, 10.0), METRICS)
    assert len(roomy.theta_ticks.values) == 8
    crowded = polar_guide_layout(full_view(), guide(), tiny, lambda t: (90.0, 40.0), METRICS)
    assert len(crowded.theta_ticks.values) in (2, 4)
    assert crowded.theta_ticks.values[0] == 0.0
    explicit = polar_guide_layout(
        full_view(), explicit_guide(), tiny, lambda t: (60.0, 30.0), METRICS
    )
    assert explicit.theta_ticks.labels == ("N", "E", "S", "W")  # explicit ticks never thin


def test_sector_angle_ticks_use_degree_nice_steps():
    view = sector_guide_view()
    layout = polar_guide_layout(view, guide(), PLOT, measure, METRICS)
    degrees = [round(math.degrees(v), 9) for v in layout.theta_ticks.values]
    assert degrees and all(30.0 <= d <= 120.0 for d in degrees)
    steps = np.diff(degrees)
    assert np.allclose(steps, steps[0]) and steps[0] in (10.0, 20.0, 25.0, 50.0)
    assert layout.theta_ticks.labels == tuple(f"{d:.0f}°" for d in degrees)


def test_radius_ticks_follow_the_drawn_radius_and_origin_rule():
    full = polar_guide_layout(full_view(), guide(), PLOT, measure, METRICS)
    assert full.r_ticks.values == (2.0, 4.0, 6.0, 8.0, 10.0)
    # A sector keeps the tick at the origin; a hole-free full circle drops it.
    sector = polar_guide_layout(sector_guide_view(), guide(), PLOT, measure, METRICS)
    assert sector.r_ticks.values[0] == 0.0
    no_hole = full_view(projection=CoordinateTransform.polar(), y_range=(0.0, 10.0))
    assert polar_guide_layout(no_hole, guide(), PLOT, measure, METRICS).r_ticks.values[0] == 2.0
    log = polar_guide_layout(log_view(), log_guide(), PLOT, measure, METRICS)
    assert log.r_ticks.values == (10.0, 100.0, 1000.0)
    assert log.r_ticks.labels == ("10¹", "10²", "10³")
    explicit = polar_guide_layout(full_view(), explicit_guide(), PLOT, measure, METRICS)
    assert explicit.r_ticks == type(explicit.r_ticks)((3.0, 6.0, 9.0), ("3", "6", "9"))


def test_angle_labels_sit_outside_the_spine_on_the_outward_normal():
    view = full_view()
    layout = polar_guide_layout(view, guide(), PLOT, measure, METRICS)
    frame = layout.frame
    pole = np.array(frame.pole_px)
    spine_px = (frame.rho_view) * frame.px_per_unit
    offset = METRICS.tick_gap_px + 0.5 * METRICS.spine_width_px
    for label, theta in zip(
        (lab for lab in layout.labels if lab.dimension is AxisDimension.X),
        layout.theta_ticks.values,
        strict=True,
    ):
        p = plane_to_plot_px(view, PLOT, view_project(view, [[theta, frame.r_view]]))[0]
        n = (p - pole) / np.hypot(*(p - pole))
        assert np.hypot(*(p - pole)) == pytest.approx(spine_px)
        x0, y0, x1, y1 = label.bounds
        # The box touches the anchor point (spine + offset) and lies beyond it.
        anchor = p + n * offset
        assert x0 - 1e-9 <= anchor[0] <= x1 + 1e-9 and y0 - 1e-9 <= anchor[1] <= y1 + 1e-9
        assert float(np.dot(np.array(label.center) - anchor, n)) >= -1e-9
    # Compass: 0° is straight up and 90° to the right (clockwise).
    by_text = {lab.text: lab for lab in layout.labels}
    assert by_text["0°"].center[0] == pytest.approx(pole[0])
    assert by_text["0°"].center[1] < pole[1]
    assert by_text["90°"].center[0] > pole[0]


def test_radius_labels_on_the_label_ray_or_outside_the_start_edge():
    view = full_view()
    polar = guide(rlabel_position_rad=math.radians(60.0))
    layout = polar_guide_layout(view, polar, PLOT, measure, METRICS)
    for label, r in zip(
        (lab for lab in layout.labels if lab.dimension is AxisDimension.Y),
        layout.r_ticks.values,
        strict=True,
    ):
        p = plane_to_plot_px(view, PLOT, view_project(view, [[math.radians(60.0), r]]))[0]
        x0, _, _, y1 = label.bounds
        assert (x0, y1) == pytest.approx((p[0], p[1]))  # bottom-left at the DATA point
    sector = sector_guide_view()
    sector_layout = polar_guide_layout(sector, guide(), PLOT, measure, METRICS)
    edge = plane_to_plot_px(sector, PLOT, view_project(sector, [[sector.x_range[0], 5.0]]))[0]
    inner = plane_to_plot_px(sector, PLOT, view_project(sector, [[1.0, 5.0]]))[0]
    for label in (lab for lab in sector_layout.labels if lab.dimension is AxisDimension.Y):
        # Outside the start edge: on the opposite side of the edge from the interior.
        e = edge - np.array(sector_layout.frame.pole_px)
        n = np.array([-e[1], e[0]])
        side = np.sign(np.dot(np.array(label.center) - edge, n))
        assert side == -np.sign(np.dot(inner - edge, n))


def test_geometry_rings_rays_and_spine_per_variant():
    full = polar_guide_layout(full_view(), guide(), PLOT, measure, METRICS)
    assert len(full.rays) == 8 and len(full.rings) == 5
    assert len(full.spine) == 2  # outer ring and the inner ring of the hole
    assert all(ray[0, 1] == 1.0 and ray[1, 1] == 10.0 for ray in full.rays)
    assert full.spine[0][0, 0] == 0.0 and full.spine[0][-1, 0] == pytest.approx(2.0 * math.pi)
    sector = polar_guide_layout(sector_guide_view(), guide(), PLOT, measure, METRICS)
    (outline,) = sector.spine
    assert outline[0].tolist() == [math.radians(30.0), 0.0]
    assert outline[-1].tolist() == [math.radians(120.0), 0.0]
    hidden = polar_guide_layout(
        full_view(), guide(theta_grid_visible=False, r_grid_visible=False), PLOT, measure, METRICS
    )
    assert hidden.rays == () and hidden.rings == ()
    none = polar_guide_layout(
        full_view(),
        guide(
            theta_ticks=TickSpec(kind=TickSpecKind.NONE), r_ticks=TickSpec(kind=TickSpecKind.NONE)
        ),
        PLOT,
        measure,
        METRICS,
    )
    assert none.labels == () and none.rays == () and none.rings == ()
    no_spine = polar_guide_layout(
        full_view(), guide(style=AxisGuideStyle(spine_width_px=0.0)), PLOT, measure, METRICS
    )
    assert no_spine.spine == ()


def test_negative_origin_draws_a_hole_and_keeps_all_ticks():
    view = negative_origin_view()
    frame = polar_frame(view, PLOT)
    assert frame.hole and frame.r_in == 0.0 and frame.r_origin == -4.0
    layout = polar_guide_layout(view, guide(), PLOT, measure, METRICS)
    assert layout.r_ticks.values[0] == 0.0  # the hole keeps the inner tick
    assert len(layout.spine) == 2


@pytest.mark.parametrize(
    "view",
    [full_view(), sector_guide_view(), negative_origin_view(), log_view()],
    ids=["full", "sector", "negative-origin", "log"],
)
def test_reserve_solver_fits_labels_inside_the_available_area(view):
    polar = log_guide(view.id) if view.y_scale.kind.value == "log" else guide(view.id)
    available = LogicalPixelRect(10.0, 20.0, 460.0, 360.0)
    plot, layout, reserve = resolve_polar_guide_layout(view, polar, available, measure, METRICS)
    assert plot.height / plot.width == pytest.approx(projected_box_ratio(view))
    x0, y0, x1, y1 = layout.bounds
    tol = 0.5 + 1e-9
    assert x0 >= available.x - tol and y0 >= available.y - tol
    assert x1 <= available.x + available.width + tol
    assert y1 <= available.y + available.height + tol
    assert all(band >= 0.0 for band in reserve)
    assert polar_overflow_reserve(layout) == pytest.approx(reserve, abs=0.5)


def test_layout_does_not_touch_source_records_and_is_deterministic():
    view, polar = full_view(), styled_guide()
    before = (view, polar.to_dict())
    first = resolve_polar_guide_layout(view, polar, PLOT, measure, METRICS)
    second = resolve_polar_guide_layout(view, polar, PLOT, measure, METRICS)
    assert (view, polar.to_dict()) == before
    assert first[0] == second[0] and first[2] == second[2]
    assert [lab.center for lab in first[1].labels] == [lab.center for lab in second[1].labels]
    assert polar.style == STYLE
