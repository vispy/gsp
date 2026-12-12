"""ARCH-AXES-2 stage 5: twin domains, sides and secondary converters (GSP-VIEW-021, GSP-SCENE-053..055)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
from gsp.protocol import (
    AXES2_CAPABILITIES,
    GUIDE_AXIS_SIDES_CAPABILITY,
    VIEW2D_MULTI_AXIS_CAPABILITY,
    VIEW2D_SECONDARY_AXIS_CAPABILITY,
    AspectPolicy,
    Axes2DiagnosticCode,
    Axes2Error,
    AxisConverter,
    AxisConverterError,
    AxisDimension,
    AxisDomain,
    AxisGuide,
    AxisScale,
    AxisSide,
    ConverterStep,
    ConverterStepKind,
    CoordinateSpace,
    LogicalPixelRect,
    PointVisual,
    TickSpec,
    TickSpecKind,
    VisualAttachment,
    axes2_required_capabilities,
    domain_to_primary,
    navigate_axis_domains,
    negotiate_axes2_capabilities,
    pan_view2d,
    primary_to_domain,
    scene_uses_axes2,
    secondary_guide_range,
    zoom_view2d_about,
)

from conformance.axes2_support import (
    DEG_TO_RAD,
    axes2_guides,
    axes2_scene,
    axes2_view,
    twin_domain,
)

FIXTURES = Path(__file__).resolve().parents[3] / "conformance" / "fixtures" / "axes2"


def _code(error: pytest.ExceptionInfo[BaseException]) -> str:
    return str(error.value).split(":", 1)[0]


# ---------------------------------------------------------------------------------------------
# Converters (GSP-SCENE-054)
# ---------------------------------------------------------------------------------------------

CHAINS = {
    "deg_to_rad": (ConverterStep.affine(math.pi / 180.0),),
    "celsius_to_fahrenheit": (ConverterStep.affine(1.8, 32.0),),
    "reciprocal": (ConverterStep.reciprocal(1.0),),
    "log10": (ConverterStep.log10(),),
    "exp10_of_affine": (ConverterStep.affine(0.5, -1.0), ConverterStep.exp10()),
    "affine_reciprocal_affine": (
        ConverterStep.affine(2.0, 1.0),
        ConverterStep.reciprocal(3.0),
        ConverterStep.affine(-1.0, 4.0),
    ),
    "four_steps": (
        ConverterStep.affine(1.0, 5.0),
        ConverterStep.log10(),
        ConverterStep.affine(2.0, 0.0),
        ConverterStep.exp10(),
    ),
}


@pytest.mark.parametrize("name", sorted(CHAINS))
def test_converter_round_trip_meets_the_f4_bound(name):
    converter = AxisConverter(CHAINS[name])
    x = np.concatenate([np.geomspace(1e-3, 1e3, 200), [0.37, 7.25, 123.0]])
    y = converter.forward(x)
    ok = np.isfinite(y)
    assert ok.sum() > 150
    back = converter.inverse(y[ok])
    assert np.all(np.abs(back - x[ok]) <= 1e-12 * np.maximum(np.abs(x[ok]), 1.0) * 10)
    assert converter.forward(2.0) == float(converter.forward(np.array([2.0]))[0])


def test_converter_values_and_undefined_points_match_the_registry():
    assert DEG_TO_RAD.forward(180.0) == pytest.approx(math.pi, rel=1e-15)
    recip = AxisConverter((ConverterStep.reciprocal(),))
    out = recip.forward(np.array([0.0, 4.0]))
    assert math.isnan(out[0]) and out[1] == 0.25
    log = AxisConverter((ConverterStep.log10(),))
    assert np.isnan(log.forward(np.array([-1.0, 0.0]))).all() and log.forward(100.0) == 2.0
    exp = AxisConverter((ConverterStep.exp10(),))
    assert exp.forward(2.0) == 100.0 and math.isnan(exp.inverse(-3.0))


def test_converter_interval_is_none_where_a_step_is_undefined():
    recip = AxisConverter((ConverterStep.reciprocal(),))
    assert recip.map_interval((-1.0, 1.0)) is None
    assert recip.map_interval((0.0, 2.0)) is None
    assert recip.map_interval((1.0, 4.0)) == (1.0, 0.25)  # parent orientation kept
    log = AxisConverter((ConverterStep.affine(1.0, -5.0), ConverterStep.log10()))
    assert log.map_interval((6.0, 105.0)) == pytest.approx((0.0, 2.0))
    assert log.map_interval((4.0, 105.0)) is None
    assert DEG_TO_RAD.map_interval((360.0, 0.0)) == pytest.approx((2 * math.pi, 0.0))


@pytest.mark.parametrize(
    "steps, match",
    [
        ((), "1 to 4 steps"),
        ((ConverterStep.affine(1.0),) * 5, "1 to 4 steps"),
        ("affine", "sequence"),
        ((("affine", (1.0, 0.0)),), "ConverterStep values"),
    ],
)
def test_converter_chain_negatives(steps, match):
    with pytest.raises(AxisConverterError, match=match) as error:
        AxisConverter(steps)
    assert _code(error) == "GSP_GUIDE_CONVERTER_INVALID"


@pytest.mark.parametrize(
    "kind, params, match",
    [
        ("affine", (0.0, 1.0), "nonzero factor"),
        ("reciprocal", (0.0,), "nonzero factor"),
        ("affine", (1.0,), "takes 2 parameters"),
        ("log10", (1.0,), "takes 0 parameters"),
        ("affine", (math.inf, 0.0), "finite"),
        ("affine", (True, 0.0), "real number"),
        ("sqrt", (), "unknown converter step"),
        ("exp10", "ab", "sequence"),
    ],
)
def test_converter_step_negatives(kind, params, match):
    with pytest.raises(AxisConverterError, match=match):
        ConverterStep(kind, params)


def test_converter_serialization_is_strict_and_round_trips():
    for steps in CHAINS.values():
        converter = AxisConverter(steps)
        data = json.loads(json.dumps(converter.to_dict()))
        assert AxisConverter.from_dict(data) == converter
    good = AxisConverter(CHAINS["log10"]).to_dict()
    for bad in (
        {**good, "extra": 1},
        {**good, "schema": "gsp.axis_converter.v2"},
        {**good, "steps": "log10"},
        {**good, "steps": [{"kind": "log10"}]},
        {**good, "steps": [{"kind": "log10", "params": [], "x": 1}]},
        {**good, "steps": [{"kind": "log10", "params": "x"}]},
    ):
        with pytest.raises(AxisConverterError):
            AxisConverter.from_dict(bad)
    assert ConverterStepKind.AFFINE.value == "affine"


# ---------------------------------------------------------------------------------------------
# Domains and sides (GSP-VIEW-021, GSP-SCENE-053)
# ---------------------------------------------------------------------------------------------


def test_axis_domain_validates_and_round_trips():
    view = axes2_view()
    domain = twin_domain(view)
    assert domain.scaled_range == (0.0, 4.0)
    assert AxisDomain.from_dict(json.loads(json.dumps(domain.to_dict()))) == domain
    flipped = twin_domain(view, range=(1e4, 1.0))
    assert flipped.range == (1e4, 1.0)
    linear = twin_domain(view, scale=AxisScale(), range=(-5, 5))
    assert AxisDomain.from_dict(linear.to_dict()) == linear and linear.range == (-5.0, 5.0)
    for overrides, match in (
        (dict(range=(0.0, 10.0)), "positive range"),
        (dict(range=(1.0, 1.0)), "endpoints must differ"),
        (dict(range=(1.0, math.nan)), "finite"),
        (dict(range=(1.0,)), "two values"),
        (dict(range="ab"), "two values"),
        (dict(range=(True, 2.0)), "real number"),
        (dict(dimension="z"), "unknown dimension"),
        (dict(scale="log"), "AxisScale"),
    ):
        with pytest.raises(Axes2Error, match=match) as error:
            twin_domain(view, **overrides)
        assert error.value.code is Axes2DiagnosticCode.DOMAIN_INVALID
    data = domain.to_dict()
    for bad in (
        {**data, "x": 1},
        {**data, "schema": "gsp.axis_domain.v0"},
        {**data, "range": "1,2"},
        {**data, "scale": {"kind": "log"}},
        {**data, "scale": {**data["scale"], "kind": "logit"}},
    ):
        with pytest.raises(Axes2Error):
            AxisDomain.from_dict(bad)


def test_sides_follow_the_dimension():
    assert AxisGuide("g", "v", AxisDimension.X, AxisSide.TOP).side is AxisSide.TOP
    assert AxisGuide("g", "v", AxisDimension.Y, AxisSide.RIGHT).side is AxisSide.RIGHT
    for dimension, side in (
        (AxisDimension.X, AxisSide.LEFT),
        (AxisDimension.X, AxisSide.RIGHT),
        (AxisDimension.Y, AxisSide.TOP),
        (AxisDimension.Y, AxisSide.BOTTOM),
    ):
        with pytest.raises(ValueError, match="GSP_GUIDE_SIDE_INVALID"):
            AxisGuide("g", "v", dimension, side)
    with pytest.raises(TypeError, match="AxisConverter"):
        AxisGuide("g", "v", AxisDimension.X, AxisSide.TOP, converter="deg")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AxisGuide("g", "v", AxisDimension.X, AxisSide.TOP, domain_id="bad id")


# ---------------------------------------------------------------------------------------------
# Scene validation
# ---------------------------------------------------------------------------------------------


def test_canonical_scene_is_valid_and_needs_all_three_capabilities():
    scene = axes2_scene()
    assert scene_uses_axes2(scene)
    assert axes2_required_capabilities(scene) == AXES2_CAPABILITIES
    refusals = negotiate_axes2_capabilities(scene, (VIEW2D_MULTI_AXIS_CAPABILITY,))
    assert [r.split(":")[0] for r in refusals] == [
        "GSP_GUIDE_SECONDARY_AXIS_NOT_SUPPORTED",
        "GSP_GUIDE_AXIS_SIDE_NOT_SUPPORTED",
    ]
    assert negotiate_axes2_capabilities(scene, AXES2_CAPABILITIES) == ()


def test_capabilities_are_required_one_feature_at_a_time():
    side_only = axes2_scene(domain=False, secondary=False, x_side=AxisSide.TOP)
    assert axes2_required_capabilities(side_only) == (GUIDE_AXIS_SIDES_CAPABILITY,)
    secondary_only = axes2_scene(domain=False)
    assert axes2_required_capabilities(secondary_only) == (
        VIEW2D_SECONDARY_AXIS_CAPABILITY,
        GUIDE_AXIS_SIDES_CAPABILITY,
    )
    twin_only = axes2_scene(secondary=False, twin_guide=False)
    assert axes2_required_capabilities(twin_only) == (
        VIEW2D_MULTI_AXIS_CAPABILITY,
        GUIDE_AXIS_SIDES_CAPABILITY,
    )
    plain = axes2_scene(domain=False, secondary=False)
    assert not scene_uses_axes2(plain) and axes2_required_capabilities(plain) == ()


def _scene_with(**changes):
    view = changes.pop("view", axes2_view())
    domain = changes.pop("domain", twin_domain(view))
    guides = changes.pop("guides", None)
    return axes2_scene(view=view, domain=domain, guides=guides, **changes)


def _expect(code: Axes2DiagnosticCode, build, match: str | None = None) -> None:
    with pytest.raises(ValueError, match=match) as error:
        build()
    assert str(error.value).startswith(code.value), str(error.value)


def test_domain_and_binding_negatives():
    view = axes2_view()
    domain = twin_domain(view)
    _expect(
        Axes2DiagnosticCode.DOMAIN_UNKNOWN,
        lambda: _scene_with(domain=twin_domain(view, view_id="view:other")),
        "unknown View2D",
    )
    _expect(
        Axes2DiagnosticCode.DOMAIN_ASPECT,
        lambda: _scene_with(
            view=axes2_view(aspect_policy=AspectPolicy.EQUAL),
            domain=twin_domain(axes2_view()),
        ),
    )
    scene = axes2_scene()
    unknown_binding = replace(scene.attachments[1], y_domain_id="domain:none")
    _expect(
        Axes2DiagnosticCode.DOMAIN_UNKNOWN,
        lambda: replace(scene, attachments=(scene.attachments[0], unknown_binding)),
    )
    wrong_dimension = replace(scene.attachments[1], y_domain_id=None, x_domain_id=domain.id)
    _expect(
        Axes2DiagnosticCode.DOMAIN_UNKNOWN,
        lambda: replace(scene, attachments=(scene.attachments[0], wrong_dimension)),
        "not a x domain",
    )
    ndc = PointVisual(
        "visual:ndc",
        np.zeros((1, 2)),
        colors=np.full((1, 4), 255, dtype=np.uint8),
        coordinate_space=CoordinateSpace.NDC,
    )
    _expect(
        Axes2DiagnosticCode.DOMAIN_UNKNOWN,
        lambda: replace(
            scene,
            visuals=(*scene.visuals, ndc),
            attachments=(
                *scene.attachments,
                VisualAttachment("visual:ndc", "panel:main", None, y_domain_id=domain.id),
            ),
        ),
        "without a View2D",
    )
    _expect(
        Axes2DiagnosticCode.DOMAIN_INVALID,
        lambda: replace(scene, axis_domains=(replace(domain, id="guide:x"),)),
        "not unique",
    )
    with pytest.raises(TypeError, match="AxisDomain"):
        replace(scene, axis_domains=("domain",))


def test_limit_and_side_negatives():
    view = axes2_view()
    domain = twin_domain(view)
    guides = axes2_guides(view, domain)
    second_twin = replace(domain, id="domain:y3")
    _expect(
        Axes2DiagnosticCode.DOMAIN_LIMIT,
        lambda: replace(axes2_scene(), axis_domains=(domain, second_twin)),
        "more than one twin",
    )
    # A secondary Y axis next to the Y twin: two extra axes on one dimension.
    secondary_y = AxisGuide(
        "guide:y3", view.id, AxisDimension.Y, AxisSide.LEFT, converter=DEG_TO_RAD
    )
    _expect(
        Axes2DiagnosticCode.DOMAIN_LIMIT,
        lambda: _scene_with(guides=(*guides, secondary_y)),
        "extra y axes",
    )
    secondary_on_twin = replace(secondary_y, domain_id=domain.id, side=AxisSide.RIGHT)
    _expect(
        Axes2DiagnosticCode.DOMAIN_LIMIT,
        lambda: _scene_with(guides=(*guides[:2], guides[3], secondary_on_twin, guides[2])),
    )
    no_twin_guide = (*guides[:2], guides[3])
    _expect(
        Axes2DiagnosticCode.DOMAIN_LIMIT,
        lambda: _scene_with(guides=(*no_twin_guide, replace(secondary_y, side=AxisSide.RIGHT))),
        "extra y axes",
    )
    two_twin_guides = (*guides, replace(guides[2], id="guide:y2b", side=AxisSide.LEFT))
    _expect(Axes2DiagnosticCode.DOMAIN_LIMIT, lambda: _scene_with(guides=two_twin_guides))
    twin_on_left = replace(guides[2], side=AxisSide.LEFT)
    _expect(
        Axes2DiagnosticCode.SIDE_DUPLICATE,
        lambda: _scene_with(guides=(guides[0], guides[1], twin_on_left, guides[3])),
    )
    # A twin without a guide still owns the right side.
    right_primary = replace(guides[1], side=AxisSide.RIGHT)
    assert _scene_with(guides=(guides[0], right_primary, guides[3])).axis_domains
    secondary_bottom = replace(guides[3], side=AxisSide.BOTTOM)
    _expect(
        Axes2DiagnosticCode.SIDE_DUPLICATE,
        lambda: _scene_with(guides=(*guides[:3], secondary_bottom)),
    )


def test_twin_guide_ticks_follow_the_twin_scale_and_secondary_ticks_are_bounded():
    view = axes2_view()
    domain = twin_domain(view)
    guides = axes2_guides(view, domain)
    linear_ticks = replace(guides[2], tick_spec=TickSpec())
    with pytest.raises(ValueError, match="GSP_VIEW2D_UNSUPPORTED_SCALE"):
        _scene_with(guides=(*guides[:2], linear_ticks, guides[3]))
    # Log ticks are fine on the log twin even though the primary Y axis is linear.
    assert _scene_with(guides=guides).axis_guides[2].tick_spec.kind is TickSpecKind.AUTO_LOG_V1
    log_secondary = replace(guides[3], tick_spec=TickSpec(kind=TickSpecKind.AUTO_LOG_V1))
    _expect(
        Axes2DiagnosticCode.CONVERTER_INVALID,
        lambda: _scene_with(guides=(*guides[:3], log_secondary)),
    )
    explicit = replace(
        guides[3],
        tick_spec=TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(0.0, math.pi)),
    )
    assert _scene_with(guides=(*guides[:3], explicit)).axis_guides[3].converter is DEG_TO_RAD
    unknown_parent = replace(guides[3], domain_id="domain:nope")
    _expect(
        Axes2DiagnosticCode.DOMAIN_UNKNOWN,
        lambda: _scene_with(guides=(*guides[:3], unknown_parent)),
    )


def test_plain_scenes_keep_their_existing_rules():
    view = axes2_view()
    legacy = (
        AxisGuide("guide:a", view.id, AxisDimension.X, AxisSide.BOTTOM),
        AxisGuide("guide:b", view.id, AxisDimension.X, AxisSide.BOTTOM),
    )
    scene = axes2_scene(domain=False, guides=legacy)
    assert not scene.axis_domains and len(scene.axis_guides) == 2


# ---------------------------------------------------------------------------------------------
# Value maps and the F6 navigation rule
# ---------------------------------------------------------------------------------------------


def _normalized(view, domain, values):
    c, d = domain.scaled_range
    return (np.asarray(domain.scale.forward(values)) - c) / (d - c)


def test_domain_maps_are_exact_inverses():
    view = axes2_view()
    domain = twin_domain(view)
    values = np.geomspace(1.0, 1e4, 33)
    primary = domain_to_primary(view, domain, values)
    assert primary[0] == pytest.approx(0.0) and primary[-1] == pytest.approx(10.0)
    assert primary[16] == pytest.approx(5.0)  # 100 is half way in log space
    assert np.allclose(primary_to_domain(view, domain, primary), values, rtol=1e-13)
    log_primary = axes2_view(y_scale=AxisScale.log(), y_range=(1e-2, 1e2))
    linear_twin = twin_domain(log_primary, scale=AxisScale(), range=(-1.0, 1.0))
    assert domain_to_primary(log_primary, linear_twin, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("twin_scale", ["log", "linear"])
def test_navigation_moves_every_domain_by_the_same_pixels(twin_scale):
    view = axes2_view()
    domain = (
        twin_domain(view)
        if twin_scale == "log"
        else twin_domain(view, scale=AxisScale(), range=(-50.0, 50.0))
    )
    values = np.linspace(*sorted(domain.range), 17)
    rect = LogicalPixelRect(0.0, 0.0, 640.0, 480.0)
    panned = pan_view2d(view, rect, 83.0, -50.0)
    zoomed = zoom_view2d_about(panned, rect, (200.0, 300.0), 1.7, 0.4)
    for after in (panned, zoomed):
        (moved,) = navigate_axis_domains(view, after, (domain,))
        a, b = view.scaled_y_range
        a2, b2 = after.scaled_y_range
        s0, s1 = (a2 - a) / (b - a), (b2 - a) / (b - a)
        before_u = _normalized(view, domain, values)
        after_u = _normalized(after, moved, values)
        # The same affine map of normalized coordinates as the primary range.
        assert np.allclose(after_u, (before_u - s0) / (s1 - s0), atol=1e-12)
        primary_values = domain_to_primary(view, domain, values)
        assert np.allclose(
            domain_to_primary(after, moved, values), primary_values, rtol=1e-12, atol=1e-12
        )
    other = twin_domain(axes2_view(id="view:other"), view_id="view:other")
    assert navigate_axis_domains(view, panned, (other,)) == (other,)
    with pytest.raises(ValueError, match="same view"):
        navigate_axis_domains(view, axes2_view(id="view:other"), (domain,))


def test_valid_intervals_cut_each_singular_set_out_of_the_parent_range():
    from gsp.protocol import secondary_guide_intervals

    recip = AxisConverter((ConverterStep.reciprocal(1.0),))
    assert recip.valid_intervals((-2.0, 8.0)) == ((-2.0, 0.0), (0.0, 8.0))
    assert recip.valid_intervals((1.0, 4.0)) == ((1.0, 4.0),)
    log = AxisConverter((ConverterStep.log10(),))
    assert log.valid_intervals((0.0, 100.0)) == ((0.0, 100.0),)  # 0 is a singular end
    assert log.valid_intervals((-5.0, -1.0)) == ()
    # The singular point maps back through the preceding affine step: 3 - x = 0.
    chain = AxisConverter((ConverterStep.affine(-1.0, 3.0), ConverterStep.reciprocal(2.0)))
    assert chain.valid_intervals((0.0, 10.0)) == ((0.0, 3.0), (3.0, 10.0))
    chain_log = AxisConverter((ConverterStep.affine(-1.0, 3.0), ConverterStep.log10()))
    assert chain_log.valid_intervals((0.0, 10.0)) == ((0.0, 3.0),)
    scene = axes2_scene()
    guide = replace(scene.axis_guides[3], converter=recip)
    assert secondary_guide_intervals(axes2_view(x_range=(-2.0, 8.0)), guide) == (
        (-2.0, 0.0),
        (0.0, 8.0),
    )


def test_partial_secondary_ticks_the_widest_valid_piece_like_native_datoviz():
    """Native AX2-04 policy (Datoviz 73bf9347a): widest piece, 12 px from singular values."""
    from gsp.protocol import CONVERTER_SINGULAR_EXCLUSION_PX, secondary_guide_tick_piece

    assert CONVERTER_SINGULAR_EXCLUSION_PX == 12.0
    scene = axes2_scene()
    base = scene.axis_guides[3]
    recip = replace(base, converter=AxisConverter((ConverterStep.reciprocal(1.0),)))
    log = replace(base, converter=AxisConverter((ConverterStep.log10(),)))

    def piece(guide, x_range, **kw):
        view = axes2_view(x_range=x_range, **kw)
        return secondary_guide_tick_piece(view, guide, plot_extent_px=400.0)

    # 1/x over [-2, 8]: gap 12 * 10 / 400 = 0.3 scaled units; the positive side is wider.
    assert piece(recip, (-2.0, 8.0)) == pytest.approx((0.3, 8.0))
    # 1/x over [-8, 1]: the negative side wins and keeps the visible end untrimmed.
    assert piece(recip, (-8.0, 1.0)) == pytest.approx((-8.0, -0.27))
    # log10 from 0: the visible end at 0 is singular, so it moves inward too.
    assert piece(log, (0.0, 100.0)) == pytest.approx((3.0, 100.0))
    # log10 over negatives only: no valid piece (spine only).
    assert piece(log, (-5.0, -1.0)) is None
    # Fully defined: the whole visible range, untrimmed.
    assert piece(recip, (1.0, 4.0)) == pytest.approx((1.0, 4.0))
    # A log parent measures the gap in its scaled (decade) coordinate.
    lo, hi = piece(recip, (0.01, 100.0), x_scale=AxisScale.log())
    assert (lo, hi) == pytest.approx((0.01, 100.0))
    # The singular value maps back through an affine step: 3 - x = 0 at x = 3.
    chain = replace(
        base,
        converter=AxisConverter((ConverterStep.affine(-1.0, 3.0), ConverterStep.reciprocal(2.0))),
    )
    assert piece(chain, (0.0, 10.0)) == pytest.approx((3.3, 10.0))


def test_secondary_range_follows_the_parent_and_is_none_when_partly_undefined():
    scene = axes2_scene()
    view = scene.views2d[0]
    guide = scene.axis_guides[3]
    assert secondary_guide_range(view, guide) == pytest.approx((0.0, 2 * math.pi))
    recip = replace(guide, converter=AxisConverter((ConverterStep.reciprocal(),)))
    assert secondary_guide_range(view, recip) is None  # the parent range spans 0
    shifted = axes2_view(x_range=(1.0, 4.0))
    assert secondary_guide_range(shifted, recip) == pytest.approx((1.0, 0.25))


# ---------------------------------------------------------------------------------------------
# Record fixtures
# ---------------------------------------------------------------------------------------------


def test_record_fixtures_round_trip_or_fail_with_their_code():
    cases = json.loads((FIXTURES / "record_cases.json").read_text())
    assert len(cases) >= 16
    seen = {"positive": 0, "negative": 0}
    for case in cases:
        record = {"axis_domain": AxisDomain, "axis_converter": AxisConverter}[case["record"]]
        if case["expect"] == "valid":
            value = record.from_dict(case["data"])
            assert value.to_dict() == case["data"], case["name"]
            seen["positive"] += 1
        else:
            with pytest.raises(ValueError) as error:
                record.from_dict(case["data"])
            assert str(error.value).startswith(case["expect"]), (case["name"], str(error.value))
            seen["negative"] += 1
    assert seen["positive"] >= 6 and seen["negative"] >= 10


def test_layout_capability_view2d_axes_field() -> None:
    from gsp.protocol.capabilities import LayoutCapability

    assert LayoutCapability().view2d_axes == ()
    cap = LayoutCapability(view2d_axes=list(AXES2_CAPABILITIES))  # type: ignore[arg-type]
    assert cap.view2d_axes == AXES2_CAPABILITIES
    with pytest.raises(ValueError, match="view2d_axes"):
        LayoutCapability(view2d_axes=("",))
