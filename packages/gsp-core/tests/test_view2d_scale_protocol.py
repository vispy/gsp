"""GSP-SCENE-029 per-axis View2D scales (contract C-SCALE)."""

import math

import numpy as np
import pytest

from gsp.protocol import (
    LOG_CLIP_SENTINEL,
    VIEW2D_SCALE_LOG_CAPABILITY,
    AxisDimension,
    AxisGuide,
    AxisScale,
    AxisScaleKind,
    AxisSide,
    ExplicitPanelLayoutV1,
    LayoutCapability,
    LogicalPixelRect,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    TickSpec,
    TickSpecKind,
    View2D,
    View2DLink,
    fixed_aspect_view_limits,
    pan_view2d,
    view2d_scale_capabilities,
    zoom_view2d_about,
)
from gsp import Scene

matplotlib_scale = pytest.importorskip("matplotlib.scale")

LOG = AxisScale.log()
PLOT = LogicalPixelRect(0.0, 0.0, 400.0, 300.0)


def _view(**kwargs):
    return View2D(id="v", panel_id="p", **kwargs)


def _mpl_transform(scale):
    from matplotlib.scale import LogTransform, SymmetricalLogTransform

    if scale.kind is AxisScaleKind.LOG:
        return LogTransform(scale.base, nonpositive=scale.nonpositive.value)
    return SymmetricalLogTransform(scale.base, scale.linthresh, scale.linscale)


@pytest.mark.parametrize(
    "scale",
    [
        AxisScale.log(),
        AxisScale.log(base=2),
        AxisScale.log(base=math.e),
        AxisScale.log(base=3.0),
        AxisScale.symlog(),
        AxisScale.symlog(base=2, linthresh=0.5, linscale=0.3),
    ],
)
def test_forward_and_inverse_match_matplotlib_transforms(scale):
    values = np.array([1e-300, 1e-12, 0.3, 1.0, 2.0, 7.5, 1e3, 1e300])
    if scale.kind is AxisScaleKind.SYMLOG:
        values = np.concatenate([-values, [0.0], values])
    reference = _mpl_transform(scale)
    assert scale.forward(values) == pytest.approx(reference.transform_non_affine(values), rel=1e-12)
    back = reference.inverted().transform_non_affine(scale.forward(values))
    assert scale.inverse(scale.forward(values)) == pytest.approx(back, rel=1e-12)
    assert scale.inverse(scale.forward(values)) == pytest.approx(values, rel=1e-12)


@pytest.mark.parametrize("base", [2.0, 10.0])
def test_log_clip_sentinel_matches_matplotlib_and_mask_breaks_runs(base):
    clip = AxisScale.log(base=base)
    assert clip.forward(-1.0) == clip.forward(0.0) == LOG_CLIP_SENTINEL
    assert clip.forward(-1.0) == _mpl_transform(clip).transform_non_affine(np.array([-1.0]))[0]
    # A log10 implementation (as in Datoviz) uses -1000 * log10(base) for the same point.
    assert clip.forward(0.0) * math.log10(base) == pytest.approx(-1000.0 * math.log10(base))
    assert math.isnan(AxisScale.log(base=base, nonpositive="mask").forward(0.0))


def test_base2_clipped_segment_crosses_where_matplotlib_draws_it():
    # Segment from x = -1 (clipped) to x = 4 on a base-2 log axis spanning [1, 8].
    scale = AxisScale.log(base=2)
    view = _view(x_range=(1.0, 8.0), x_scale=scale)
    x0, x1 = view.scaled_x_range
    px = lambda v: (scale.forward(v) - x0) / (x1 - x0) * PLOT.width  # noqa: E731
    crossing = px(-1.0) + (px(4.0) - px(-1.0)) * 0.5
    reference = _mpl_transform(scale).transform_non_affine(np.array([-1.0, 4.0]))
    expected = ((reference.mean()) - 0.0) / 3.0 * PLOT.width
    assert crossing == pytest.approx(expected, abs=0.5)


def test_axis_scale_validation_keeps_equality_semantic():
    assert AxisScale() == AxisScale("linear")
    assert AxisScale.log() == AxisScale("log", base=10, nonpositive="clip")
    assert AxisScale.log().capability == VIEW2D_SCALE_LOG_CAPABILITY
    for bad in (
        dict(kind="log", base=1.0),
        dict(kind="log", linthresh=3.0),
        dict(kind="linear", base=2.0),
        dict(kind="symlog", nonpositive="mask"),
        dict(kind="symlog", linthresh=0.0),
        dict(kind="logit"),
    ):
        with pytest.raises(ValueError):
            AxisScale(**bad)


def test_log_view_needs_positive_ranges():
    _view(x_range=(1e-3, 1e3), x_scale=LOG)
    with pytest.raises(ValueError, match="GSP_VIEW2D_SCALE_DOMAIN"):
        _view(x_range=(0.0, 1e3), x_scale=LOG)
    with pytest.raises(TypeError):
        _view(y_scale="log")


def test_pan_and_zoom_are_multiplicative_on_log_axes():
    view = _view(x_range=(1.0, 1e4), y_range=(0.0, 1.0), x_scale=LOG)
    panned = pan_view2d(view, PLOT, -100.0, 0.0)  # a quarter of the plot to the right
    assert panned.x_range == pytest.approx((10.0, 1e5))
    assert panned.y_range == view.y_range
    zoomed = zoom_view2d_about(view, PLOT, (200.0, 150.0), 2.0, 1.0)
    assert zoomed.x_range == pytest.approx((10.0, 1e3))


def test_fixed_aspect_uses_scaled_ranges_like_matplotlib():
    view = _view(
        x_range=(1.0, 1e2),
        y_range=(1.0, 1e4),
        x_scale=LOG,
        y_scale=LOG,
        aspect_policy="equal",
        aspect_adjustable="datalim",
    )
    effective = fixed_aspect_view_limits(view, LogicalPixelRect(0.0, 0.0, 400.0, 400.0))
    # Two decades wide, four tall: x expands about its log-centre to four decades.
    assert effective.x_range == pytest.approx((0.1, 1e3))
    assert effective.y_range == view.y_range


def _scene(views, links=(), guides=()):
    count = len(views)
    return Scene(
        "s",
        tuple(Panel(view.panel_id) for view in views),
        ExplicitPanelLayoutV1(
            tuple(
                PanelPlacement(
                    view.panel_id,
                    NormalizedRenderTargetRect(0.0, index / count, 1.0, 1.0 / count),
                )
                for index, view in enumerate(views)
            )
        ),
        views2d=views,
        view2d_links=links,
        axis_guides=guides,
    )


def test_links_require_equal_scales_on_the_linked_dimension():
    a = View2D(id="a", panel_id="p0", x_range=(1.0, 10.0), x_scale=LOG)
    b = View2D(id="b", panel_id="p1", x_range=(1.0, 10.0))
    link = View2DLink(id="l", view_ids=("a", "b"), dimension="x")
    with pytest.raises(ValueError, match="GSP_VIEW2D_LINK_SCALE_MISMATCH"):
        _scene((a, b), (link,))
    _scene((a, View2D(id="b", panel_id="p1", x_range=(1.0, 10.0), x_scale=LOG)), (link,))
    # The other dimension may differ.
    _scene((a, b), (View2DLink(id="l", view_ids=("a", "b"), dimension="y"),))


def test_linear_automatic_ticks_are_refused_on_log_axes():
    view = View2D(id="a", panel_id="p0", x_range=(1.0, 100.0), x_scale=LOG)

    def guide(spec):
        return AxisGuide(
            id="g",
            view_id="a",
            dimension=AxisDimension.X,
            side=AxisSide.BOTTOM,
            tick_spec=spec,
        )

    with pytest.raises(ValueError, match="GSP_VIEW2D_UNSUPPORTED_SCALE"):
        _scene((view,), guides=(guide(TickSpec()),))
    explicit = TickSpec(
        kind=TickSpecKind.EXPLICIT,
        explicit_values=(1.0, 10.0, 100.0),
        explicit_labels=("10⁰", "10¹", "10²"),
        target_count=None,
    )
    _scene((view,), guides=(guide(explicit),))


def test_scale_capabilities_name_what_an_adapter_must_advertise():
    linear = View2D(id="a", panel_id="p0")
    logx = View2D(id="b", panel_id="p1", x_range=(1.0, 10.0), x_scale=LOG)
    assert view2d_scale_capabilities([linear]) == ()
    assert view2d_scale_capabilities([linear, logx]) == (VIEW2D_SCALE_LOG_CAPABILITY,)
    assert LayoutCapability().view2d_scales == ()
