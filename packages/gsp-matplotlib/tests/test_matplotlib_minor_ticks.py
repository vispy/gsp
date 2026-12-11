"""GSP-SCENE-034/035 in the Matplotlib reference: minor ticks, symlog ticks, minor style."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisScale,
    AxisSide,
    MinorTickSpec,
    TickSpec,
    TickSpecKind,
    View2D,
)
from gsp_matplotlib.capabilities import matplotlib_axis_provider_capability
from gsp_matplotlib.guides import render_axis_guides
from gsp_matplotlib.transforms import apply_view2d_scales


def _render(x_spec, x_range, *, x_scale=None, style=None):
    view = View2D(
        "v", "p", x_range=x_range, y_range=(0.0, 1.0), **({"x_scale": x_scale} if x_scale else {})
    )
    guides = (
        AxisGuide(
            "gx",
            "v",
            AxisDimension.X,
            AxisSide.BOTTOM,
            tick_spec=x_spec,
            style=style or AxisGuideStyle(),
        ),
        AxisGuide("gy", "v", AxisDimension.Y, AxisSide.LEFT),
    )
    figure, axes = plt.subplots()
    apply_view2d_scales(axes, view)
    render_axis_guides(axes, view, guides)
    figure.canvas.draw()
    return figure, axes


def _drawn_minors(axes):
    low, high = sorted(axes.get_xlim())
    return [
        float(t.get_loc())
        for t in axes.xaxis.get_minor_ticks(len(axes.xaxis.get_minorticklocs()))
        if t.tick1line.get_visible() and low <= t.get_loc() <= high
    ]


def test_reference_draws_auto_linear_minor_ticks():
    spec = TickSpec(
        TickSpecKind.EXPLICIT, (0.0, 2.5, 5.0), target_count=None, minor=MinorTickSpec.auto_linear()
    )
    figure, axes = _render(spec, (0.0, 10.0))
    try:
        expected = [
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            3.5,
            4.0,
            4.5,
            5.5,
            6.0,
            6.5,
            7.0,
            7.5,
            8.0,
            8.5,
            9.0,
            9.5,
            10.0,
        ]
        assert _drawn_minors(axes) == pytest.approx(expected)
    finally:
        plt.close(figure)


def test_reference_draws_symlog_majors_and_subs_minors():
    spec = TickSpec.auto_symlog(minor=MinorTickSpec.auto_symlog((2.0, 5.0)))
    figure, axes = _render(spec, (-60.0, 60.0), x_scale=AxisScale.symlog(linthresh=1.0))
    try:
        assert list(axes.get_xticks()) == [-10.0, -1.0, 0.0, 1.0, 10.0]
        assert [t.get_text() for t in axes.get_xticklabels()] == [
            "-10¹",
            "-10⁰",
            "0",
            "10⁰",
            "10¹",
        ]
        assert sorted(_drawn_minors(axes)) == [-50.0, -20.0, -5.0, -2.0, 2.0, 5.0, 20.0, 50.0]
    finally:
        plt.close(figure)


def test_reference_applies_minor_tick_style_and_colours():
    style = AxisGuideStyle(
        minor_tick_length_px=8.0,
        minor_tick_width_px=3.0,
        tick_rgba=(0.0, 0.0, 1.0, 1.0),
        minor_tick_rgba=(1.0, 0.0, 0.0, 1.0),
    )
    spec = TickSpec(minor=MinorTickSpec.explicit((0.25, 0.75)))
    figure, axes = _render(spec, (0.0, 1.0), style=style)
    try:
        minor = axes.xaxis.get_minor_ticks()[0].tick1line
        major = axes.xaxis.get_major_ticks()[0].tick1line
        px = figure.dpi / 72.0
        assert minor.get_markersize() == pytest.approx(8.0 / px)
        assert minor.get_markeredgewidth() == pytest.approx(3.0 / px)
        assert np.allclose(to_rgba(minor.get_color()), (1, 0, 0, 1))
        assert np.allclose(to_rgba(major.get_color()), (0, 0, 1, 1))
        assert _drawn_minors(axes) == [0.25, 0.75]
    finally:
        plt.close(figure)


def test_reference_advertises_minor_ticks_and_symlog():
    caps = matplotlib_axis_provider_capability()
    assert caps.supports_auto_symlog_ticks and caps.supports_minor_tick_style
    assert set(caps.minor_tick_kinds) == {"auto-linear-v1", "auto-symlog-v1", "explicit"}


def test_reference_applies_grid_and_spine_style():
    style = AxisGuideStyle(
        grid_rgba=(0.0, 0.5, 0.0, 0.5), spine_rgba=(1.0, 0.0, 0.0, 1.0), spine_width_px=4.0
    )
    view = View2D("v", "p", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    guides = (
        AxisGuide("gx", "v", AxisDimension.X, AxisSide.BOTTOM, grid_visible=True, style=style),
        AxisGuide("gy", "v", AxisDimension.Y, AxisSide.LEFT),
    )
    figure, axes = plt.subplots()
    try:
        render_axis_guides(axes, view, guides)
        figure.canvas.draw()
        gridline = axes.xaxis.get_major_ticks()[0].gridline
        assert np.allclose(to_rgba(gridline.get_color(), gridline.get_alpha()), (0, 0.5, 0, 0.5))
        assert np.allclose(axes.spines["bottom"].get_edgecolor(), (1, 0, 0, 1))
        assert axes.spines["bottom"].get_linewidth() == pytest.approx(4.0 * 72 / figure.dpi)
    finally:
        plt.close(figure)
