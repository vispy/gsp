"""GSP-SCENE-036 in the Matplotlib reference: label colours and the minor grid."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    MinorTickSpec,
    StrokeDash,
    TickSpec,
    View2D,
)
from gsp_matplotlib.capabilities import matplotlib_axis_provider_capability
from gsp_matplotlib.guides import render_axis_guides
from matplotlib.colors import to_rgba


def _render(style, *, minor_grid=False):
    view = View2D("v", "p", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
    guides = (
        AxisGuide(
            "gx",
            "v",
            AxisDimension.X,
            AxisSide.BOTTOM,
            label_text="x",
            tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()),
            minor_grid_visible=minor_grid,
            style=style,
        ),
        AxisGuide("gy", "v", AxisDimension.Y, AxisSide.LEFT),
    )
    figure, axes = plt.subplots()
    render_axis_guides(axes, view, guides)
    figure.canvas.draw()
    return figure, axes


def test_reference_colours_tick_labels_and_the_axis_label():
    figure, axes = _render(
        AxisGuideStyle(tick_label_rgba=(1.0, 0.0, 0.0, 1.0), axis_label_rgba=(0.0, 0.0, 1.0, 0.5))
    )
    try:
        label = axes.xaxis.get_major_ticks()[0].label1
        assert np.allclose(to_rgba(label.get_color()), (1, 0, 0, 1))
        assert np.allclose(to_rgba(axes.xaxis.label.get_color()), (0, 0, 1, 0.5))
    finally:
        plt.close(figure)


def test_reference_draws_the_styled_minor_grid_only_on_request():
    style = AxisGuideStyle(
        minor_grid_rgba=(0.0, 0.5, 0.0, 0.25),
        minor_grid_width_px=3.0,
        minor_grid_dash=StrokeDash((4.0, 2.0)),
    )
    figure, axes = _render(style, minor_grid=True)
    try:
        ticks = axes.xaxis.get_minor_ticks(len(axes.xaxis.get_minorticklocs()))
        line = ticks[0].gridline
        assert all(t.gridline.get_visible() for t in ticks)
        assert np.allclose(to_rgba(line.get_color(), line.get_alpha()), (0, 0.5, 0, 0.25))
        assert line.get_linewidth() == pytest.approx(3.0 * 72 / figure.dpi)
        assert line.get_dash_capstyle() == "butt"
        assert not any(t.gridline.get_visible() for t in axes.xaxis.get_major_ticks())
    finally:
        plt.close(figure)
    figure, axes = _render(style)
    try:
        assert not any(t.gridline.get_visible() for t in axes.xaxis.get_minor_ticks())
    finally:
        plt.close(figure)


def test_reference_advertises_gsp_scene_036():
    caps = matplotlib_axis_provider_capability()
    assert caps.supports_label_colors and caps.supports_minor_grid


def test_reference_colours_the_panel_title():
    from gsp.protocol import PanelTextGuide, PanelTextGuideStyle, PanelTextRole
    from gsp_matplotlib.guides import render_panel_text_guides

    figure, axes = plt.subplots()
    try:
        style = PanelTextGuideStyle(title_rgba=(0.0, 0.5, 0.0, 1.0))
        render_panel_text_guides(
            axes, (PanelTextGuide("t", "p", PanelTextRole.TITLE, "Title", style=style),)
        )
        assert np.allclose(to_rgba(axes.title.get_color()), (0, 0.5, 0, 1))
    finally:
        plt.close(figure)
