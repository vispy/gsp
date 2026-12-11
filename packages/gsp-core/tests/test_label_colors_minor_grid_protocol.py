"""GSP-SCENE-036: tick-label and axis-label colours and the minor grid."""

import pytest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisProviderCapability,
    AxisSide,
    MinorTickSpec,
    StrokeDash,
    TickSpec,
)


def test_label_colours_and_minor_grid_style_validate():
    style = AxisGuideStyle(
        tick_label_rgba=(1, 0, 0, 1),
        axis_label_rgba=(0, 0, 1, 0.5),
        minor_grid_rgba=(0.5, 0.5, 0.5, 0.25),
        minor_grid_width_px=0.5,
        minor_grid_dash=StrokeDash((2.0, 2.0)),
    )
    assert style.tick_label_rgba == (1.0, 0.0, 0.0, 1.0)
    assert style.axis_label_rgba == (0.0, 0.0, 1.0, 0.5)
    for bad in (
        {"tick_label_rgba": (1.0, 0.0, 0.0)},
        {"axis_label_rgba": (2.0, 0.0, 0.0, 1.0)},
        {"minor_grid_rgba": (0.0, 0.0, 0.0)},
        {"minor_grid_width_px": -1.0},
        {"minor_grid_dash": (2.0, 2.0)},
    ):
        with pytest.raises((TypeError, ValueError)):
            AxisGuideStyle(**bad)


def test_minor_grid_needs_minor_ticks():
    minor = TickSpec(minor=MinorTickSpec.auto_linear())
    guide = AxisGuide(
        "g", "v", AxisDimension.X, AxisSide.BOTTOM, tick_spec=minor, minor_grid_visible=True
    )
    assert guide.minor_grid_visible and not guide.grid_visible
    assert AxisGuide(
        "g",
        "v",
        AxisDimension.X,
        AxisSide.BOTTOM,
        tick_spec=TickSpec.auto_log(),
        minor_grid_visible=True,
    ).minor_grid_visible
    with pytest.raises(ValueError, match="minor_grid_visible needs minor ticks"):
        AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, minor_grid_visible=True)
    with pytest.raises(TypeError):
        AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, tick_spec=minor, minor_grid_visible=1)


def test_capabilities_default_to_unsupported():
    caps = AxisProviderCapability(provider_id="p", backend_id="b", provider_status="supported")
    assert not caps.supports_label_colors and not caps.supports_minor_grid


def test_panel_title_colour_validates():
    from gsp.protocol import PanelTextGuideStyle

    assert PanelTextGuideStyle().title_rgba is None
    assert PanelTextGuideStyle(title_rgba=(1, 1, 1, 1)).title_rgba == (1.0, 1.0, 1.0, 1.0)
    with pytest.raises(TypeError):
        PanelTextGuideStyle(title_rgba=(1, 1, 1))
    with pytest.raises(ValueError):
        PanelTextGuideStyle(title_rgba=(1, 1, 1, 2))
