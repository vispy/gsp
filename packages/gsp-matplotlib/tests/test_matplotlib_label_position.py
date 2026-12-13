"""Stock Matplotlib loc controls for axes and colorbars, without a GUI."""

from dataclasses import replace

from matplotlib.figure import Figure
import pytest

from conformance.axes2_support import axes2_scene
from conformance.text_markup_support import math_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    GUIDE_LABEL_POSITION_CAPABILITY,
    AxisSide,
    ColorbarOrientation,
    ColorbarPlacement,
    TextMarkup,
)
from gsp_matplotlib._axes2 import axes2_plan
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.guides import render_axis_guides
from gsp_matplotlib.protocol_renderer import render_colorbar_guide
from gsp_matplotlib.session import MatplotlibSession


@pytest.mark.parametrize(
    "position,coord,alignment",
    [("start", 0.0, "left"), ("center", 0.5, "center"), ("end", 1.0, "right")],
)
@pytest.mark.parametrize("side", list(AxisSide))
def test_physical_positions(side, position, coord, alignment):
    scene = math_scene(TextMarkup.MATHTEXT if position == "end" else TextMarkup.PLAIN)
    axes = Figure().subplots()
    horizontal = side in (AxisSide.BOTTOM, AxisSide.TOP)
    index = 0 if horizontal else 1
    guide = replace(scene.axis_guides[index], side=side, label_position=position)
    view = replace(scene.views2d[0], x_range=(10.0, 0.0), y_range=(1.0, -1.0))
    render_axis_guides(axes, view, (guide,))
    axis = axes.xaxis if horizontal else axes.yaxis
    assert axis.get_label_position() == side.value
    assert axis.label.get_text() == guide.label_text
    orientation = ColorbarOrientation.HORIZONTAL if horizontal else ColorbarOrientation.VERTICAL
    bar = replace(
        scene.colorbar_guides[0],
        orientation=orientation,
        placement=ColorbarPlacement(side.value),
        label_position=position,
    )
    colorbar = render_colorbar_guide(
        axes, bar, color_scales={scale.id: scale for scale in scene.color_scales}
    )
    bar_axis = colorbar.ax.xaxis if horizontal else colorbar.ax.yaxis
    assert bar_axis.label.get_text() == bar.label
    for label in (axis.label, bar_axis.label):
        assert label.get_position()[index] == coord
        assert label.get_ha() == alignment
    render_axis_guides(axes, scene.views2d[0], (guide,))
    assert axis.label.get_position()[index] == coord


def test_reference_advertises_label_position():
    assert GUIDE_LABEL_POSITION_CAPABILITY in capability_snapshot().extensions


def test_twin_and_secondary_labels():
    scene = axes2_scene()
    guides = tuple(replace(g, label_position="end") for g in scene.axis_guides)
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(replace(scene, axis_guides=guides))
        extra = axes2_plan(result.axes).secondary_axes
        assert extra["guide:y2"].yaxis.label.get_position()[1] == 1.0
        assert extra["guide:x2"].xaxis.label.get_position()[0] == 1.0


@pytest.mark.parametrize(
    ("position", "y", "ha"),
    [("start", 0.0, "right"), ("center", 0.5, "center"), ("end", 1.0, "left")],
)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("inverted", [False, True])
def test_reverse_vertical_titles_keep_physical_positions(position, y, ha, side, inverted):
    scene = math_scene(TextMarkup.PLAIN)
    axes = Figure().subplots()
    bar = replace(
        scene.colorbar_guides[0],
        placement=ColorbarPlacement(side),
        title_direction="reverse",
        label_position=position,
        inverted=inverted,
    )
    cb = render_colorbar_guide(
        axes, bar, color_scales={scale.id: scale for scale in scene.color_scales}
    )
    label = cb.ax.yaxis.label
    assert label.get_position()[1] == y
    assert label.get_ha() == ha
    assert label.get_va() == ("bottom" if side == "right" else "top")
    assert label.get_rotation() == 270 and label.get_rotation_mode() == "anchor"
