"""Centered rotated x tick labels in the Matplotlib reference adapter."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import matplotlib.pyplot as plt
import pytest
from conformance.view_links_support import shared_x_scene
from gsp.backends import SessionRequest
from gsp.protocol import AxisConverter, AxisDimension, AxisGuide, AxisSide, ConverterStep
from gsp.scene import Scene
from gsp_matplotlib.session import MatplotlibSession


def _scene(side: AxisSide, *, secondary: bool = False, pan: float = 0.0) -> Scene:
    base = shared_x_scene(hide_top_labels=False, linked=False)
    rotation: dict[str, Any] = {
        "tick_label_rotation_rad": math.radians(45),
        "tick_label_rotation_centered": True,
    }
    host = next(g for g in base.axis_guides if g.id == "guide:panel:bottom:x")
    if secondary:
        extra = AxisGuide(
            "guide:extra",
            host.view_id,
            AxisDimension.X,
            side,
            converter=AxisConverter((ConverterStep.affine(1.0),)),
            **rotation,
        )
        guides = (*base.axis_guides, extra)
    else:
        guides = tuple(
            replace(g, side=side, **rotation) if g is host else g for g in base.axis_guides
        )
    views = tuple(
        replace(v, x_range=(v.x_range[0] + pan, v.x_range[1] + pan)) if v.id == host.view_id else v
        for v in base.views2d
    )
    return replace(base, axis_guides=guides, views2d=views)


def _assert_centered(axes: Any, side: AxisSide) -> None:
    renderer = axes.figure.canvas.get_renderer()
    low, high = sorted(axes.get_xlim())
    ticks = [t for t in axes.xaxis.get_major_ticks() if low <= t.get_loc() <= high]
    assert ticks
    for tick in ticks:
        label = tick.label2 if side is AxisSide.TOP else tick.label1
        assert label.get_rotation() == 45.0
        box = label.get_window_extent(renderer)
        x = axes.transData.transform((tick.get_loc(), 0.0))[0]
        assert 0.5 * (box.x0 + box.x1) == pytest.approx(x, abs=0.01)
        assert box.y0 > axes.bbox.y1 if side is AxisSide.TOP else box.y1 < axes.bbox.y0


@pytest.mark.parametrize("pan", [0.0, 1.5])
@pytest.mark.parametrize("side", [AxisSide.BOTTOM, AxisSide.TOP])
def test_primary_labels_are_centered_on_their_ticks(side: AxisSide, pan: float) -> None:
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(_scene(side, pan=pan))
    try:
        result.figure.canvas.draw()
        _assert_centered(result.axes_for_panel("panel:bottom"), side)
    finally:
        plt.close(result.figure)
        session.close()


def test_secondary_labels_are_centered_on_their_ticks() -> None:
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(_scene(AxisSide.TOP, secondary=True))
    try:
        result.figure.canvas.draw()
        (axes,) = result.axes_for_panel("panel:bottom").child_axes
        _assert_centered(axes, AxisSide.TOP)
    finally:
        plt.close(result.figure)
        session.close()
