"""GSP-SCENE-025 rotated x tick labels realized by the Datoviz axis style."""

from __future__ import annotations

from dataclasses import replace
import math
import os

import pytest
from conformance.view_links_support import shared_x_scene
from gsp.protocol import AxisSide, TickSpec, TickSpecKind
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.guides import tick_label_rotation_ready

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def test_capability_follows_the_axis_style_fields() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.axis_providers[0].supports_tick_label_rotation == tick_label_rotation_ready(datoviz)


def _rotated_scene(degrees: float, side: AxisSide = AxisSide.BOTTOM):
    base = shared_x_scene(hide_top_labels=False, linked=False)
    labels = ("zero", "two-two", "four-four-four", "six", "eight-eight", "ten")
    ticks = TickSpec(TickSpecKind.EXPLICIT, (0.0, 2.0, 4.0, 6.0, 8.0, 10.0), labels)
    guides = tuple(
        replace(g, side=side, tick_spec=ticks, tick_label_rotation_rad=math.radians(degrees))
        if g.id == "guide:panel:top:x"
        else g
        for g in base.axis_guides
    )
    return replace(base, axis_guides=guides)


@native
@pytest.mark.parametrize("side", [AxisSide.BOTTOM, AxisSide.TOP])
def test_vertical_labels_enlarge_the_axis_reserve(side: AxisSide) -> None:
    import datoviz
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    if not tick_label_rotation_ready(datoviz):
        pytest.skip("Datoviz wheel lacks rotated tick labels")
    heights = {}
    for degrees in (0.0, 90.0):
        with DatovizSession(request=SessionRequest()) as session:
            renderer = session.render(_rotated_scene(degrees, side))
            renderer.capture_png_bytes()  # Realize text so reserves use measured boxes.
            renderer.activate_panel("panel:top")
            heights[degrees] = native_plot_rect(renderer.dvz, renderer.panel).height
    assert heights[90.0] < heights[0.0] - 20.0


def test_wheels_without_rotation_refuse_it() -> None:
    from gsp_datoviz.guides import _configure_axis_review_style
    from gsp_datoviz.guides import DatovizV04Unsupported

    class _Style:
        _fields_ = (("show_grid", bool),)

    class _Dvz:
        DvzAxisStyle = _Style

        @staticmethod
        def dvz_axis_style():
            return _Style()

        @staticmethod
        def dvz_axis_set_style(axis, style):
            return 0

    with pytest.raises(DatovizV04Unsupported, match="rotate tick labels"):
        _configure_axis_review_style(_Dvz(), object(), tick_label_rotation_rad=0.5)
