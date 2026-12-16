"""Centered rotated x tick labels select the native center anchor (CPU only)."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace
from typing import Any

import pytest
from conformance.view_links_support import shared_x_scene
from gsp.protocol import AxisConverter, AxisDimension, AxisGuide, AxisSide, ConverterStep
from gsp_datoviz._axes2 import _configure_extra_style
from gsp_datoviz.guides import _configure_axis_review_style
from gsp_datoviz.session import DatovizSession


class _Style:
    _fields_ = (("tick_label_angle", float), ("tick_label_anchor", int))

    def __init__(self) -> None:
        self.tick_label_angle = 0.0
        self.tick_label_anchor = 0


class _Dvz:
    DvzAxisStyle = _Style
    DVZ_AXIS_TICK_LABEL_ANCHOR_CENTER = 0
    DVZ_AXIS_TICK_LABEL_ANCHOR_LEFT = 1
    DVZ_AXIS_TICK_LABEL_ANCHOR_RIGHT = 2

    def __init__(self) -> None:
        self.style: _Style | None = None

    def dvz_axis_style(self) -> _Style:
        return _Style()

    def dvz_axis_set_style(self, axis: Any, style: _Style) -> int:
        self.style = style
        return 0


@pytest.mark.parametrize(
    ("centered", "top", "anchor"),
    [(False, False, 2), (False, True, 1), (True, False, 0), (True, True, 0)],
)
def test_style_anchor(centered: bool, top: bool, anchor: int) -> None:
    dvz = _Dvz()
    _configure_axis_review_style(
        dvz,
        object(),
        tick_label_rotation_rad=math.radians(45),
        tick_label_rotation_centered=centered,
        tick_labels_on_top=top,
    )
    assert dvz.style is not None
    assert dvz.style.tick_label_angle == pytest.approx(math.radians(45))
    assert dvz.style.tick_label_anchor == anchor


@pytest.mark.parametrize("centered", [False, True])
def test_session_passes_centering_to_the_renderer(centered: bool) -> None:
    base = shared_x_scene(hide_top_labels=False, linked=False)
    guides = tuple(
        replace(g, tick_label_rotation_rad=0.5, tick_label_rotation_centered=centered)
        if g.dimension is AxisDimension.X
        else g
        for g in base.axis_guides
    )
    received: dict[str, Any] = {}
    renderer: Any = SimpleNamespace(
        dvz=_Dvz(),
        consumed_layout_snapshot=None,
        configure_view2d_axes=lambda view, **kwargs: received.update(kwargs),
    )
    DatovizSession._configure_guides(renderer, replace(base, axis_guides=guides), "panel:top")
    assert received["x_tick_label_rotation_rad"] == 0.5
    assert received["x_tick_label_rotation_centered"] is centered


def test_secondary_guides_use_the_center_anchor() -> None:
    guide = AxisGuide(
        "g",
        "v",
        AxisDimension.X,
        AxisSide.BOTTOM,
        converter=AxisConverter((ConverterStep.affine(1.0),)),
        tick_label_rotation_rad=math.radians(45),
        tick_label_rotation_centered=True,
    )
    dvz = _Dvz()
    renderer: Any = SimpleNamespace(
        dvz=dvz, _native_theme_scale=lambda: 1.0, _canvas_px_scale=lambda: 1.0
    )
    extra: Any = SimpleNamespace(guide=guide, axis=object())
    _configure_extra_style(renderer, extra)
    assert dvz.style is not None and dvz.style.tick_label_anchor == 0
