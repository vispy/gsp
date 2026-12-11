"""GSP-SCENE-032 lowering onto the native tick-policy contract (DvzAxisStyle directions)."""

import ctypes
from types import SimpleNamespace

import pytest
from gsp.protocol import AxisGuideStyle, TickDirection
from gsp_datoviz.guides import (
    _configure_axis_review_style,
    apply_tick_direction,
    tick_direction_ready,
)

_NATIVE = {"OUT": 0, "IN": 1, "INOUT": 2}


class _Style(ctypes.Structure):
    _fields_ = [
        ("show_major_ticks", ctypes.c_bool),
        ("show_minor_ticks", ctypes.c_bool),
        ("major_tick_direction", ctypes.c_int),
        ("minor_tick_direction", ctypes.c_int),
    ]


class _OldStyle(ctypes.Structure):
    _fields_ = [("show_major_ticks", ctypes.c_bool), ("show_minor_ticks", ctypes.c_bool)]


def _dvz(style_type=_Style, constants=True):
    names = {f"DVZ_AXIS_TICK_DIRECTION_{k}": v for k, v in _NATIVE.items()} if constants else {}
    calls = []
    return (
        SimpleNamespace(
            DvzAxisStyle=style_type,
            dvz_axis_style=style_type,
            dvz_axis_set_style=lambda axis, style: calls.append(style) or 0,
            **names,
        ),
        calls,
    )


def test_probe_needs_the_enum_and_both_fields():
    assert tick_direction_ready(_dvz()[0])
    assert not tick_direction_ready(_dvz(_OldStyle)[0])
    assert not tick_direction_ready(_dvz(constants=False)[0])


@pytest.mark.parametrize("direction", list(TickDirection))
def test_both_roles_get_the_style_direction(direction):
    dvz, calls = _dvz()
    _configure_axis_review_style(
        dvz, object(), guide_style=AxisGuideStyle(tick_direction=direction)
    )
    (style,) = calls
    expected = _NATIVE[direction.name]
    assert (style.major_tick_direction, style.minor_tick_direction) == (expected, expected)


def test_default_guides_point_outward():
    dvz, _ = _dvz()
    style = _Style(major_tick_direction=1, minor_tick_direction=1)
    apply_tick_direction(dvz, style, None)
    assert (style.major_tick_direction, style.minor_tick_direction) == (0, 0)


def test_capability_follows_the_runtime():
    import datoviz
    from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.axis_providers[0].supports_tick_direction == tick_direction_ready(datoviz)
