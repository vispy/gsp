"""GSP-SCENE-029/030 lowering to the native axis-scale contract (revision 1)."""

import ctypes
from types import SimpleNamespace

import pytest
from gsp.protocol import VIEW2D_SCALE_LOG_CAPABILITY, AxisScale, TickSpec, View2D
from gsp_datoviz._axis_scales import (
    advertised_view2d_scales,
    apply_log_tick_policy,
    auto_log_spec,
    auto_log_ticks_ready,
    axis_scale_ready,
    set_panel_scales,
)
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.guides import _configure_axis_review_style


class DvzAxisScaleDesc(ctypes.Structure):
    """The contract layout: 40 bytes, no padding."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("kind", ctypes.c_int32),
        ("nonpositive", ctypes.c_int32),
        ("base", ctypes.c_double),
        ("linthresh", ctypes.c_double),
        ("linscale", ctypes.c_double),
    ]


class DvzAxisTickPolicy(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("log_numticks", ctypes.c_uint32)]


class OldTickPolicy(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32)]


def _fake_dvz(*, policy=DvzAxisTickPolicy, result=0):
    calls = []

    def scale_desc():
        return DvzAxisScaleDesc(40, 0, 0, 0, 10.0, 2.0, 1.0)

    def set_scale(panel, dim, desc):
        calls.append((panel, dim, desc.kind, desc.base, desc.nonpositive))
        return result

    dvz = SimpleNamespace(
        DvzAxisScaleDesc=DvzAxisScaleDesc,
        DvzAxisTickPolicy=policy,
        DVZ_DIM_X=0,
        DVZ_DIM_Y=1,
        DVZ_AXIS_SCALE_LINEAR=0,
        DVZ_AXIS_SCALE_LOG=1,
        DVZ_AXIS_SCALE_SYMLOG=2,
        DVZ_AXIS_SCALE_NONPOSITIVE_CLIP=0,
        DVZ_AXIS_SCALE_NONPOSITIVE_MASK=1,
        dvz_axis_scale_desc=scale_desc,
        dvz_panel_set_scale=set_scale,
    )
    return dvz, calls


def _view(**scales):
    return View2D("view:a", "panel:a", x_range=(1.0, 100.0), y_range=(0.5, 8.0), **scales)


def test_probe_needs_symbols_and_the_40_byte_descriptor():
    assert ctypes.sizeof(DvzAxisScaleDesc) == 40
    dvz, _ = _fake_dvz()
    assert axis_scale_ready(dvz) and auto_log_ticks_ready(dvz)
    assert advertised_view2d_scales(dvz) == (VIEW2D_SCALE_LOG_CAPABILITY,)
    assert not axis_scale_ready(None) and advertised_view2d_scales(None) == ()
    assert not axis_scale_ready(SimpleNamespace())  # current v9 runtime: no symbols
    wrong = SimpleNamespace(**{**vars(dvz), "DvzAxisScaleDesc": OldTickPolicy})
    assert not axis_scale_ready(wrong)


def test_scales_without_auto_log_ticks_are_not_advertised():
    dvz, _ = _fake_dvz(policy=OldTickPolicy)
    assert axis_scale_ready(dvz) and not auto_log_ticks_ready(dvz)
    assert advertised_view2d_scales(dvz) == ()


def test_linear_views_make_no_native_call_on_an_older_runtime():
    set_panel_scales(SimpleNamespace(), "panel", _view())


def test_log_views_are_refused_on_an_older_runtime():
    with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_UNSUPPORTED_SCALE"):
        set_panel_scales(SimpleNamespace(), "panel", _view(y_scale=AxisScale.log()))


def test_log_and_linear_axes_lower_to_dvz_panel_set_scale():
    dvz, calls = _fake_dvz()
    set_panel_scales(dvz, "panel", _view(y_scale=AxisScale.log(2.0, "mask")))
    assert calls == [("panel", 0, 0, 10.0, 0), ("panel", 1, 1, 2.0, 1)]
    calls.clear()
    set_panel_scales(dvz, "panel", _view(x_scale=AxisScale.log()))
    assert calls == [("panel", 0, 1, 10.0, 0), ("panel", 1, 0, 10.0, 0)]


def test_symlog_and_native_errors_are_refused():
    dvz, _ = _fake_dvz()
    with pytest.raises(DatovizV04Unsupported, match="symlog"):
        set_panel_scales(dvz, "panel", _view(x_scale=AxisScale.symlog()))
    failing, _ = _fake_dvz(result=1)
    with pytest.raises(Exception, match="log axis scale"):
        set_panel_scales(failing, "panel", _view(x_scale=AxisScale.log()))


def test_auto_log_numticks_maps_to_log_numticks():
    assert auto_log_spec(TickSpec()) is None
    policy = DvzAxisTickPolicy(8, 99)
    apply_log_tick_policy(policy, None)
    assert policy.log_numticks == 99
    apply_log_tick_policy(policy, auto_log_spec(TickSpec.auto_log()))
    assert policy.log_numticks == 0  # Matplotlib numticks 'auto'
    apply_log_tick_policy(policy, TickSpec.auto_log(numticks=5))
    assert policy.log_numticks == 5
    with pytest.raises(DatovizV04Unsupported, match="auto-log-v1"):
        apply_log_tick_policy(OldTickPolicy(4), TickSpec.auto_log())


@pytest.mark.parametrize(
    ("marks", "minor", "expected"),
    [
        (True, None, True),
        (False, None, False),
        (True, False, False),
        (True, True, True),
        (False, True, False),
    ],
)
def test_minor_tick_visibility_follows_auto_log_spec(marks, minor, expected):
    style = SimpleNamespace(show_major_ticks=None, show_minor_ticks=None)
    calls = []
    dvz = SimpleNamespace(
        dvz_axis_style=lambda: style, dvz_axis_set_style=lambda axis, s: calls.append(s) or 0
    )
    _configure_axis_review_style(dvz, object(), show_tick_marks=marks, show_minor_ticks=minor)
    assert calls and style.show_minor_ticks is expected


def _scene(view, *visuals, view_id="view:a"):
    from gsp.protocol import VisualAttachment

    attachments = tuple(
        VisualAttachment(visual_id=v.id, panel_id="panel:a", view_id=view_id) for v in visuals
    )
    return SimpleNamespace(views2d=(view,), visuals=visuals, attachments=attachments)


def _text(space):
    import numpy as np
    from gsp.protocol import TextVisual

    return TextVisual("text:a", ("hi",), np.asarray([[2.0, 1.0]], dtype=np.float32), space)


def test_data_text_on_a_log_view_is_refused_not_dropped():
    from gsp.protocol import CoordinateSpace
    from gsp_datoviz._axis_scales import refuse_unscaled_visuals

    log = _view(y_scale=AxisScale.log())
    with pytest.raises(DatovizV04Unsupported, match="TextVisual 'text:a'"):
        refuse_unscaled_visuals(_scene(log, _text(CoordinateSpace.DATA)))
    # Attachments without a view id belong to every view of their panel.
    with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_UNSUPPORTED_SCALE"):
        refuse_unscaled_visuals(_scene(log, _text(CoordinateSpace.DATA), view_id=None))
    # Linear views, and non-DATA text on a log view, are drawn as before.
    refuse_unscaled_visuals(_scene(_view(), _text(CoordinateSpace.DATA)))
    refuse_unscaled_visuals(_scene(log, _text(CoordinateSpace.AXES)))
