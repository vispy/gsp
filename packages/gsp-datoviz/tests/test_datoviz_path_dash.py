"""GSP-VIS-022 / GSP-SCENE-028: Datoviz dashes paths and guides on the GPU path primitive."""

from __future__ import annotations

import ctypes
import io
import os

import numpy as np
import pytest
from conformance.path_dash_support import (
    dashed_guides_scene,
    expected_runs,
    horizontal_dash_scene,
    locate_solid_line,
    on_runs,
    red_ink,
)
from gsp.protocol import (
    PATH_VISUAL_DASH_CAPABILITY,
    AxisGuideStyle,
    LegendHandle,
    LegendHandleKind,
    StrokeDash,
)
from gsp_datoviz import guides as dvz_guides
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.native_api import (
    PATH_DASH_SETTER,
    DatovizV04Unsupported,
    _set_path_dash,
    path_dash_arguments,
    path_dash_ready,
)
from gsp_datoviz.path_lines import style_reason

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


class _Recorder:
    """Facade exposing only the native dash entry point; records every call."""

    def __init__(self, result: int = 0) -> None:
        self.calls: list[tuple[object, int, list[float], float]] = []
        self.result = result

    def dvz_path_set_dash(self, visual, count, pattern, offset):  # noqa: ANN001
        self.calls.append((visual, count, [float(v) for v in pattern[:count]], offset))
        return self.result


class _Old:
    """An engine without GPU path dashing."""


def test_capability_follows_the_native_entry_point() -> None:
    import datoviz

    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    advertised = PATH_VISUAL_DASH_CAPABILITY in caps.view3d_capabilities
    assert advertised == path_dash_ready(datoviz) == hasattr(datoviz, PATH_DASH_SETTER)
    (axis,) = caps.axis_providers
    for name in ("grid_dash", "spine_dash", "tick_dash"):
        assert getattr(axis, f"supports_{name}") == dvz_guides.axis_dash_ready(datoviz, name)


def test_metadata_probe_needs_no_graphics_resources() -> None:
    assert not path_dash_ready(None) and not path_dash_ready(_Old())
    assert path_dash_ready(_Recorder())


def test_old_engines_refuse_dashes_instead_of_drawing_solid() -> None:
    with pytest.raises(DatovizV04Unsupported, match="GSP-VIS-022"):
        _set_path_dash(_Old(), object(), StrokeDash((4.0, 2.0)), 1.0)
    _set_path_dash(_Old(), object(), None, 1.0)  # Solid needs nothing native.


def test_solid_paths_make_no_native_dash_call() -> None:
    recorder = _Recorder()
    _set_path_dash(recorder, object(), None, 2.0)
    assert recorder.calls == []


def test_dash_lengths_scale_with_the_canvas_like_widths() -> None:
    recorder, visual = _Recorder(), object()
    _set_path_dash(recorder, visual, StrokeDash((6.0, 2.0, 1.0), -1.0), 1.5)
    ((target, count, pattern, offset),) = recorder.calls
    assert target is visual and count == 6
    assert pattern == pytest.approx([9.0, 3.0, 1.5, 9.0, 3.0, 1.5])
    assert offset == pytest.approx(25.5)  # (-1 mod 18) * 1.5.


def test_native_failures_are_errors() -> None:
    with pytest.raises(Exception, match="dash"):
        _set_path_dash(_Recorder(result=-1), object(), StrokeDash((1.0, 1.0)), 1.0)


def test_arguments_are_float32_and_never_tessellated() -> None:
    count, pattern, offset = path_dash_arguments(StrokeDash((1.0,) * 16, 3.0), 2.0)
    assert count == 16 and pattern.dtype == np.float32 and pattern.shape == (16,)
    assert offset == 6.0
    assert path_dash_arguments(None, 2.0)[0] == 0


def test_dashed_paths_never_use_line_modes() -> None:
    scene = horizontal_dash_scene(StrokeDash((4.0, 4.0)))
    assert style_reason(scene.visuals[0]) == "ineligible_dashed"
    assert style_reason(horizontal_dash_scene(None).visuals[0]) is None


class _DashField(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32),
        ("pattern", ctypes.c_float * 16),
        ("offset", ctypes.c_float),
    ]


class _Style(ctypes.Structure):
    _fields_ = [
        ("grid_dash", _DashField),
        ("spine_dash", _DashField),
        ("major_tick_dash", _DashField),
        ("minor_tick_dash", _DashField),
    ]


class _AxisFacade:
    DvzAxisStyle = _Style


def test_guide_dashes_fill_the_native_style_fields() -> None:
    style = _Style()
    guide_style = AxisGuideStyle(
        grid_dash=StrokeDash((4.0, 2.0), 1.0),
        spine_dash=StrokeDash((3.0,)),
        tick_dash=StrokeDash((1.0, 1.0)),
    )
    dvz_guides._assign_axis_dashes(_AxisFacade(), style, guide_style)
    assert (style.grid_dash.count, list(style.grid_dash.pattern[:2])) == (2, [4.0, 2.0])
    assert style.grid_dash.offset == 1.0
    assert (style.spine_dash.count, list(style.spine_dash.pattern[:2])) == (2, [3.0, 3.0])
    for tick in (style.major_tick_dash, style.minor_tick_dash):
        assert (tick.count, list(tick.pattern[:2])) == (2, [1.0, 1.0])


def test_solid_guides_leave_native_styles_untouched() -> None:
    style = _Style()
    dvz_guides._assign_axis_dashes(_AxisFacade(), style, AxisGuideStyle())
    assert style.grid_dash.count == style.spine_dash.count == style.major_tick_dash.count == 0


def test_engines_without_guide_dash_fields_refuse_them() -> None:
    class _OldStyle(ctypes.Structure):
        _fields_ = [("grid_width", ctypes.c_float)]

    class _OldFacade:
        DvzAxisStyle = _OldStyle

    for name in ("grid_dash", "spine_dash", "tick_dash"):
        assert not dvz_guides.axis_dash_ready(_OldFacade(), name)
        with pytest.raises(DatovizV04Unsupported, match=name):
            dvz_guides._assign_axis_dashes(
                _OldFacade(), _OldStyle(), AxisGuideStyle(**{name: StrokeDash((2.0, 2.0))})
            )


def test_legend_line_handles_use_the_same_native_dash(monkeypatch: pytest.MonkeyPatch) -> None:
    from gsp_datoviz import legends, native_api

    calls = []
    monkeypatch.setattr(native_api, "_set_path_dash", lambda *args: calls.append(args))

    class _Facade:
        DVZ_PATH_JOIN_MITER = 0

        def dvz_path(self, scene, flags):  # noqa: ANN001
            return "visual"

        def __getattr__(self, name):  # noqa: ANN001
            if name.startswith("DVZ_"):
                return 0
            if name.startswith("Dvz"):
                raise AttributeError(name)
            return lambda *args, **kwargs: 0

    class _Renderer:
        dvz, scene = _Facade(), object()

    monkeypatch.setattr(legends, "_attach", lambda *args: None)
    monkeypatch.setattr(legends, "_set_blended", lambda *args: None)
    handle = LegendHandle(LegendHandleKind.LINE, (0, 0, 0, 1), 2.0, dash=StrokeDash((3, 1), 1))
    legends._add_handle(_Renderer(), 0, handle, (10.0, 10.0, 40.0, 10.0), 2.0)
    ((_dvz, visual, dash, scale),) = calls
    assert visual == "visual" and scale == 1.0
    assert dash == StrokeDash((6.0, 2.0), 2.0)  # Canvas-scaled like the handle width.


def _render(scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    with DatovizSession(request=SessionRequest()) as session:
        png = session.render(scene).capture_png_bytes()
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


@native
@pytest.mark.parametrize(
    "dash",
    [StrokeDash((10.0, 5.0)), StrokeDash((10.0, 5.0), -3.0), StrokeDash((7.0, 3.0, 2.0))],
)
def test_native_dash_positions_follow_the_reference(dash: StrokeDash) -> None:
    import datoviz

    if not path_dash_ready(datoviz):
        pytest.skip("Datoviz wheel lacks GPU path dashing")
    row, start, length = locate_solid_line(red_ink(_render(horizontal_dash_scene(None))))
    ink = red_ink(_render(horizontal_dash_scene(dash)))
    actual, expected = on_runs(ink[row]), expected_runs(dash, start, length, ink.shape[1])
    assert len(actual) == len(expected), (actual, expected)
    for (a0, a1), (e0, e1) in zip(actual, expected):
        assert abs(a0 - e0) <= 1 and abs(a1 - e1) <= 1, (actual, expected)


@native
def test_native_subpaths_restart_and_guides_render() -> None:
    import datoviz

    if not path_dash_ready(datoviz):
        pytest.skip("Datoviz wheel lacks GPU path dashing")
    ink = red_ink(_render(horizontal_dash_scene(StrokeDash((10.0, 5.0), 4.0), subpaths=2)))
    rows = [r for r in range(ink.shape[0]) if ink[r].max() > 0.99]
    assert on_runs(ink[rows[0]]) == on_runs(ink[rows[-1]])
    dash = StrokeDash((4.0, 4.0))
    names = ("grid_dash", "spine_dash", "tick_dash")
    if not all(dvz_guides.axis_dash_ready(datoviz, n) for n in names):
        pytest.skip("Datoviz wheel lacks guide dash fields")
    solid = _render(dashed_guides_scene())
    dashed = _render(dashed_guides_scene(grid_dash=dash, spine_dash=dash, tick_dash=dash))
    assert solid.shape == dashed.shape and np.any(solid != dashed)
