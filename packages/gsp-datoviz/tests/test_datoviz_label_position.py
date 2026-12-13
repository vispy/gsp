"""Guide label placement at the native and scene-call boundaries, using unit doubles."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from conformance.scene_calls_support import s1_full_scene
from conformance.text_markup_support import math_scene
from gsp.backends import SessionRequest
from gsp.protocol import GUIDE_LABEL_POSITION_CAPABILITY, TextMarkup
from gsp_datoviz import protocol_renderer as native
from gsp_datoviz import scene_calls
from gsp_datoviz._axes2 import _ExtraAxis, _update_extra_axis
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.session import DatovizSession
from test_datoviz_v04_protocol_renderer import (
    FakeDatovizV04WithAxisVisibility,
    FakeDatovizV04WithColorbar,
)


class GuideRuntime(FakeDatovizV04WithAxisVisibility, FakeDatovizV04WithColorbar):
    """Existing native recorders, initially without either position setter."""


@pytest.mark.parametrize("axis", [True, False])
@pytest.mark.parametrize("bar", [True, False])
def test_extension_requires_both_setters(axis, bar):
    dvz = SimpleNamespace(
        dvz_axis_set_label_position=Mock() if axis else None,
        dvz_colorbar_set_title_position=Mock() if bar else None,
    )
    snapshot = gsp_capability_snapshot_from_datoviz(None, dvz=dvz)
    assert (GUIDE_LABEL_POSITION_CAPABILITY in snapshot.extensions) == (axis and bar)


def positioned_scene(x="center", y="center", bar="center"):
    scene = math_scene(TextMarkup.PLAIN)
    return replace(
        scene,
        axis_guides=(
            replace(scene.axis_guides[0], label_position=x),
            replace(scene.axis_guides[1], label_position=y),
        ),
        colorbar_guides=(replace(scene.colorbar_guides[0], label_position=bar),),
    )


@pytest.mark.parametrize("position", ["start", "end"])
@pytest.mark.parametrize("family", ["axis", "colorbar"])
def test_missing_setter_refuses_whole_scene_before_mutation(monkeypatch, position, family):
    dvz = GuideRuntime()
    dvz.dvz_axis_set_label_position = Mock()
    dvz.dvz_colorbar_set_title_position = Mock()
    if family == "axis":
        scene = positioned_scene(y=position, bar="start")
        missing = "dvz_axis_set_label_position"
    else:
        scene = positioned_scene(x="start", bar=position)
        missing = "dvz_colorbar_set_title_position"
    delattr(dvz, missing)
    monkeypatch.setattr("gsp_datoviz.session.import_datoviz_v04", lambda: dvz)
    with DatovizSession(request=SessionRequest()) as session:
        before = list(dvz.calls)
        with pytest.raises(DatovizV04Unsupported, match=missing):
            session.render(scene)
        assert dvz.calls == before


@pytest.fixture
def renderer():
    return native.DatovizV04ProtocolRenderer(
        dvz=GuideRuntime(), color_scales={s.id: s for s in positioned_scene().color_scales}
    )


def test_old_runtime_accepts_center_and_refuses_direct_endpoints_before_allocation(renderer):
    scene = positioned_scene(y="end", bar="start")
    before = list(renderer.dvz.calls)
    with pytest.raises(DatovizV04Unsupported, match="dvz_axis_set_label_position"):
        DatovizSession._configure_guides(renderer, scene, scene.panels[0].id)
    with pytest.raises(DatovizV04Unsupported, match="dvz_colorbar_set_title_position"):
        renderer.add_colorbar_guide(scene.colorbar_guides[0])
    assert renderer.dvz.calls == before
    scene = positioned_scene()
    DatovizSession._configure_guides(renderer, scene, scene.panels[0].id)
    assert renderer.add_colorbar_guide(scene.colorbar_guides[0]) == "colorbar"


def test_axis_refresh_and_center_reset(renderer):
    setter = renderer.dvz.dvz_axis_set_label_position = Mock(return_value=0)
    scene = positioned_scene("start", "end")
    DatovizSession._configure_guides(renderer, scene, scene.panels[0].id)
    renderer.update_view2d_axes(replace(scene.views2d[0], x_range=(2.0, 4.0)))
    assert setter.call_args_list == [call("axis:0", 1), call("axis:1", 2)] * 2
    setter.reset_mock()
    DatovizSession._configure_guides(renderer, positioned_scene(), scene.panels[0].id)
    assert setter.call_args_list == [call("axis:0", 0), call("axis:1", 0)]


@pytest.mark.parametrize("position,value", [("start", 1), ("end", 2)])
def test_extra_axis_and_colorbar_setters(renderer, position, value):
    scene = positioned_scene(x=position, bar=position)
    guide = scene.axis_guides[0]
    dvz = renderer.dvz
    dvz.dvz_axis_set_label_position = Mock(return_value=0)
    dvz.dvz_colorbar_set_title_position = Mock(return_value=0)
    _update_extra_axis(renderer, _ExtraAxis("extra", guide.dimension, guide))
    dvz.dvz_axis_set_label_position.assert_called_once_with("extra", value)
    renderer.add_colorbar_guide(scene.colorbar_guides[0])
    dvz.dvz_colorbar_set_title_position.assert_called_once_with("colorbar", value)


def test_failed_axis_setter_is_diagnostic(renderer):
    renderer.dvz.dvz_axis_set_label_position = Mock(return_value=-1)
    scene = positioned_scene(y="end")
    with pytest.raises(DatovizV04Unsupported, match="dvz_axis_set_label_position"):
        DatovizSession._configure_guides(renderer, scene, scene.panels[0].id)


def test_failed_setter_does_not_publish_colorbar(renderer):
    renderer.dvz.dvz_colorbar_set_title_position = Mock(return_value=-1)
    with pytest.raises(DatovizV04Unsupported, match="dvz_colorbar_set_title_position"):
        renderer.add_colorbar_guide(positioned_scene(bar="end").colorbar_guides[0])
    assert not renderer.colorbars


@pytest.mark.parametrize("family", ["y", "bar"])
@pytest.mark.parametrize("position", ["start", "end"])
def test_browser_refuses_before_import(monkeypatch, family, position):
    scene = positioned_scene(**{family: position})
    monkeypatch.setattr(scene_calls, "_load_scene_calls", lambda _: pytest.fail("native load"))
    with pytest.raises(scene_calls.SceneCallsExportUnsupported, match="label_position") as exc:
        scene_calls.export_scene_calls(scene)
    assert exc.value.code is scene_calls.SceneCallsCode.UNSUPPORTED_SCENE_FEATURE
    assert position in exc.value.detail


def test_browser_center_reaches_existing_loader(monkeypatch):
    scene = s1_full_scene()
    load = Mock(side_effect=RuntimeError("loader reached"))
    monkeypatch.setattr(scene_calls, "_load_scene_calls", load)
    with pytest.raises(RuntimeError, match="loader reached"):
        scene_calls.export_scene_calls(scene)
    load.assert_called_once_with(None)


@pytest.mark.parametrize("missing", ["get", "set", "enum"])
def test_reverse_title_requires_a_complete_native_api(renderer, missing):
    from gsp.protocol import COLORBAR_TITLE_DIRECTION_CAPABILITY

    dvz = renderer.dvz
    dvz.dvz_colorbar_set_title_direction = Mock(return_value=0) if missing != "set" else None
    dvz.dvz_colorbar_get_title_direction = Mock(return_value=0) if missing != "get" else None
    dvz.DVZ_COLORBAR_TITLE_DIRECTION_REVERSE = 1 if missing != "enum" else None
    guide = replace(positioned_scene().colorbar_guides[0], title_direction="reverse")
    assert (
        COLORBAR_TITLE_DIRECTION_CAPABILITY
        not in gsp_capability_snapshot_from_datoviz(None, dvz=dvz).extensions
    )
    with pytest.raises(DatovizV04Unsupported, match="title_direction"):
        renderer.add_colorbar_guide(guide)
