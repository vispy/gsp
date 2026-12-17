"""Public ordinary-scene snapshots and transactional native value updates."""

from dataclasses import replace
from types import SimpleNamespace
from threading import Thread

import numpy as np
import pytest
from gsp import Retained2DSession
from test_retained_point_updates import retained as retained


def test_retained_public_protocol_preserves_resources_and_observes_native_view(retained):
    session, scene, point, renderer, dvz = retained
    assert isinstance(session, Retained2DSession)
    moved = replace(scene.views2d[0], x_range=(-5, 5))
    renderer.live_navigations["test"] = SimpleNamespace(view=moved, close=lambda: None)
    assert session.view2d_snapshot() == (moved,)
    # A data update explicitly carries current views, leaving the pan untouched.
    new = replace(point, positions=np.array([[0.25, 0.5]], np.float32))
    before = len(dvz.calls)
    revision = session.update_scene_2d(
        replace(scene, visuals=(new,), views2d=(moved,)), expected_revision=0
    )
    assert revision == 1
    assert session._scene_renderers[scene.id][1] is renderer
    assert renderer.live_navigations["test"].view is moved
    calls = dvz.calls[before:]
    assert not any(c[0] in ("point", "scene", "figure") for c in calls)
    assert not any(c[0] == "set_data" and c[2] == "color" for c in calls)
    assert session.view2d_snapshot() == (moved,)


def test_invalid_update_or_revision_preserves_scene_and_performs_no_upload(retained):
    session, scene, point, renderer, dvz = retained
    before = len(dvz.calls)
    for revision in (-1, True):
        with pytest.raises(ValueError, match="revision"):
            session.update_scene_2d(scene, expected_revision=revision)
    bad = replace(point, positions=np.zeros((2, 2), np.float32), colors=np.zeros((2, 4), np.uint8))
    with pytest.raises(ValueError, match="point count"):
        session.update_scene_2d(replace(scene, visuals=(bad,)), expected_revision=0)
    assert len(dvz.calls) == before
    assert session._scene_renderers[scene.id][0] is scene
    assert not session._closed


def test_native_failure_closes_session_instead_of_publishing_partial_state(retained, monkeypatch):
    session, scene, point, renderer, dvz = retained
    new = replace(point, positions=np.array([[0.25, 0.5]], np.float32))

    def fail(*a):
        raise RuntimeError("upload failed")

    monkeypatch.setattr(dvz, "dvz_visual_set_data", fail)
    with pytest.raises(RuntimeError, match="upload failed"):
        session.update_scene_2d(replace(scene, visuals=(new,)), expected_revision=0)
    assert session._closed


def test_retained_snapshot_requires_owner_thread(retained):
    session, *_ = retained
    failures = []

    def work():
        try:
            session.view2d_snapshot()
        except RuntimeError as error:
            failures.append(str(error))

    thread = Thread(target=work)
    thread.start()
    thread.join()
    assert len(failures) == 1 and "owning GUI thread" in failures[0]


def test_retained_path_updates_preserve_native_resource_and_preflight_batch(retained):
    from gsp.protocol import PathVisual, CoordinateSpace, VisualAttachment, StrokeCap

    session, scene, point, _, dvz = retained
    path = PathVisual(
        "line",
        np.array([[0, 0], [1, 1]], np.float64),
        (2,),
        np.array([[255, 0, 0, 255]], np.uint8),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    scene = replace(
        scene,
        visuals=(point, path),
        attachments=(*scene.attachments, VisualAttachment(path.id, "panel:main", "view:main")),
    )
    renderer = session.render(scene)
    native = renderer.visuals[path.id]
    # Exercise bookkeeping for runtimes that retain CPU-mapped DATA positions.
    renderer.retained_view2d_position_uploads.append(
        SimpleNamespace(visual_id=path.id, positions=path.positions)
    )
    revision = session.scene_revision(scene.id)
    before = len(dvz.calls)
    invalid = replace(path, cap=StrokeCap.ROUND)
    with pytest.raises(ValueError, match="cap"):
        session.update_scene_2d(
            replace(scene, visuals=(replace(point, sizes=9.0), invalid)), expected_revision=revision
        )
    assert len(dvz.calls) == before
    replacement = replace(
        path, positions=np.array([[0.1, 0.3], [0.8, 0.9]], np.float64), widths=3.0
    )
    assert (
        session.update_scene_2d(
            replace(scene, visuals=(point, replacement)), expected_revision=revision
        )
        == revision + 1
    )
    assert renderer.visuals[path.id] is native
    calls = dvz.calls[before:]
    assert not any(c[0] in ("path", "scene", "figure", "path_subpaths") for c in calls)
    assert not any(c[0] == "set_data" and c[2] == "color" for c in calls)
    uploads = [u for u in renderer.retained_view2d_position_uploads if u.visual_id == path.id]
    assert uploads and uploads[0].positions is replacement.positions


@pytest.fixture
def retained_bars(monkeypatch, request):
    from gsp import Scene
    from gsp.protocol import (
        CoordinateSpace,
        Panel,
        PrimitiveTopology,
        PrimitiveVisual,
        View2D,
        VisualAttachment,
        full_target_panel_layout,
    )
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession
    from test_datoviz_v04_protocol_renderer import FakeDatovizV04WithPrimitive

    dvz = FakeDatovizV04WithPrimitive()
    monkeypatch.setattr("gsp_datoviz.session.import_datoviz_v04", lambda: dvz)
    session = DatovizSession(request=SessionRequest())
    bars = PrimitiveVisual(
        "bars",
        PrimitiveTopology.TRIANGLE_LIST,
        np.array([[0, 0], [1, 0], [1, 2], [0, 0], [1, 2], [0, 2]], np.float64),
        np.tile(np.array([[40, 120, 200, 255]], np.uint8), (6, 1)),
        coordinate_space=CoordinateSpace.DATA,
    )
    scene = Scene(
        "scene:bars",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        visuals=(bars,),
        views2d=(View2D("view:main", "panel:main", (-1, 2), (-1, 4)),),
        attachments=(VisualAttachment(bars.id, "panel:main", "view:main"),),
    )
    if getattr(request, "param", None) == "scalar":
        from gsp.protocol import ScalarColorDomain, ScalarColorEncoding, ScalarColorSlot
        from test_datoviz_v04_protocol_renderer import _test_color_scale

        scale = _test_color_scale()
        encoding = ScalarColorEncoding(
            ScalarColorSlot.COLOR,
            np.arange(6, dtype=float),
            scale.id,
            domain=ScalarColorDomain.VERTEX,
        )
        bars = replace(bars, colors=None, color_encoding=encoding)
        scene = replace(scene, visuals=(bars,), color_scales=(scale,))
    renderer = session.render(scene)
    yield session, scene, bars, renderer, dvz
    session.close()


@pytest.mark.parametrize("retained_bars", ["scalar"], indirect=True)
def test_retained_primitive_scalar_positions_preserve_mapping(retained_bars):
    session, scene, bars, renderer, dvz = retained_bars
    before = len(dvz.calls)
    changed = replace(bars, color_encoding=replace(bars.color_encoding, values=np.zeros(6)))
    with pytest.raises(ValueError, match="color_encoding"):
        session.update_scene_2d(replace(scene, visuals=(changed,)), expected_revision=0)
    assert len(dvz.calls) == before
    moved = replace(bars, positions=bars.positions + 1)
    assert session.update_scene_2d(replace(scene, visuals=(moved,)), expected_revision=0) == 1
    assert not any(c[0] == "set_data" and c[2] == "color" for c in dvz.calls[before:])
    assert session._scene_renderers[scene.id][0].visuals[0].color_encoding is bars.color_encoding


def test_retained_primitive_updates_keep_native_handle_and_upload_only_changes(retained_bars):
    session, scene, bars, renderer, dvz = retained_bars
    native = renderer.visuals[bars.id]
    renderer.retained_view2d_position_uploads.append(
        SimpleNamespace(visual_id=bars.id, positions=bars.positions)
    )
    taller = bars.positions.copy()
    taller[[2, 4, 5], 1] = 3
    replacement = replace(bars, positions=taller)
    before = len(dvz.calls)
    assert session.update_scene_2d(replace(scene, visuals=(replacement,)), expected_revision=0) == 1
    assert renderer.visuals[bars.id] is native
    assert session._scene_renderers[scene.id][1] is renderer
    calls = dvz.calls[before:]
    assert not any(c[0] in ("primitive", "scene", "figure", "set_index_data") for c in calls)
    uploads = [c for c in calls if c[0] in ("set_data", "set_data_many")]
    names = [c[2] for c in uploads if c[0] == "set_data"]
    assert "color" not in names
    assert names == ["position"] or any(c[0] == "set_data_many" for c in uploads)
    retained = [u for u in renderer.retained_view2d_position_uploads if u.visual_id == bars.id]
    assert retained[0].positions is replacement.positions
    stored = session._scene_renderers[scene.id][0]
    assert stored.visuals[0].positions is replacement.positions
    # Color-only replacement uploads only colors and reuses the accepted positions.
    recolor = replace(replacement, colors=np.tile(np.array([[200, 80, 40, 255]], np.uint8), (6, 1)))
    before = len(dvz.calls)
    assert session.update_scene_2d(replace(scene, visuals=(recolor,)), expected_revision=1) == 2
    names = [c[2] for c in dvz.calls[before:] if c[0] == "set_data"]
    assert "position" not in names


@pytest.mark.parametrize("change", ["vertices", "topology"])
def test_retained_primitive_structure_rejected_without_native_calls(retained_bars, change):
    from gsp.protocol import PrimitiveTopology

    session, scene, bars, renderer, dvz = retained_bars
    if change == "vertices":
        bad = replace(bars, positions=bars.positions[:3], colors=bars.colors[:3])
    else:
        bad = replace(bars, topology=PrimitiveTopology.TRIANGLE_STRIP)
    before = len(dvz.calls)
    with pytest.raises(ValueError, match="primitive"):
        session.update_scene_2d(replace(scene, visuals=(bad,)), expected_revision=0)
    assert len(dvz.calls) == before
    assert session._scene_renderers[scene.id][0] is scene
    assert session.scene_revision(scene.id) == 0 and not session._closed


def test_retained_primitive_native_failure_closes_session(retained_bars, monkeypatch):
    session, scene, bars, renderer, dvz = retained_bars

    def fail(*a):
        raise RuntimeError("upload failed")

    monkeypatch.setattr(dvz, "dvz_visual_set_data", fail)
    monkeypatch.setattr(dvz, "dvz_visual_set_data_many", fail, raising=False)
    moved = replace(bars, positions=bars.positions + 1)
    with pytest.raises(RuntimeError, match="upload failed"):
        session.update_scene_2d(replace(scene, visuals=(moved,)), expected_revision=0)
    assert session._closed


@pytest.fixture
def retained_markers(monkeypatch):
    from gsp import Scene
    from gsp.protocol import (
        CoordinateSpace,
        MarkerShape,
        MarkerVisual,
        Panel,
        View2D,
        VisualAttachment,
        full_target_panel_layout,
    )
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession
    from test_datoviz_v04_protocol_renderer import FakeDatovizV04

    dvz = FakeDatovizV04()
    monkeypatch.setattr("gsp_datoviz.session.import_datoviz_v04", lambda: dvz)
    session = DatovizSession(request=SessionRequest())
    markers = MarkerVisual(
        "markers",
        np.array([[0, 0], [1, 2], [2, 1]], np.float64),
        MarkerShape.TRIANGLE,
        fill_colors=np.tile(np.array([[40, 120, 200, 255]], np.uint8), (3, 1)),
        sizes=np.array([8, 9, 10], np.float32),
        angle=np.pi,
        coordinate_space=CoordinateSpace.DATA,
    )
    scene = Scene(
        "scene:markers",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        visuals=(markers,),
        views2d=(View2D("view:main", "panel:main", (-1, 3), (-1, 3)),),
        attachments=(VisualAttachment(markers.id, "panel:main", "view:main"),),
    )
    renderer = session.render(scene)
    yield session, scene, markers, renderer, dvz
    session.close()


def test_retained_marker_updates_keep_native_handle_and_upload_only_changes(retained_markers):
    session, scene, markers, renderer, dvz = retained_markers
    native = renderer.visuals[markers.id]
    renderer.retained_view2d_position_uploads.append(
        SimpleNamespace(visual_id=markers.id, positions=markers.positions)
    )
    moved = replace(markers, positions=markers.positions + 0.5)
    before = len(dvz.calls)
    assert session.update_scene_2d(replace(scene, visuals=(moved,)), expected_revision=0) == 1
    assert renderer.visuals[markers.id] is native
    calls = dvz.calls[before:]
    assert not any(c[0] in ("marker", "scene", "figure") for c in calls)
    names = [c[2] for c in calls if c[0] == "set_data"]
    assert "shape" not in names and "angle" not in names and "color" not in names
    assert names == ["position"] or any(c[0] == "set_data_many" for c in calls)
    uploads = [u for u in renderer.retained_view2d_position_uploads if u.visual_id == markers.id]
    assert uploads and uploads[0].positions is moved.positions
    recolor = replace(
        moved,
        fill_colors=np.tile(np.array([[200, 80, 40, 255]], np.uint8), (3, 1)),
        sizes=np.array([12, 12, 12], np.float32),
    )
    before = len(dvz.calls)
    assert session.update_scene_2d(replace(scene, visuals=(recolor,)), expected_revision=1) == 2
    names = [c[2] for c in dvz.calls[before:] if c[0] == "set_data"]
    assert "position" not in names and "shape" not in names


def test_retained_marker_structure_rejected_without_native_calls(retained_markers):
    from gsp.protocol import MarkerShape

    session, scene, markers, renderer, dvz = retained_markers
    before = len(dvz.calls)
    for bad in (
        replace(markers, shape=MarkerShape.SQUARE),
        replace(
            markers,
            positions=markers.positions[:2],
            fill_colors=markers.fill_colors[:2],
            sizes=markers.sizes[:2],
        ),
    ):
        with pytest.raises(ValueError, match="marker"):
            session.update_scene_2d(replace(scene, visuals=(bad,)), expected_revision=0)
    assert len(dvz.calls) == before
    assert session._scene_renderers[scene.id][0] is scene
    assert session.scene_revision(scene.id) == 0 and not session._closed


def test_retained_marker_native_failure_closes_session(retained_markers, monkeypatch):
    session, scene, markers, renderer, dvz = retained_markers

    def fail(*a):
        raise RuntimeError("upload failed")

    monkeypatch.setattr(dvz, "dvz_visual_set_data", fail)
    monkeypatch.setattr(dvz, "dvz_visual_set_data_many", fail, raising=False)
    moved = replace(markers, positions=markers.positions + 1)
    with pytest.raises(RuntimeError, match="upload failed"):
        session.update_scene_2d(replace(scene, visuals=(moved,)), expected_revision=0)
    assert session._closed


def test_range_only_copy_skips_visual_preflight_but_checks_revision(retained, monkeypatch):
    from gsp_datoviz import retained as adapter

    session, scene, point, renderer, dvz = retained
    moved = replace(scene.views2d[0], x_range=(-5, 5))
    proposed = replace(scene, views2d=(moved,))
    calls = []
    original = adapter.prepare_retained_2d_update

    def prepare(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(adapter, "prepare_retained_2d_update", prepare)
    assert session.update_scene_2d(proposed, expected_revision=0) == 1
    assert session.view2d_snapshot() == (moved,)
    assert not calls
    with pytest.raises(ValueError, match="revision"):
        session.update_scene_2d(scene, expected_revision=0)
    changed = replace(proposed, visuals=(replace(point, sizes=5.0),))
    assert session.update_scene_2d(changed, expected_revision=1) == 2
    assert calls == [True]
