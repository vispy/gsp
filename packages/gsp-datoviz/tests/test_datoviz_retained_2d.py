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
