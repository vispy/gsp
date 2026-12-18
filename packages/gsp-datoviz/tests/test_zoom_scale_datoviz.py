"""Draw setter boundary tests; spies establish call/array behavior, not GPU uploads."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, PointVisual, View2D
from gsp.zoom_scale import ZoomScale
from gsp_datoviz._zoom_scale import prepare_scale, retain_scale, update_scales
from gsp_datoviz.native_api import DatovizV04Unsupported


@pytest.mark.parametrize("count", [1000, 1000000])
def test_retained_scale_is_per_draw_and_preserves_arrays(count):
    visual = PointVisual(
        "point:test",
        np.zeros((count, 2), np.float32),
        np.full((count, 4), 255, np.uint8),
        sizes=np.resize(np.array([0, 3, 7], np.float32), count),
        coordinate_space=CoordinateSpace.DATA,
        zoom_scale=ZoomScale(0.5),
    )
    calls = []
    renderer = SimpleNamespace(
        view=View2D("view:test", "panel:test"),
        _diameter_scale_draws={},
        dvz=SimpleNamespace(
            dvz_point_set_size_scale=lambda native, value: calls.append((native, value))
        ),
    )
    arrays = (visual.positions, visual.colors, visual.sizes)
    contents = [a.tobytes() for a in arrays]
    retain_scale(renderer, visual, 42, "point", prepare_scale(renderer, visual, "point"))
    update_scales(renderer, replace(renderer.view, x_range=(-0.25, 0.25), y_range=(-0.25, 0.25)))
    update_scales(renderer, renderer.view)
    assert calls == [(42, 1), (42, 2), (42, 1)]
    assert all(a is b for a, b in zip(arrays, (visual.positions, visual.colors, visual.sizes)))
    assert contents == [a.tobytes() for a in arrays]


def test_missing_native_capability_and_partial_failure_are_explicit():
    visual = PointVisual(
        "point:test",
        np.zeros((1, 2), np.float32),
        np.full((1, 4), 255, np.uint8),
        coordinate_space=CoordinateSpace.DATA,
        zoom_scale=ZoomScale(0.5),
    )
    closed = []
    renderer = SimpleNamespace(
        view=View2D("view:test", "panel:test"),
        dvz=SimpleNamespace(),
        _diameter_scale_draws={},
        close=lambda: closed.append(True),
    )
    with pytest.raises(DatovizV04Unsupported, match="capability"):
        prepare_scale(renderer, visual, "point")
    renderer._diameter_scale_draws["point:test"] = (visual, 42, lambda native, value: -1)
    with pytest.raises(DatovizV04Unsupported, match="rejected"):
        update_scales(renderer, renderer.view)
    assert closed == [True]


def test_session_query_rejects_before_native_query_access():
    from gsp import Scene
    from gsp.protocol import Panel, VisualAttachment, full_target_panel_layout, QueryRequest
    from gsp_datoviz.session import DatovizSession

    visual = PointVisual(
        "point:test",
        np.zeros((1, 2), np.float32),
        np.full((1, 4), 255, np.uint8),
        coordinate_space=CoordinateSpace.DATA,
        zoom_scale=ZoomScale(0.5),
    )
    view = View2D("view:test", "panel:test")
    scene = Scene(
        "scene:test",
        (Panel("panel:test"),),
        full_target_panel_layout("panel:test"),
        visuals=(visual,),
        views2d=(view,),
        attachments=(VisualAttachment(visual.id, view.panel_id, view.id),),
    )
    session = SimpleNamespace(_require_open=lambda: None, _query_target=lambda _: (scene, object()))
    answer = DatovizSession.query(session, QueryRequest("query:test", view.panel_id, (0, 0)))
    assert not answer.hits
    assert "unsupported" in str(answer).lower()
