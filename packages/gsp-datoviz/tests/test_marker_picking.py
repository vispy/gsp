"""Item picking across marker pipelines, including retained edits."""

import os
from dataclasses import replace

import numpy as np
import pytest

import gsp.protocol as gp
from gsp import Scene
from gsp.backends import SessionRequest
from gsp_datoviz.session import DatovizSession

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
path = gp.MarkerSymbol(
    "path", ((0.1, -0.2), (0.5, -0.2), (0.5, 0.2), (0.1, 0.2), (0.0, 0.0)), (1, 2, 2, 2, 79)
)
polygon = gp.MarkerSymbol("polygon", ((-0.5, -0.5), (0.5, -0.5), (0.0, 0.5)))


def _scene(*visuals):
    view = gp.View2D("view", "main", (0.0, 1.0), (0.0, 1.0))
    return Scene(
        "pick",
        (gp.Panel("main"),),
        gp.full_target_panel_layout("main"),
        visuals=visuals,
        attachments=tuple(gp.VisualAttachment(v.id, "main", view.id) for v in visuals),
        views2d=(view,),
        canvas_size=gp.CanvasSize.pixel_exact(320, 160),
    )


def _marks(shape=gp.MarkerShape.DISC, size=32.0):
    return gp.MarkerVisual(
        "marks",
        np.array([[0.25, 0.5], [0.5, 0.5]]),
        shape,
        np.array([[255, 0, 0, 255], [0, 255, 0, 255]], np.uint8),
        sizes=size,
        angle=0.35,
        coordinate_space=gp.CoordinateSpace.DATA,
        source_indices=np.array([2, 7], np.int64),
    )


def _pick(session, x=160.0, y=80.0):
    result = session.query(
        gp.QueryRequest(
            id="click",
            panel_id="main",
            coordinate=(x, y),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(gp.QueryPayload.IDENTITY,),
        )
    )
    assert result.status in (gp.QueryStatus.HIT, gp.QueryStatus.MISS), result
    if result.hit:
        assert result.hits[0].item_id == result.item_id
        return result.visual_id, result.item_id
    return None


@pytest.mark.parametrize(
    "invalid", [np.array([1]), np.array([1, -1]), np.array([[1, 2]]), np.array([1.0, 2.0])]
)
def test_marker_indices_validate(invalid):
    with pytest.raises((TypeError, ValueError), match="source_indices"):
        replace(_marks(), source_indices=invalid)


@native
@pytest.mark.parametrize("shape", [gp.MarkerShape.DISC, polygon, path])
def test_pick_circle_and_follow_an_edit(shape):
    visual = _marks(shape)
    scene = _scene(visual)
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        handle = renderer.visuals["marks"]
        assert _pick(session) == ("marks", 7)
        assert _pick(session, 80.0) == ("marks", 2)
        assert _pick(session, 173.0) == ("marks", 7)
        assert _pick(session, 173.0, 93.0) is None
        updated = replace(
            visual,
            positions=np.array([[0.25, 0.5], [0.75, 0.5]]),
            sizes=40.0,
            angle=0.85,
            fill_colors=visual.fill_colors[::-1].copy(),
        )
        session.update_scene_2d(_scene(updated), expected_revision=session.scene_revision(scene.id))
        assert renderer.visuals["marks"] is handle
        assert _pick(session) is None
        assert _pick(session, 258.0) == ("marks", 7)


@native
def test_pick_hollow_center():
    visual = replace(_marks(), fill_colors=np.zeros((2, 4), np.uint8), stroke_width=2.0)
    with DatovizSession(request=SessionRequest()) as session:
        session.render(_scene(visual))
        assert _pick(session) == ("marks", 7)


@native
@pytest.mark.parametrize("radius,expected", [(4.0, ("marks", 7)), (0.0, None)])
def test_pick_minimum_radius(radius, expected):
    with DatovizSession(request=SessionRequest(), marker_pick_radius_px=radius) as session:
        session.render(_scene(_marks(size=1.0)))
        assert _pick(session, 163.0) == expected


@native
def test_stock_pick_maps_source_index():
    batch = gp.StockMarkerBatchV1(
        "batch",
        np.array([[0.5, 0.5]]),
        np.array([7], np.uint32),
        np.array([24.0]),
        gp.StockMarkerStyleV1(gp.StockMarkerProfile.DISC),
        8,
        face_rgba8=np.full((1, 4), 255, np.uint8),
        edge_rgba8=None,
    )
    with DatovizSession(request=SessionRequest()) as session:
        session.render(_scene(batch))
        assert _pick(session) == ("batch", 7)


def _points():
    return gp.PointVisual(
        "points",
        np.array([[0.25, 0.5], [0.5, 0.5]]),
        np.array([[255, 0, 0, 255], [0, 255, 0, 255]], np.uint8),
        sizes=1.0,
        coordinate_space=gp.CoordinateSpace.DATA,
        source_indices=np.array([2, 7], np.int64),
    )


@pytest.mark.parametrize("factory", [_marks, _points])
def test_reject_masked_rows(factory):
    with pytest.raises(TypeError, match="source_indices"):
        replace(factory(), source_indices=np.ma.array([1, -7], mask=[False, True]))
    assert not factory().source_indices.flags.writeable


@native
@pytest.mark.parametrize("radius,expected", [(4.0, ("points", 7)), (0.0, None)])
def test_pick_minimum_radius_point(radius, expected):
    with DatovizSession(request=SessionRequest(), marker_pick_radius_px=radius) as session:
        session.render(_scene(_points()))
        assert _pick(session, 163.0) == expected


@native
@pytest.mark.parametrize("alpha,expected", [(255, ("front", 7)), (0, ("marks", 7))])
def test_overlap_frontmost_visible(alpha, expected):
    front = replace(
        _marks(), id="front", fill_colors=np.array([[0, 0, 255, 255], [0, 0, 255, alpha]], np.uint8)
    )
    with DatovizSession(request=SessionRequest()) as session:
        session.render(_scene(_marks(), front))
        assert _pick(session) == expected


@native
def test_circle_can_extend_into_plot():
    visual = replace(_marks(), positions=np.array([[0.25, 0.5], [-0.015625, 0.5]]))
    with DatovizSession(request=SessionRequest()) as session:
        session.render(_scene(visual))
        assert _pick(session, 3.0) == ("marks", 7)
        assert _pick(session, 18.0) is None


@pytest.mark.parametrize("radius", [-1.0, np.nan, np.inf, 1e100])
def test_invalid_radius_fails_before_render(radius):
    with pytest.raises(ValueError, match="marker_pick_radius_px"):
        DatovizSession(request=SessionRequest(), marker_pick_radius_px=radius)


@pytest.mark.parametrize("factory", [_points, _marks])
def test_invalid_compact_row_is_not_reported_as_an_artist_row(factory):
    from gsp._source_rows import source_item_ids

    v = factory()
    raw = gp.QueryResult(
        request_id="hover",
        status=gp.QueryStatus.HIT,
        hit=True,
        panel_coordinate=(20.0, 10.0),
        visual_id=v.id,
        item_id=2,
    )
    result = source_item_ids(_scene(v), raw)
    assert not result.hit and result.status is gp.QueryStatus.FAILED


def test_marker_query_reports_missing_runtime_capability(monkeypatch):
    monkeypatch.setattr("gsp_datoviz.session.import_datoviz_v04", object)
    scene = _scene(_marks())
    with DatovizSession(request=SessionRequest()) as session:
        monkeypatch.setattr(session, "_query_target", lambda scene_id: (scene, object()))
        result = session.query(gp.QueryRequest(id="q", panel_id="main", coordinate=(1.0, 1.0)))
        assert result.status is gp.QueryStatus.UNSUPPORTED
        assert "dvz_marker_set_pick_radius" in result.diagnostic
