"""Conservative selection of the qualified scaled native disc picking profile."""

from dataclasses import replace
import numpy as np
import pytest
from gsp import Scene
from gsp.protocol import (
    Panel,
    PointVisual,
    MarkerVisual,
    MarkerShape,
    View2D,
    VisualAttachment,
    CoordinateSpace,
    QueryRequest,
    QueryPayload,
    QueryScope,
    QueryCoordinateSpace,
    full_target_panel_layout,
)
from gsp.zoom_scale import ZoomScale
from gsp_datoviz._scaled_point_query import diagnostic as draw_diagnostic, certify_uploaded_draw
from types import SimpleNamespace


def renderer_for(scene):
    native = object()
    r = SimpleNamespace(
        _closed=False, visuals={scene.visuals[0].id: native}, _scaled_point_query_draws={}
    )
    if isinstance(scene.visuals[0], PointVisual):
        certify_uploaded_draw(r, scene.visuals[0], native)
    return r


def diagnostic(scene, request):
    return draw_diagnostic(scene, request, renderer_for(scene))


def scene():
    p = PointVisual(
        "point:test",
        np.zeros((1, 2), np.float32),
        np.full((1, 4), 255, np.uint8),
        coordinate_space=CoordinateSpace.DATA,
        sizes=10,
        zoom_scale=ZoomScale(0.5),
    )
    v = View2D("view:test", "panel:test")
    return Scene(
        "scene:test",
        (Panel(v.panel_id),),
        full_target_panel_layout(v.panel_id),
        visuals=(p,),
        views2d=(v,),
        attachments=(VisualAttachment(p.id, v.panel_id, v.id),),
    )


def query():
    return QueryRequest(
        "query:test",
        "panel:test",
        (128, 128),
        coordinate_space=QueryCoordinateSpace.PANEL,
        requested_payload=(QueryPayload.IDENTITY,),
    )


def test_ordinary_point_profile_accepts():
    assert diagnostic(scene(), query()) is None


@pytest.mark.parametrize(
    "change",
    [
        dict(scope=QueryScope.GUIDES),
        dict(scope=QueryScope.ALL_RENDERED),
        dict(coordinate_space=QueryCoordinateSpace.DATA),
        dict(requested_payload=(QueryPayload.COLOR,)),
        dict(requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE)),
        dict(panel_id="panel:other"),
    ],
)
def test_unqualified_requests_refuse(change):
    assert diagnostic(scene(), replace(query(), **change)) is not None


def test_markers_and_overlaid_occluders_refuse():
    s = scene()
    p = s.visuals[0]
    marker = MarkerVisual(
        p.id,
        p.positions,
        MarkerShape.SQUARE,
        fill_colors=p.colors,
        coordinate_space=CoordinateSpace.DATA,
        zoom_scale=p.zoom_scale,
    )
    assert diagnostic(replace(s, visuals=(marker,)), query()) is not None
    other = replace(p, id="point:other")
    assert (
        diagnostic(
            replace(
                s,
                visuals=(p, other),
                attachments=(*s.attachments, replace(s.attachments[0], visual_id=other.id)),
            ),
            query(),
        )
        is not None
    )


def test_zero_and_transparent_points_refuse():
    s = scene()
    p = s.visuals[0]
    assert diagnostic(replace(s, visuals=(replace(p, sizes=0),)), query()) is not None
    transparent = np.array([[255, 255, 255, 0]], np.uint8)
    assert diagnostic(replace(s, visuals=(replace(p, colors=transparent),)), query()) is not None


@pytest.mark.parametrize("count", [1000, 1000000])
def test_repeated_queries_never_rescan_uploaded_arrays(monkeypatch, count):
    s = scene()
    p = replace(
        s.visuals[0],
        positions=np.zeros((count, 2), np.float32),
        colors=np.full((count, 4), 255, np.uint8),
        sizes=np.full(count, 10, np.float32),
    )
    s = replace(s, visuals=(p,))
    r = renderer_for(s)

    def forbidden(*args, **kwargs):
        raise AssertionError("repeated query rescanned uploaded arrays")

    monkeypatch.setattr("gsp_datoviz._scaled_point_query.np.any", forbidden)
    for _ in range(100):
        assert draw_diagnostic(s, query(), r) is None


def test_certificate_is_bound_to_visual_and_native_identity():
    s = scene()
    r = renderer_for(s)
    assert draw_diagnostic(s, query(), r) is None
    copied = replace(s, visuals=(replace(s.visuals[0]),))
    assert "matching uploaded" in draw_diagnostic(copied, query(), r)
    r.visuals[s.visuals[0].id] = object()
    assert "matching uploaded" in draw_diagnostic(s, query(), r)
    r = renderer_for(s)
    r._closed = True
    assert "matching uploaded" in draw_diagnostic(s, query(), r)


def test_unuploaded_and_replaced_ineligible_draws_never_reuse_certificate():
    s = scene()
    r = renderer_for(s)
    r._scaled_point_query_draws.clear()
    assert "matching uploaded" in draw_diagnostic(s, query(), r)
    bad = replace(s.visuals[0], sizes=0)
    native = object()
    certify_uploaded_draw(r, bad, native)
    r.visuals[bad.id] = native
    assert "strictly positive" in draw_diagnostic(replace(s, visuals=(bad,)), query(), r)
    assert "matching uploaded" in draw_diagnostic(s, query(), r)


def test_datalim_rendering_does_not_expand_pick_profile():
    from gsp.protocol import AspectAdjustable, AspectPolicy

    s = scene()
    view = replace(
        s.views2d[0], aspect_policy=AspectPolicy.EQUAL, aspect_adjustable=AspectAdjustable.DATALIM
    )
    assert "automatic aspect" in diagnostic(replace(s, views2d=(view,)), query())
