"""GSP-VIS-023 artist transform, footprint and query snapshots."""

from dataclasses import replace
import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    CanvasSize,
    CoordinateMapping2D,
    CoordinateSpace,
    PathVisual,
    QueryPayload,
    QueryRequest,
    QueryStatus,
    View2D,
)
from gsp_matplotlib.session import MatplotlibSession


@pytest.mark.parametrize("fraction_axis", [0, 1])
def test_mixed_reference_query_after_navigation(fraction_axis):
    points = np.array([[0.2, 0], [0.8, 0]], np.float64)
    mapping = (
        CoordinateMapping2D("plot-fraction", "data")
        if not fraction_axis
        else CoordinateMapping2D("data", "plot-fraction")
    )
    path = PathVisual(
        "line:ref",
        points[:, ::-1].copy() if fraction_axis else points,
        (2,),
        np.array([[240, 20, 20, 255]], np.uint8),
        4.0,
        coordinate_space=CoordinateSpace.DATA,
        coordinate_mapping=mapping,
    )
    view = View2D("view:ref", "panel:main", x_range=(-1.0, 1.0), y_range=(-1.0, 1.0))
    scene = single_panel_scene(
        id="scene:ref", view2d=view, visuals=(path,), canvas_size=CanvasSize.pixel_exact(480, 360)
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        session.render(scene)
        req = QueryRequest(
            "request",
            "panel:main",
            (0.0, 0.0),
            requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE),
        )
        hit = session.query(req)
        assert hit.hit and hit.coordinate_mapping == hit.hits[0].coordinate_mapping == mapping
        assert hit.visual_coordinate[fraction_axis] == pytest.approx(0.5)
        assert hit.data_coordinate is None and hit.visual_id == path.id
        assert (
            session.query(
                replace(req, coordinate=(0.0, 0.9) if fraction_axis else (0.9, 0.0))
            ).status
            is QueryStatus.MISS
        )
        assert session.query(replace(req, view_snapshot_id="stale:old")).status is QueryStatus.STALE
        assert (
            session.query(replace(req, requested_payload=(QueryPayload.COLOR,))).status
            is QueryStatus.UNSUPPORTED
        )
        _, render = session._query_target(scene.id)
        axes = render.axes_for_panel("panel:main")
        setter = axes.set_ylim if fraction_axis else axes.set_xlim
        setter(-1, 3)
        stale = session.query(replace(req, view_snapshot_id=hit.view_snapshot_id))
        assert stale.status is QueryStatus.STALE
        after = session.query(req)
        assert after.hit and after.visual_coordinate[fraction_axis] == pytest.approx(0.25)
