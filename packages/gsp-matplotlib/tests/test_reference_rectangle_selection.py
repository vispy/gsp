from dataclasses import replace
from gsp.backends import SessionRequest
import gsp.protocol as gp
from gsp_matplotlib.session import MatplotlibSession
from conformance.p038_support import single_panel_scene
import pytest
import numpy as np


def rectangle_scene(*, reverse=False, shift=0):
    corners = (
        np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75], [0.25, 0.25]]) + shift
    )
    visual = gp.PathVisual(
        "bars",
        np.concatenate([corners, corners]),
        (5, 5),
        np.array([[255, 0, 0, 128], [255, 0, 0, 128]], np.uint8),
        8.0,
        coordinate_space=gp.CoordinateSpace.DATA,
        coverage=gp.PathCoverage.SINGLE_PAINT_RECTANGLE,
        paint_operations=(gp.PathPaintOperation(0, 1, 1), gp.PathPaintOperation(1, 1, 2**63 - 1)),
    )
    limits = (float(shift), float(shift + 1))
    view = gp.View2D("view", "panel", x_range=limits[::-1] if reverse else limits, y_range=limits)
    return single_panel_scene(
        id="scene",
        view2d=view,
        visuals=(visual,),
        canvas_size=gp.CanvasSize.reference_px(300, 200, reference_dpi=96),
    )


def consumed(scene, scale):
    target = gp.RenderTarget(300, 200, scale, 96 * scale)
    (panel,) = gp.resolve_panel_layout_intent(scene.panel_layout, target)
    return gp.ResolvedLayoutSnapshot(
        "layout",
        target,
        (replace(panel, view_id="view", plot_rect_px=gp.LogicalPixelRect(30, 20, 240, 160)),),
    )


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_query(scale, reverse):
    s = rectangle_scene(reverse=reverse)
    layout = consumed(s, scale)
    with MatplotlibSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="rectangle"):
            session.render(s, layout_snapshot=layout)
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        result = session.render(s, layout_snapshot=layout)
        req = gp.QueryRequest(
            "pick",
            "panel",
            (149.0, 140.25),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(
                gp.QueryPayload.IDENTITY,
                gp.QueryPayload.COORDINATE,
                gp.QueryPayload.VALUE,
            ),
        )
        stale = session.query(req)
        assert stale.status is gp.QueryStatus.STALE
        req = replace(
            req,
            view_snapshot_id=stale.view_snapshot_id,
            layout_snapshot_id=stale.layout_snapshot_id,
        )
        hit = session.query(req)
        assert hit.hit, hit
        assert hit.value.source_id == 2**63 - 1 and hit.item_id == 4
        np.testing.assert_allclose(
            hit.data_coordinate, [(121 if reverse else 119) / 240, 39.75 / 160]
        )
        assert session.query(replace(req, coordinate=(150.0, 100.0))).status == gp.QueryStatus.MISS
        assert session.query(replace(req, coordinate=(150.0, 5.0))).status == gp.QueryStatus.MISS
        assert (
            session.query(replace(req, coordinate=(-1.0, 100.0))).status
            == gp.QueryStatus.OUTSIDE_PANEL
        )
        result.axes.set_xlim(-1.0, 1.0)
        assert session.query(req).status is gp.QueryStatus.STALE


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("sign", [1, -1])
def test_authored_edge_identity(scale, start, sign):
    s = rectangle_scene()
    layout = consumed(s, scale)
    v = s.visuals[0]
    cycle = np.array([(start + sign * i) % 4 for i in range(5)])
    corners = v.positions[cycle]
    visual = replace(v, positions=np.tile(corners, (2, 1)))
    s = replace(s, visuals=(visual,))
    with MatplotlibSession(request=SessionRequest()) as session:
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        session.render(s, layout_snapshot=layout)
        req = gp.QueryRequest(
            "pick",
            "panel",
            (149.0, 140.25),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(
                gp.QueryPayload.IDENTITY,
                gp.QueryPayload.COORDINATE,
                gp.QueryPayload.VALUE,
            ),
        )
        stale = session.query(req)
        req = replace(
            req,
            view_snapshot_id=stale.view_snapshot_id,
            layout_snapshot_id=stale.layout_snapshot_id,
        )
        for edge, (a, b) in enumerate(zip(corners[:-1], corners[1:], strict=True)):
            x, y = (a + b) / 2
            point = (float(30 + 240 * x), float(180 - 160 * y))
            hit = session.query(replace(req, coordinate=point))
            assert hit.hit and hit.value.source_id == 2**63 - 1 and hit.item_id == 4 + edge, hit
            np.testing.assert_allclose(hit.data_coordinate, [x, y])
        with pytest.raises(ValueError):
            session.render(
                replace(s, visuals=(replace(visual, widths=1.0),)), layout_snapshot=layout
            )
        assert session.query(req).hit
        replacement = replace(
            visual,
            paint_revision=1,
            colors=np.array([[255, 0, 0, 255], [0, 255, 255, 0]], np.uint8),
        )
        next_scene = gp.prepare_path_rectangle_replacement(s, replacement)
        session.render(next_scene, layout_snapshot=layout)
        stale = session.query(req)
        assert stale.status == gp.QueryStatus.STALE
        req = replace(req, view_snapshot_id=stale.view_snapshot_id)
        assert session.query(req).value.source_id == 1
