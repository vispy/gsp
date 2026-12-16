"""Marker queries use the drawn screen-space footprint and the original rows."""

from dataclasses import replace

import numpy as np
import pytest

import gsp.protocol as gp
from gsp import Scene
from gsp.backends import SessionRequest
from gsp_matplotlib.protocol_query import QueryVisualEntry, query_visuals
from gsp_matplotlib.session import MatplotlibSession

DISC = gp.MarkerSymbol("disc")
SPLIT = gp.MarkerSymbol("disc", split="left", alternate_rgba=(0, 0, 255, 255))
VEE = gp.MarkerSymbol("polyline", ((-0.5, 0.5), (0.0, -0.5), (0.5, 0.5)))
SHAPES = [DISC, SPLIT, gp.MarkerShape.DISC, gp.MarkerShape.SQUARE]


def _marks(shape=DISC, positions=((0.5, 0.5), (0.95, 0.5)), sizes=8.0):
    count = len(positions)
    return gp.MarkerVisual(
        "marks",
        np.array(positions, np.float64),
        shape,
        np.tile(np.array([[255, 0, 0, 255]], np.uint8), (count, 1)),
        sizes=sizes,
        coordinate_space=gp.CoordinateSpace.DATA,
        source_indices=np.array([2, 7, 11][:count], np.int64),
    )


def _scene(*visuals, x_range=(0.0, 1.0), transforms=()):
    view = gp.View2D("view", "main", x_range, (0.0, 1.0))
    return Scene(
        "pick",
        (gp.Panel("main"),),
        gp.full_target_panel_layout("main"),
        visuals=visuals,
        attachments=tuple(gp.VisualAttachment(v.id, "main", view.id) for v in visuals),
        views2d=(view,),
        canvas_size=gp.CanvasSize.pixel_exact(320, 160),
        transforms=transforms,
    )


def _query(
    session,
    coordinate,
    space=gp.QueryCoordinateSpace.DATA,
    hit_policy=gp.QueryHitPolicy.FRONTMOST,
):
    return session.query(gp.QueryRequest("query", "main", coordinate, space, hit_policy=hit_policy))


def _row(result):
    assert result.status in (gp.QueryStatus.HIT, gp.QueryStatus.MISS), result
    return result.item_id if result.hit else None


@pytest.fixture
def session():
    with MatplotlibSession(request=SessionRequest()) as value:
        yield value


def _offset(result, position, dx, dy):
    """DATA and PANEL coordinates at dx, dy logical pixels (y down) from a data anchor."""
    height = result.figure.bbox.height
    scale = height / 160
    x, y = result.axes.transData.transform(position)
    data = result.axes.transData.inverted().transform((x + dx * scale, y - dy * scale))
    panel = (float(x / scale + dx), float((height - y) / scale + dy))
    return (float(data[0]), float(data[1])), panel


def _row_at(session, result, position, dx, dy):
    data, panel = _offset(result, position, dx, dy)
    by_data = _row(_query(session, data))
    assert _row(_query(session, panel, gp.QueryCoordinateSpace.PANEL)) == by_data
    return by_data


@pytest.mark.parametrize("shape", SHAPES)
def test_distant_marker_is_missed(session, shape):
    session.render(_scene(_marks(shape, positions=((0.1, 0.5), (0.95, 0.5)))))
    assert _row(_query(session, (0.5, 0.5))) is None
    hit = _query(session, (0.95, 0.5))
    assert _row(hit) == hit.hits[0].item_id == 7
    assert hit.data_coordinate == (0.95, 0.5)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("x_range", [(0.0, 1.0), (0.45, 0.55), (-50.0, 50.0)])
def test_radius_is_in_pixels_at_any_zoom(session, shape, x_range):
    result = session.render(_scene(_marks(shape, positions=((0.5, 0.5),)), x_range=x_range))
    for dx, dy, expected in [(3.9, 0, 2), (0, -3.9, 2), (4.1, 0, None), (0, 4.1, None)]:
        assert _row_at(session, result, (0.5, 0.5), dx, dy) == expected


@pytest.mark.parametrize("shape", SHAPES)
def test_radius_is_in_logical_pixels_on_a_scaled_device(session, shape):
    scene = _scene(_marks(shape))
    canvas = gp.CanvasSize.host_logical_px(320, 160).with_requested_device_scale(2.0)
    result = session.render(replace(scene, canvas_size=canvas))
    assert result.figure.bbox.width == pytest.approx(640)
    assert _row_at(session, result, (0.5, 0.5), 3.9, 0.0) == 2
    assert _row_at(session, result, (0.5, 0.5), 4.1, 0.0) is None


def test_live_navigation_moves_the_footprint(session):
    result = session.render(_scene(_marks()))
    point, _ = _offset(result, (0.5, 0.5), 3.0, 0.0)
    assert _row(_query(session, point)) == 2
    binding = session._view2d_bindings[result.axes]
    binding.apply_canonical_view(replace(binding.view, x_range=(0.4, 0.6)))
    assert _row(_query(session, point)) is None
    assert _row_at(session, result, (0.5, 0.5), 3.0, 0.0) == 2
    assert _row_at(session, result, (0.5, 0.5), 5.0, 0.0) is None


@pytest.mark.parametrize("shape", [DISC, SPLIT, gp.MarkerShape.DISC])
def test_overlap_takes_the_last_painted_row(session, shape):
    sizes = np.array([32.0, 32.0, 0.0], np.float32)
    positions = ((0.5, 0.5), (0.53, 0.5), (0.5, 0.5))
    result = session.render(_scene(_marks(shape, positions, sizes)))
    assert _row_at(session, result, (0.5, 0.5), 0.0, 0.0) == 7
    assert _row_at(session, result, (0.5, 0.5), -14.0, 0.0) == 2


def test_overlapping_visuals_follow_z_order_and_visibility(session):
    back = _marks(sizes=32.0)
    front = replace(back, id="front")
    scene = _scene(back, front)
    session.render(scene)
    assert _query(session, (0.5, 0.5)).visual_id == "front"
    every = _query(session, (0.5, 0.5), hit_policy=gp.QueryHitPolicy.ALL)
    assert [(hit.visual_id, hit.item_id) for hit in every.hits] == [("front", 2), ("marks", 2)]
    raised = replace(scene.attachments[0], z_order=1)
    session.render(replace(scene, attachments=(raised, scene.attachments[1])))
    assert _query(session, (0.5, 0.5)).visual_id == "marks"
    session.render(_scene(back, replace(front, fill_colors=np.zeros((2, 4), np.uint8))))
    assert _query(session, (0.5, 0.5)).visual_id == "marks"


@pytest.mark.parametrize("shape", [DISC, gp.MarkerShape.DISC, VEE])
def test_hollow_center_hits_only_with_a_visible_stroke(session, shape):
    hollow = replace(_marks(shape), fill_colors=np.zeros((2, 4), np.uint8))
    session.render(_scene(replace(hollow, stroke_width=1.0)))
    assert _row(_query(session, (0.5, 0.5))) == 2
    session.render(_scene(hollow))
    assert _row(_query(session, (0.5, 0.5))) is None


def test_circle_extends_into_the_plot_from_an_outside_anchor(session):
    result = session.render(_scene(_marks(positions=((-0.01, 0.5),), sizes=32.0)))
    assert _row_at(session, result, (0.0, 0.5), 3.0, 0.0) == 2


def test_ndc_anchors(session):
    visual = replace(
        _marks(gp.MarkerShape.DISC, positions=((0.0, 0.0), (0.5, 0.0))),
        coordinate_space=gp.CoordinateSpace.NDC,
    )
    scene = _scene(_marks(), x_range=(10.0, 20.0))
    attachment = gp.VisualAttachment("marks", "main")
    session.render(replace(scene, visuals=(visual,), attachments=(attachment,)))
    assert _row(_query(session, (15.0, 0.5))) == 2
    assert _row(_query(session, (17.5, 0.5))) == 7
    assert _row(_query(session, (12.5, 0.5))) is None


def test_transformed_anchor(session):
    shift = np.array([[1.0, 0.0, 0.2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    visual = replace(
        _marks(gp.MarkerShape.DISC, positions=((0.5, 0.5),)),
        transform=gp.VisualTransformBinding.from_ref("shift"),
    )
    session.render(_scene(visual, transforms=(gp.AffineTransform2DResource("shift", shift),)))
    assert _row(_query(session, (0.5, 0.5))) is None
    assert _query(session, (0.7, 0.5)).data_coordinate == pytest.approx((0.7, 0.5))


def test_twin_axis_anchor_reports_its_own_units(session):
    scene = _scene(_marks(positions=((0.5, 25.0), (0.9, 75.0))))
    domain = gp.AxisDomain("twin", "view", gp.AxisDimension.Y, (0.0, 100.0))
    attachment = replace(scene.attachments[0], y_domain_id="twin")
    result = session.render(replace(scene, attachments=(attachment,), axis_domains=(domain,)))
    assert _row_at(session, result, (0.9, 0.75), 3.0, 0.0) == 7
    assert _row_at(session, result, (0.9, 0.75), 5.0, 0.0) is None
    assert _query(session, (0.9, 0.75)).data_coordinate == pytest.approx((0.9, 75.0))


@pytest.mark.parametrize("depth_order", ["legacy", "approximate"])
def test_projected_rows_use_their_drawn_anchors(session, depth_order):
    view = gp.View3D(
        "view",
        "main",
        camera=gp.Camera3D(eye=(3.0, 2.0, 2.0), target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)),
        projection=gp.OrthographicProjection3D(
            xlim=(-2.0, 2.0), ylim=(-1.0, 1.0), near_far=(0.1, 10.0)
        ),
    )
    positions = np.array([[0.5, 0.0, 0.2], [-0.5, 0.3, -0.2]])
    visual = replace(_marks(gp.MarkerShape.DISC), positions=positions)
    scene = replace(_scene(_marks()), visuals=(visual,), views2d=(), views3d=(view,))
    session.render(scene, depth_order=depth_order)
    for row, position in zip((2, 7), positions, strict=True):
        x, y, _ = gp.project_view3d_data_point(view, tuple(position), aspect_ratio=2.0)
        panel = ((x + 1) * 160, (1 - y) * 80)
        for dx, expected in [(0.0, row), (3.9, row), (4.1, None)]:
            coordinate = (panel[0] + dx, panel[1])
            assert _row(_query(session, coordinate, gp.QueryCoordinateSpace.PANEL)) == expected


def test_absent_geometry_is_unsupported_not_a_miss(session):
    result = session.render(_scene(_marks()))
    result.axes.collections[0].remove()
    refused = _query(session, (0.5, 0.5))
    assert refused.status is gp.QueryStatus.UNSUPPORTED
    assert "geometry is unavailable" in refused.diagnostic


def test_standalone_evaluator_decides_only_the_front_anchor():
    def ask(x):
        request = gp.QueryRequest("query", "main", (x, 0.5))
        return query_visuals(request, [QueryVisualEntry(_marks())])

    assert ask(0.95).item_id == 1
    for x in (0.5, 0.6):  # Row 1 could cover either one, depending on the viewport.
        assert ask(x).status is gp.QueryStatus.UNSUPPORTED
        assert "screen pixels" in ask(x).diagnostic
