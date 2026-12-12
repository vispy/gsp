"""Float64 DATA positions reach the Matplotlib artist transform unnarrowed (GSP protocol, X4/P6).

The protocol accepts float64 positions and the projection math is float64. The reference
adapter used to cast marker offsets, segment lists, path subpaths and mesh triangles to float32
before the artist transform, so ``theta = 999999.03`` drew at ``999999.0`` (2.2 px off on the
root reproducer) and a query at the original coordinate missed. Positions are checked against
an independent oracle: the core float64 projection (``view_project``) and the resolved plot
rectangle, mapped to display pixels.
"""

from __future__ import annotations

from dataclasses import replace
import math

import matplotlib.collections
import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    AspectPolicy,
    CanvasSize,
    CoordinateSpace,
    LogicalPixelRect,
    MarkerShape,
    MarkerVisual,
    MeshVisual,
    PathVisual,
    QueryCoordinateSpace,
    QueryRequest,
    QueryScope,
    QueryStatus,
    SegmentVisual,
    View2D,
    ViewKind,
    VisualAttachment,
    plane_to_plot_px,
    view_project,
)
from gsp_matplotlib import protocol_renderer
from gsp_matplotlib.session import MatplotlibSession

import conformance.polar_support as ps
from conformance.p038_support import single_panel_scene

ORACLE_PX = 0.25
LARGE_THETA = (999994.0, 1000000.0)
RED = np.array([[255, 0, 0, 255]], dtype=np.uint8)


def _large_view() -> View2D:
    return replace(ps.full_view(), x_range=LARGE_THETA)


def _scene(visuals, view=None, *, guide=True):
    view = view if view is not None else _large_view()
    return single_panel_scene(
        id="scene:precision",
        view2d=view,
        visuals=tuple(visuals),
        attachments=tuple(VisualAttachment(v.id, view.panel_id, view.id) for v in visuals),
        canvas_size=CanvasSize.pixel_exact(480, 480),
        polar_axis_guides=(ps.guide(view.id),) if guide and view.projected else (),
    )


def _marker(positions, shape=MarkerShape.DISC, sizes=2.0) -> MarkerVisual:
    count = len(positions)
    return MarkerVisual(
        id="visual:markers",
        positions=positions,
        shape=shape,
        sizes=sizes,
        fill_colors=np.repeat(RED, count, axis=0),
        coordinate_space=CoordinateSpace.DATA,
    )


def _drawn_plot(result):
    """The drawn plot box in float logical px (the layout snapshot stores rounded pixels)."""
    target = result.layout_snapshot.render_target
    width, height = target.logical_width_px, target.logical_height_px
    box = result.axes.get_position(original=False)
    return LogicalPixelRect(
        box.x0 * width, (1.0 - box.y1) * height, box.width * width, box.height * height
    )


def _oracle_display(result, scene, view, data):
    """Core float64 projection -> plot pixels -> display pixels (independent of the artist)."""
    plot = _drawn_plot(result)
    data = np.asarray(data, dtype=np.float64).reshape(-1, 2)
    plane = view_project(view, data) if view.projected else data
    if view.projected:
        px = plane_to_plot_px(view, plot, plane)
    else:
        x0, x1 = view.x_range
        y0, y1 = view.y_range
        px = np.column_stack(
            [
                plot.x + (data[:, 0] - x0) / (x1 - x0) * plot.width,
                plot.y + (y1 - data[:, 1]) / (y1 - y0) * plot.height,
            ]
        )
    figure = result.axes.figure
    sx = figure.bbox.width / scene.canvas_size.width
    sy = figure.bbox.height / scene.canvas_size.height
    return np.column_stack([px[:, 0] * sx, (scene.canvas_size.height - px[:, 1]) * sy])


def _marker_display(axes, visual_id):
    collections = [
        c
        for c in axes.collections
        if isinstance(c, matplotlib.collections.PathCollection) and c.get_gid() == visual_id
    ]
    return np.vstack([c.get_offset_transform().transform(c.get_offsets()) for c in collections])


def _query(session, coordinate, space=QueryCoordinateSpace.DATA):
    return session.query(
        QueryRequest(
            id="query:precision",
            panel_id="panel:main",
            coordinate=(float(coordinate[0]), float(coordinate[1])),
            coordinate_space=space,
            scope=QueryScope.DATA,
        )
    )


def _render_marker_case(positions, **marker_fields):
    view = _large_view()
    marker = _marker(positions, **marker_fields)
    scene = _scene((marker,), view)
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    session.capture()
    return session, result, scene, view, marker


# ---------------------------------------------------------------------------------------------
# The root reproducer (MarkerVisual DISC, theta 999999.03 on a 999994..1000000 view)
# ---------------------------------------------------------------------------------------------


def test_root_reproducer_marker_draws_and_queries_at_the_original_coordinate():
    positions = np.array([[999999.03, 6.0]], dtype=np.float64)
    session, result, scene, view, marker = _render_marker_case(positions)
    try:
        drawn = _marker_display(result.axes, marker.id)
        oracle = _oracle_display(result, scene, view, positions)
        assert np.linalg.norm(drawn - oracle, axis=1).max() < ORACLE_PX
        original = _query(session, positions[0])
        assert original.status is QueryStatus.HIT and original.item_id == 0
        assert original.data_coordinate == pytest.approx((999999.03, 6.0), abs=1e-6)
        # The float32-quantized coordinate is 2.2 px away from a 2 px disc: it misses now.
        quantized = _query(session, positions[0].astype(np.float32).astype(np.float64))
        assert quantized.status is QueryStatus.MISS
    finally:
        session.close()
    np.testing.assert_array_equal(marker.positions, [[999999.03, 6.0]])
    assert marker.positions.dtype == np.float64


def test_negative_control_float32_offsets_are_detected(monkeypatch):
    """Restoring the float32 narrowing must fail the oracle and the original query."""
    original = protocol_renderer.render_marker_visual

    def narrowed(axes, visual, **kwargs):
        collections = original(axes, visual, **kwargs)
        for collection in collections:
            collection.set_offsets(np.asarray(collection.get_offsets(), dtype=np.float32))
        return collections

    monkeypatch.setattr(protocol_renderer, "render_marker_visual", narrowed)
    positions = np.array([[999999.03, 6.0]], dtype=np.float64)
    session, result, scene, view, marker = _render_marker_case(positions)
    try:
        drawn = _marker_display(result.axes, marker.id)
        oracle = _oracle_display(result, scene, view, positions)
        assert np.linalg.norm(drawn - oracle, axis=1).max() > 2.0
        assert _query(session, positions[0]).status is QueryStatus.MISS
    finally:
        session.close()


# ---------------------------------------------------------------------------------------------
# Distinct marker shapes, close large angles, panel and data queries, float32 inputs
# ---------------------------------------------------------------------------------------------


def test_distinct_marker_shapes_at_close_large_angles_hit_their_own_items():
    # Neighbours 0.03 rad apart near theta = 1e6 (about 4.5 px at r = 8 here).
    positions = np.array(
        [[999999.00, 8.0], [999999.03, 8.0], [999999.06, 8.0], [999999.09, 8.0], [999995.5, 4.0]],
        dtype=np.float64,
    )
    shapes = (
        MarkerShape.DISC,
        MarkerShape.SQUARE,
        MarkerShape.TRIANGLE,
        MarkerShape.DIAMOND,
        MarkerShape.CROSS,
    )
    session, result, scene, view, marker = _render_marker_case(positions, shape=shapes, sizes=3.0)
    try:
        drawn = _marker_display(result.axes, marker.id)
        oracle = _oracle_display(result, scene, view, positions)
        assert np.linalg.norm(drawn - oracle, axis=1).max() < ORACLE_PX
        panel_px = plane_to_plot_px(view, _drawn_plot(result), view_project(view, positions))
        for index, (data, pixel) in enumerate(zip(positions, panel_px, strict=True)):
            by_data = _query(session, data)
            assert by_data.status is QueryStatus.HIT and by_data.item_id == index
            assert by_data.data_coordinate == pytest.approx(tuple(data), abs=1e-6)
            by_panel = _query(session, pixel, QueryCoordinateSpace.PANEL)
            assert by_panel.status is QueryStatus.HIT and by_panel.item_id == index
            assert by_panel.visual_coordinate == tuple(data)
            # The read-out of the item's own drawn pixel is the item's coordinate.
            assert by_panel.data_coordinate == pytest.approx(tuple(data), abs=1e-6)
    finally:
        session.close()


def test_float32_inputs_draw_at_their_own_float32_values():
    positions = np.array([[999999.03, 6.0], [999996.5, 3.0]], dtype=np.float32)
    session, result, scene, view, marker = _render_marker_case(positions, sizes=3.0)
    try:
        drawn = _marker_display(result.axes, marker.id)
        oracle = _oracle_display(result, scene, view, positions.astype(np.float64))
        assert np.linalg.norm(drawn - oracle, axis=1).max() < ORACLE_PX
        for index, data in enumerate(positions.astype(np.float64)):
            hit = _query(session, data)
            assert hit.status is QueryStatus.HIT and hit.item_id == index
    finally:
        session.close()
    assert marker.positions.dtype == np.float32


def test_cartesian_markers_keep_float64_positions():
    view = View2D(
        id="view:cart",
        panel_id="panel:main",
        kind=ViewKind.VIEW2D_LINEAR,
        x_range=(999999.0, 999999.1),
        y_range=(0.0, 1.0),
        aspect_policy=AspectPolicy.AUTO,
    )
    positions = np.array([[999999.03, 0.5], [999999.07, 0.25]], dtype=np.float64)
    marker = _marker(positions, sizes=3.0)
    scene = _scene((marker,), view)
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        session.capture()
        drawn = _marker_display(result.axes, marker.id)
        oracle = _oracle_display(result, scene, view, positions)
    assert np.linalg.norm(drawn - oracle, axis=1).max() < ORACLE_PX


# ---------------------------------------------------------------------------------------------
# Segments, paths and meshes (the other pre-transform conversions)
# ---------------------------------------------------------------------------------------------


def _artist_vertices_display(artist):
    paths = artist.get_paths() if hasattr(artist, "get_paths") else [artist.get_path()]
    transform = artist.get_transform()
    return [(path.vertices, transform.transform(path.vertices)) for path in paths]


def _artists(axes, visual_id):
    found = [a for a in (*axes.collections, *axes.patches) if a.get_gid() == visual_id]
    assert found
    return found


def _segment_case():
    start = np.array([[999995.01, 3.0], [999998.02, 5.0]], dtype=np.float64)
    end = np.array([[999995.04, 9.0], [999998.05, 7.0]], dtype=np.float64)
    visual = SegmentVisual(
        id="visual:seg",
        start_positions=start,
        end_positions=end,
        colors=np.repeat(RED, 2, axis=0),
        widths=2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    return visual, np.stack([start, end], axis=1).reshape(-1, 2), (start, end)


def _path_case():
    positions = np.array([[999996.01, 4.0], [999996.03, 6.0], [999996.07, 8.0]])
    visual = PathVisual(
        id="visual:path",
        positions=positions,
        path_lengths=(3,),
        colors=RED,
        widths=2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    return visual, positions, (positions,)


def _mesh_case():
    positions = np.array([[999997.01, 3.0], [999997.04, 3.0], [999997.02, 9.0]])
    visual = MeshVisual(
        id="visual:mesh",
        positions=positions,
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
        color=np.array([0, 0, 255, 255], dtype=np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    return visual, positions, (positions,)


@pytest.mark.parametrize(
    "case", [_segment_case, _path_case, _mesh_case], ids=["segment", "path", "mesh"]
)
def test_segment_path_and_mesh_vertices_stay_float64_through_the_projection(case):
    view = _large_view()
    visual, expected, sources = case()
    snapshots = [np.array(a) for a in sources]
    scene = _scene((visual,), view, guide=False)
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        session.capture()
        pairs = [p for a in _artists(result.axes, visual.id) for p in _artist_vertices_display(a)]
        vertices = np.vstack([v for v, _ in pairs])
        display = np.vstack([d for _, d in pairs])
        # A PolyCollection closes the triangle: compare the distinct vertices only.
        vertices, display = vertices[: len(expected)], display[: len(expected)]
        np.testing.assert_array_equal(vertices, expected)
        oracle = _oracle_display(result, scene, view, expected)
        assert np.linalg.norm(display - oracle, axis=1).max() < ORACLE_PX
        # Named refusal of families the reference cannot hit-test stays in place.
        refused = _query(session, tuple(expected[0]))
        assert refused.status is QueryStatus.UNSUPPORTED
        assert refused.diagnostic.startswith("GSP_POLAR_QUERY_UNSUPPORTED")
        assert type(visual).__name__ in refused.diagnostic
    for before, after in zip(snapshots, sources, strict=True):
        np.testing.assert_array_equal(before, after)


def test_angles_that_collapse_in_float32_stay_distinct():
    """999999.0 and 999999.02 are one float32 value; float64 draws them apart."""
    a, b = 999999.0, 999999.02
    assert np.float32(a) == np.float32(b)
    positions = np.array([[a, 8.0], [b, 8.0]], dtype=np.float64)
    session, result, scene, view, marker = _render_marker_case(positions)
    try:
        drawn = _marker_display(result.axes, marker.id)
        oracle = _oracle_display(result, scene, view, positions)
        assert np.linalg.norm(drawn - oracle, axis=1).max() < ORACLE_PX
        assert np.linalg.norm(drawn[0] - drawn[1]) > 1.0
        assert math.isfinite(float(drawn.sum()))
    finally:
        session.close()


def test_panel_readout_inverts_the_drawn_plot_box_not_the_rounded_snapshot():
    """A PANEL query at the drawn pixel of (pi/2, 6) reads back (pi/2, 6) exactly."""
    scene = ps.query_scene(image=False)
    view = scene.views2d[0]
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        session.capture()
        snapshot = result.layout_snapshot.only_panel().plot_rect_px
        drawn = _drawn_plot(result)
        pixel = plane_to_plot_px(view, drawn, view_project(view, np.array([[math.pi / 2, 6.0]])))
        hit = _query(session, pixel[0], QueryCoordinateSpace.PANEL)
    # The fixture's drawn box is not on whole pixels, so a rounded rectangle would be off.
    assert (drawn.x, drawn.y) != (snapshot.x, snapshot.y)
    assert hit.status is QueryStatus.HIT and hit.item_id == 1
    assert hit.data_coordinate == pytest.approx((math.pi / 2, 6.0), rel=1e-9, abs=1e-9)
    assert hit.extension_payload.data_coord == hit.data_coordinate
