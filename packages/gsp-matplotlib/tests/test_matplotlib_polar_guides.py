"""ARCH-POLAR-1 P6 in the Matplotlib reference adapter (GSP-SCENE-059).

The PolarAxisGuide is drawn from the core layout reference on the tight projected box:
rays and rings below the data, the spine above, angle and radius labels where the native
rules put them, with measured-label reserves. Item queries on projected panels hit the drawn
geometry and report the exact ``(theta, r)`` of the hit pixel.
"""

from __future__ import annotations

from dataclasses import replace
import io
import math

import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    GUIDE_POLAR_CAPABILITY,
    TRANSFORM_QUERY_PAYLOAD_KIND,
    InverseStatus,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryRequest,
    QueryScope,
    QueryStatus,
    plane_to_plot_px,
    projected_box,
    projected_readout,
    view_project,
)
from gsp_matplotlib._polar_guides import GRID_ZORDER, GUIDE_GID, SPINE_ZORDER, active_plot_rect
from gsp_matplotlib.session import MatplotlibSession

import conformance.polar_support as ps
from conformance.xform_support import MARKERS, polar_scene

VARIANTS = {
    "full": lambda: ps.guide_scene(),
    "sector": lambda: ps.guide_scene(ps.sector_guide_view()),
    "log": lambda: ps.guide_scene(ps.log_view(), ps.log_guide()),
    "negative_origin": lambda: ps.guide_scene(ps.negative_origin_view()),
    "explicit": lambda: ps.guide_scene(polar_guide=ps.explicit_guide()),
    "styled": lambda: ps.guide_scene(polar_guide=ps.styled_guide()),
}


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _guide_artists(axes):
    lines = [item for item in axes.lines if item.get_gid() == GUIDE_GID]
    texts = [item for item in axes.texts if item.get_gid() == GUIDE_GID]
    return lines, texts


def _render(scene):
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        image = _image(session.capture())
        plot = result.layout_snapshot.only_panel().plot_rect_px
        axes = result.axes
        lines, texts = _guide_artists(axes)
        renderer = axes.figure.canvas.get_renderer()
        sx = axes.figure.bbox.width / scene.canvas_size.width
        sy = axes.figure.bbox.height / scene.canvas_size.height
        labels = {}
        for text in texts:
            box = text.get_window_extent(renderer)
            labels[text.get_text()] = (
                (box.x0 + box.x1) / 2.0 / sx,
                scene.canvas_size.height - (box.y0 + box.y1) / 2.0 / sy,
                box,
            )
        state = {
            "lines": lines,
            "labels": labels,
            "figure_bbox": axes.figure.bbox,
            "diagnostics": session.diagnostics,
        }
    return image, plot, state


def _pole(view, plot):
    return plane_to_plot_px(view, plot, np.zeros((1, 2)))[0]


def _px(view, plot, theta, r):
    return plane_to_plot_px(view, plot, view_project(view, np.array([[theta, r]])))[0]


def test_matplotlib_advertises_guide_polar():
    with MatplotlibSession(request=SessionRequest()) as session:
        layout = session.capabilities.layout_capability
    assert layout.view2d_projected_guides == (GUIDE_POLAR_CAPABILITY,)


def test_no_polar_decorations_without_a_guide():
    _, _, state = _render(polar_scene())
    assert state["lines"] == [] and state["labels"] == {}


def test_full_circle_labels_follow_the_compass_view():
    scene = VARIANTS["full"]()
    _, plot, state = _render(scene)
    labels = state["labels"]
    angles = {f"{deg}°" for deg in range(0, 360, 45)}
    assert angles <= set(labels)
    assert {"2", "4", "6", "8", "10"} <= set(labels)
    view = scene.views2d[0]
    pole = _pole(view, plot)
    # theta_offset = pi/2 and clockwise: 0 deg at the top, 90 deg on the right.
    assert labels["0°"][1] < plot.y + 1.0 and abs(labels["0°"][0] - pole[0]) < 1.0
    assert labels["90°"][0] > plot.x + plot.width - 1.0
    assert abs(labels["90°"][1] - pole[1]) < 1.0
    # Radius labels sit along rlabel = 22.5 deg (clockwise from the top), right of the pole.
    for text in ("4", "8"):
        x, y, _ = labels[text]
        assert x > pole[0] and y < pole[1]


def test_sector_uses_the_tight_box_not_square_padding():
    scene = VARIANTS["sector"]()
    _, plot, state = _render(scene)
    x0, x1, y0, y1 = projected_box(scene.views2d[0])
    assert plot.height / plot.width == pytest.approx((y1 - y0) / (x1 - x0), rel=1e-3)
    assert plot.height < 0.8 * plot.width
    assert {"40°", "60°", "80°", "100°"} <= set(state["labels"])


def test_log_radius_labels_are_decades():
    _, _, state = _render(VARIANTS["log"]())
    assert {"10¹", "10²", "10³"} <= set(state["labels"])
    assert "10⁰" not in state["labels"]  # r = 1 is the pole (r_origin = r_min, no hole)


def test_negative_origin_keeps_the_hole_and_the_zero_label():
    scene = VARIANTS["negative_origin"]()
    image, plot, state = _render(scene)
    assert "0" in state["labels"]
    view = scene.views2d[0]
    scale = image.shape[1] / scene.canvas_size.width
    pole = _pole(view, plot)
    hole = image[int(pole[1] * scale), int(pole[0] * scale)]
    assert tuple(hole[:3]) == (255, 255, 255)
    # The inner spine ring at r = 0 (4 units from the pole) is drawn.
    edge = _px(view, plot, 0.3, 0.0)
    patch = image[
        int(edge[1] * scale) - 2 : int(edge[1] * scale) + 3,
        int(edge[0] * scale) - 2 : int(edge[0] * scale) + 3,
    ]
    assert patch[..., :3].min() < 80


def test_explicit_ticks_and_labels():
    scene = VARIANTS["explicit"]()
    _, plot, state = _render(scene)
    labels = state["labels"]
    assert {"N", "E", "S", "W", "3", "6", "9"} <= set(labels)
    assert not any(text.endswith("°") for text in labels)
    pole = _pole(scene.views2d[0], plot)
    assert labels["N"][1] < pole[1] and labels["S"][1] > pole[1]
    assert labels["E"][0] > pole[0] and labels["W"][0] < pole[0]


def test_style_maps_to_grid_spine_and_labels():
    scene = VARIANTS["styled"]()
    image, plot, state = _render(scene)
    lines = state["lines"]
    grid = [line for line in lines if line.get_zorder() == GRID_ZORDER]
    spine = [line for line in lines if line.get_zorder() == SPINE_ZORDER]
    assert grid and spine
    assert all(line.get_color() == ps.STYLE.grid_rgba for line in grid)
    assert all(line.get_linestyle() == "--" for line in grid)
    assert all(line.get_color() == ps.STYLE.spine_rgba for line in spine)
    widths = {round(line.get_linewidth() / spine[0].get_linewidth(), 6) for line in spine}
    assert widths == {1.0}
    assert spine[0].get_linewidth() == pytest.approx(1.5 * grid[0].get_linewidth())
    view = scene.views2d[0]
    scale = image.shape[1] / scene.canvas_size.width
    rim = _px(view, plot, 0.4, view.y_range[1])
    patch = image[
        int(rim[1] * scale) - 2 : int(rim[1] * scale) + 3,
        int(rim[0] * scale) - 2 : int(rim[0] * scale) + 3,
    ].reshape(-1, 4)
    purple = np.array([153, 25, 127])
    assert np.min(np.abs(patch[:, :3].astype(int) - purple).sum(axis=1)) < 40


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_reserve_keeps_every_label_inside_the_canvas(name):
    _, _, state = _render(VARIANTS[name]())
    bbox = state["figure_bbox"]
    assert state["labels"]
    for _, _, box in state["labels"].values():
        assert box.x0 >= bbox.x0 - 0.5 and box.x1 <= bbox.x1 + 0.5
        assert box.y0 >= bbox.y0 - 0.5 and box.y1 <= bbox.y1 + 0.5


def test_grid_below_data_and_spine_above():
    _, _, state = _render(VARIANTS["full"]())
    zorders = {line.get_zorder() for line in state["lines"]}
    assert zorders == {GRID_ZORDER, SPINE_ZORDER}
    assert all(not line.get_clip_on() for line in state["lines"])


def test_rendering_and_querying_leave_producer_data_untouched():
    scene = ps.query_scene()
    snapshot = {visual.id: np.array(getattr(visual, "positions", None)) for visual in scene.visuals}
    image_before = np.array(scene.visuals[0].image)
    guide_before = scene.polar_axis_guides[0].to_dict()
    with MatplotlibSession(request=SessionRequest()) as session:
        session.render(scene)
        session.capture()
        session.query(_panel_query(_px(scene.views2d[0], _plot(session), math.pi / 2.0, 6.0)))
    for visual in scene.visuals:
        np.testing.assert_array_equal(
            np.array(getattr(visual, "positions", None)), snapshot[visual.id]
        )
    np.testing.assert_array_equal(scene.visuals[0].image, image_before)
    assert scene.polar_axis_guides[0].to_dict() == guide_before


def test_lifecycle_clear_reapply_and_change_settings():
    scene = VARIANTS["full"]()
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        _, texts = _guide_artists(result.axes)
        assert "45°" in {text.get_text() for text in texts}
        result = session.render(replace(scene, polar_axis_guides=()))
        lines, texts = _guide_artists(result.axes)
        assert lines == [] and texts == []
        result = session.render(replace(scene, polar_axis_guides=(ps.explicit_guide(),)))
        _, texts = _guide_artists(result.axes)
        assert {"N", "E", "S", "W"} <= {text.get_text() for text in texts}
        result = session.render(
            replace(
                scene, polar_axis_guides=(ps.guide(theta_grid_visible=False, r_grid_visible=False),)
            )
        )
        lines, _ = _guide_artists(result.axes)
        assert {line.get_zorder() for line in lines} == {SPINE_ZORDER}


def test_guide_record_with_a_missing_capability_is_refused_by_name():
    scene = VARIANTS["full"]()
    with MatplotlibSession(request=SessionRequest()) as session:
        layout = replace(session.capabilities.layout_capability, view2d_projected_guides=())
        session.capabilities = replace(session.capabilities, layout_capability=layout)
        with pytest.raises(
            ValueError, match="GSP_POLAR_GUIDE_UNSUPPORTED: backend lacks guide.polar.v1"
        ):
            session.render(scene)


# ---------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------


def _plot(session):
    """The drawn plot box in float logical px (the snapshot rectangle is rounded)."""
    result = session._query_target(None)[1]
    return active_plot_rect(result.axes, result.layout_snapshot.render_target)


def _panel_query(xy, **fields):
    return QueryRequest(
        id="query:polar",
        panel_id="panel:main",
        coordinate=(float(xy[0]), float(xy[1])),
        coordinate_space=QueryCoordinateSpace.PANEL,
        scope=fields.pop("scope", QueryScope.DATA),
        **fields,
    )


def _data_query(theta, r, **fields):
    return QueryRequest(
        id="query:polar",
        panel_id="panel:main",
        coordinate=(theta, r),
        coordinate_space=QueryCoordinateSpace.DATA,
        scope=QueryScope.DATA,
        **fields,
    )


def _queries(scene, *requests):
    with MatplotlibSession(request=SessionRequest()) as session:
        session.render(scene)
        session.capture()
        plot = _plot(session)
        out = [
            session.query(request(plot) if callable(request) else request) for request in requests
        ]
    return plot, out


def test_panel_query_hits_drawn_marker_and_reads_the_exact_pixel_inverse():
    scene = ps.query_scene()
    view = scene.views2d[0]
    centre = lambda plot: _px(view, plot, math.pi / 2.0, 6.0)  # noqa: E731
    plot, (on, off) = _queries(
        scene,
        lambda plot: _panel_query(centre(plot)),
        lambda plot: _panel_query(centre(plot) + np.array([-4.0, 0.0])),
    )
    for result in (on, off):
        assert result.status is QueryStatus.HIT
        assert result.visual_id == "visual:markers" and result.item_id == 1
        assert result.visual_coordinate == (math.pi / 2.0, 6.0)
        exact = projected_readout(view, plot, np.array([result.panel_coordinate]))[0]
        assert result.data_coordinate == (float(exact[0]), float(exact[1]))
        assert result.extension_payload_kind == TRANSFORM_QUERY_PAYLOAD_KIND
        payload = result.extension_payload
        assert payload.inverse_status is InverseStatus.EXACT
        assert payload.data_coord == result.data_coordinate and payload.view_id == view.id
    assert on.data_coordinate == pytest.approx((math.pi / 2.0, 6.0), rel=1e-9)
    # Four pixels left of the centre, towards the pole on the 90 deg ray (it points right).
    assert off.data_coordinate[0] == pytest.approx(math.pi / 2.0, abs=1e-9)
    assert off.data_coordinate[1] < 6.0 - 0.05


def test_data_query_reports_theta_r_exactly():
    scene = ps.query_scene()
    _, (result,) = _queries(scene, _data_query(math.pi, 4.0))
    assert result.status is QueryStatus.HIT and result.item_id == 2
    assert result.data_coordinate == pytest.approx((math.pi, 4.0), rel=1e-9, abs=1e-9)


def test_image_query_reads_the_texel_through_the_inverse():
    scene = ps.query_scene()
    _, (low, high) = _queries(scene, _data_query(0.3, 3.0), _data_query(2.5, 5.5))
    assert low.status is QueryStatus.HIT and low.visual_id == "visual:image"
    assert low.texel == (0, 0) and low.value[0] == 0
    assert high.texel == (1, 3) and high.value[0] == 70
    assert high.data_coordinate == pytest.approx((2.5, 5.5), rel=1e-9)
    assert high.extension_payload.inverse_status is InverseStatus.EXACT


def test_hit_policy_all_orders_front_to_back():
    scene = ps.query_scene()
    _, (front, both) = _queries(
        scene,
        _data_query(math.pi / 2.0, 5.9),
        _data_query(math.pi / 2.0, 5.9, hit_policy=QueryHitPolicy.ALL),
    )
    assert front.visual_id == "visual:markers"
    assert [hit.visual_id for hit in both.hits] == ["visual:markers", "visual:image"]


def test_misses_outside_items_region_and_panel():
    scene = ps.query_scene()
    view = scene.views2d[0]
    plot, (empty, hole, beyond, pole, outside) = _queries(
        scene,
        _data_query(4.0, 8.0),
        _data_query(1.0, 0.5),
        _data_query(1.0, 10.5),
        lambda plot: _panel_query(_pole(view, plot)),
        lambda plot: _panel_query((plot.x - 1.0, plot.y - 1.0)),
    )
    assert empty.status is QueryStatus.MISS
    assert hole.status is QueryStatus.MISS
    assert beyond.status is QueryStatus.MISS
    assert pole.status is QueryStatus.MISS
    assert outside.status is QueryStatus.OUTSIDE_PANEL


def test_sector_query_misses_outside_the_angle_range():
    scene = ps.query_scene(ps.sector_guide_view(), image=False)
    _, (inside, outside) = _queries(scene, _data_query(math.pi / 2.0, 6.0), _data_query(0.0, 8.0))
    assert inside.status is QueryStatus.HIT
    assert inside.data_coordinate == pytest.approx((math.pi / 2.0, 6.0), rel=1e-9)
    assert outside.status is QueryStatus.MISS


@pytest.mark.parametrize(
    ("view_factory", "guide_factory"),
    [(ps.log_view, ps.log_guide), (ps.negative_origin_view, ps.guide)],
)
def test_query_through_log_radius_and_negative_origin(view_factory, guide_factory):
    scene = ps.query_scene(view_factory(), guide_factory(), image=False)
    _, (result,) = _queries(scene, _data_query(math.pi / 2.0, 6.0))
    assert result.status is QueryStatus.HIT and result.item_id == 1
    assert result.data_coordinate == pytest.approx((math.pi / 2.0, 6.0), rel=1e-9)


def test_guide_scope_and_unhit_families_are_refused_by_name():
    scene = ps.query_scene()
    _, (guides, rendered) = _queries(
        scene,
        lambda plot: _panel_query((plot.x + 5.0, plot.y + 5.0), scope=QueryScope.GUIDES),
        lambda plot: _panel_query((plot.x + 5.0, plot.y + 5.0), scope=QueryScope.ALL_RENDERED),
    )
    for result in (guides, rendered):
        assert result.status is QueryStatus.UNSUPPORTED
        assert result.diagnostic.startswith("GSP_POLAR_QUERY_UNSUPPORTED")
    _, (paths,) = _queries(ps.guide_scene(), _data_query(math.pi / 2.0, 6.0))
    assert paths.status is QueryStatus.UNSUPPORTED
    assert "PathVisual 'visual:ring'" in paths.diagnostic


def test_markers_fixture_matches_x4():
    np.testing.assert_array_equal(ps.query_scene().visuals[1].positions, MARKERS)


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("kind", ["full", "sector"])
def test_title_keeps_its_pad_above_the_top_angle_label(kind, scale):
    # Matplotlib's PolarAxes keeps the title above its top angle label; the reference measures
    # the title pad from the guide labels, not from the plot box they overflow.
    scene = ps.titled_scene(kind, device_scale=scale)
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        image = _image(session.capture())
        axes = result.axes
        renderer = axes.figure.canvas.get_renderer()
        title = axes.title.get_window_extent(renderer)
        _, texts = _guide_artists(axes)
        boxes = {text.get_text(): text.get_window_extent(renderer) for text in texts}
        plot_top = axes.get_window_extent(renderer).y1
        snapshot_title = result.layout_snapshot.only_panel().title_boxes[0].rect_px
        sy = axes.figure.bbox.height / scene.canvas_size.height
    label_top = max(box.y1 for box in boxes.values())
    assert label_top > plot_top + 1.0  # the top angle label overflows the plot box
    assert title.y0 >= label_top + 1.0
    assert not any(title.overlaps(box) for box in boxes.values())
    # The layout snapshot reports the lifted title.
    assert snapshot_title.y + snapshot_title.height == pytest.approx(
        scene.canvas_size.height - title.y0 / sy, abs=1.0
    )
    ink = ps.title_ink_collisions(image)
    assert ink["guide_ink_inside"] == 0
    assert ink["gap_px"] >= 2.0 * scale
    assert ink["title_box"][1] > 0  # the title stays on the canvas


@pytest.mark.parametrize("alignment", ["left", "right"])
def test_aligned_titles_clear_the_top_angle_label_too(alignment):
    from gsp.protocol import TitleAlignment

    scene = ps.titled_scene("full", alignment=TitleAlignment(alignment), text="90° clear")
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        image = _image(session.capture())
        axes = result.axes
        renderer = axes.figure.canvas.get_renderer()
        artist = axes._left_title if alignment == "left" else axes._right_title
        title = artist.get_window_extent(renderer)
        _, texts = _guide_artists(axes)
        label_top = max(text.get_window_extent(renderer).y1 for text in texts)
    # Whatever its alignment, the title sits above the guide's top band.
    assert title.y0 >= label_top + 1.0
    ink = ps.title_ink_collisions(image)
    assert ink["guide_ink_inside"] == 0 and ink["gap_px"] >= 2.0


def test_title_lift_is_rebuilt_not_stacked():
    from gsp_matplotlib._polar_guides import lift_titles_above_polar_guide

    scene = ps.titled_scene("full")
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        axes = result.axes
        renderer = axes.figure.canvas.get_renderer()
        plot = active_plot_rect(axes, result.layout_snapshot.render_target)
        from gsp.protocol import PolarGuideMetrics, polar_guide_layout

        metrics = PolarGuideMetrics(font_size_px=13.9, tick_gap_px=4.9, spine_width_px=1.1)
        layout = polar_guide_layout(
            scene.views2d[0], scene.polar_axis_guides[0], plot, lambda text: (20.0, 14.0), metrics
        )
        lift = lift_titles_above_polar_guide(axes, layout)
        once = axes.title.get_window_extent(renderer)
        assert lift_titles_above_polar_guide(axes, layout) == lift
        twice = axes.title.get_window_extent(renderer)
    assert lift > 0.0
    assert twice.y0 == pytest.approx(once.y0)
