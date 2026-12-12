"""ARCH-XFORM-1 X4 in the Matplotlib reference adapter (GSP-VIEW-022/023, GSP-SCENE-058).

Projected views are drawn on a Cartesian axes with the core float64 projection in the artist
transform: positions land on the core oracle, DATA edges follow the projection, the region
clips DATA artists, images are sampled through the exact inverse, and no automatic polar
decoration appears.
"""

from __future__ import annotations

from dataclasses import replace
import io
import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    TRANSFORM_POLAR_CAPABILITY,
    AxisScale,
    CoordinateSpace,
    CoordinateTransform,
    ImageInterpolation,
    ImageOrigin,
    ImageVisual,
    Interpolation,
    MeshVisual,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryScope,
    QueryStatus,
    VisualAttachment,
    plane_to_plot_px,
    view_project,
)
from gsp_matplotlib._xform import ProjectionTransform, sample_image, xform_plan
from gsp_matplotlib.session import MatplotlibSession

from conformance.p038_support import single_panel_scene
from conformance.xform_support import (
    MARKERS,
    RING_R,
    markers,
    polar_scene,
    polar_view,
    sector_view,
)


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _render(scene):
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        image = _image(session.capture())
        plot = result.layout_snapshot.only_panel().plot_rect_px
        axes = result.axes
        state = {
            "axison": axes.axison,
            "navigate": axes.get_navigate(),
            "texts": len(axes.texts),
            "lines": len(axes.lines),
            "xlim": axes.get_xlim(),
            "ylim": axes.get_ylim(),
            "xform": xform_plan(axes),
            "diagnostics": session.diagnostics,
        }
    scale = image.shape[1] / scene.canvas_size.width
    return image, plot, scale, state


def _centroid(image, centre, channel, radius=12):
    x0, y0 = int(centre[0]) - radius, int(centre[1]) - radius
    win = image[y0 : y0 + 2 * radius + 1, x0 : x0 + 2 * radius + 1, :3].astype(float)
    other = np.max(np.delete(win, channel, axis=2), axis=2)
    mask = (win[:, :, channel] - other) > 100
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (x0 + float(xs.mean()) + 0.5, y0 + float(ys.mean()) + 0.5)


def _pixels(view, plot, data, scale):
    return plane_to_plot_px(view, plot, view_project(view, np.asarray(data, float))) * scale


def test_reference_advertises_the_polar_entry():
    with MatplotlibSession(request=SessionRequest()) as session:
        layout = session.capabilities.layout_capability
        assert layout.view2d_transforms == (TRANSFORM_POLAR_CAPABILITY,)


def test_markers_land_on_the_core_oracle_and_producer_arrays_stay_untouched():
    scene = polar_scene()
    before = scene.visuals[1].positions.copy()
    image, plot, scale, state = _render(scene)
    assert np.array_equal(scene.visuals[1].positions, before)
    view = scene.views2d[0]
    for centre in _pixels(view, plot, MARKERS, scale):
        found = _centroid(image, centre, 0)
        assert found is not None
        assert math.hypot(found[0] - centre[0], found[1] - centre[1]) < 1.0
    assert state["xlim"] == pytest.approx((-10.0, 10.0)) and state["ylim"] == pytest.approx(
        (-10.0, 10.0)
    )


def test_no_cartesian_or_automatic_polar_decorations_and_no_live_navigation():
    image, plot, scale, state = _render(polar_scene())
    assert state["axison"] is False and state["navigate"] is False
    assert state["texts"] == 0 and state["lines"] == 0
    # Outside the ring and markers the panel is the background: no spine, grid or patch.
    view = polar_view()
    for data in ([math.pi / 4, 10.0], [math.pi / 4, 9.0], [1.25 * math.pi, 7.5]):
        x, y = _pixels(view, plot, [data], scale)[0]
        assert tuple(image[int(y), int(x), :3]) == (255, 255, 255)


@pytest.mark.parametrize("interpolation", [Interpolation.DATA, Interpolation.CHORD])
def test_data_edges_follow_the_projection_and_chords_stay_straight(interpolation):
    scene = polar_scene(interpolation=interpolation)
    image, plot, scale, _ = _render(scene)
    view = scene.views2d[0]
    # Between vertices theta=0 and pi/2 at r=5: the arc passes r=5, the chord r=5 cos(pi/4).
    arc = _pixels(view, plot, [[math.pi / 4, RING_R]], scale)[0]
    chord = _pixels(view, plot, [[math.pi / 4, RING_R * math.cos(math.pi / 4)]], scale)[0]
    on, off = (arc, chord) if interpolation is Interpolation.DATA else (chord, arc)
    assert _centroid(image, on, 2, radius=3) is not None
    assert _centroid(image, off, 2, radius=3) is None


def test_data_interpolation_is_straight_in_scaled_space():
    view = polar_view(
        projection=CoordinateTransform.polar(),
        y_range=(1.0, 1.0e3),
        y_scale=AxisScale.log(),
    )
    transform = ProjectionTransform(view, data=True)
    import matplotlib.path

    path = matplotlib.path.Path(np.array([[0.0, 10.0], [math.pi, 100.0]]))
    out = transform.transform_path_non_affine(path)
    assert len(out.vertices) == 721
    mid = out.vertices[360]
    rho = math.hypot(*mid)
    assert rho == pytest.approx(math.log10(math.sqrt(10.0 * 100.0)), rel=1e-12)
    assert math.atan2(mid[1], mid[0]) == pytest.approx(math.pi / 2, abs=1e-12)
    chord = ProjectionTransform(view).transform_path_non_affine(path)
    assert len(chord.vertices) == 2


@pytest.mark.parametrize(
    ("offset", "direction", "y_range", "log", "origin"),
    [
        (0.0, 1.0, (0.0, 10.0), False, None),
        (math.pi / 2, -1.0, (1.0, 10.0), False, 0.0),
        (0.3, -1.0, (1.0, 1.0e3), True, 0.5),
        (-1.0, 1.0, (2.0, 5.0), False, -3.0),
    ],
)
def test_projection_matches_matplotlib_polar_axes_coordinates(
    offset, direction, y_range, log, origin
):
    view = polar_view(
        projection=CoordinateTransform.polar(
            theta_offset=offset, theta_direction=direction, r_origin=origin
        ),
        y_range=y_range,
        y_scale=AxisScale.log() if log else AxisScale(),
    )
    figure = plt.figure(figsize=(4, 4), dpi=100)
    try:
        ax = figure.add_axes((0.1, 0.1, 0.8, 0.8), projection="polar")
        if log:
            ax.set_rscale("log")
        ax.set_theta_offset(offset)
        ax.set_theta_direction(direction)
        ax.set_rlim(*y_range)
        ax.set_rorigin(y_range[0] if origin is None else origin)
        figure.canvas.draw()
        rng = np.random.default_rng(11)
        data = np.column_stack(
            [rng.uniform(0.0, 2 * math.pi, 200), np.geomspace(*y_range, 200)]
            if log
            else [rng.uniform(0.0, 2 * math.pi, 200), rng.uniform(*y_range, 200)]
        )
        expected = ax.transData.transform(data)
        box = ax.get_window_extent()
        plane = view_project(view, data)
        # A full turn: Matplotlib maps the spine radius to half the square axes box.
        outer = math.hypot(*view_project(view, np.array([[0.0, y_range[1]]]))[0])
        centre = np.array([box.x0 + box.width / 2, box.y0 + box.height / 2])
        got = centre + plane / outer * (box.width / 2)
    finally:
        plt.close(figure)
    np.testing.assert_allclose(got, expected, atol=1e-9)


def test_region_clip_hides_the_hole_and_points_beyond_the_spine():
    view = polar_view()  # hole of radius 1 (r_origin 0, r_min 1)
    inside_hole = np.array([[math.pi / 2, 0.5]])
    beyond = np.array([[math.pi, 12.0]])
    scene = single_panel_scene(
        id="scene:clip",
        view2d=view,
        visuals=(markers(np.concatenate([inside_hole, beyond, [[0.0, 5.0]]]), size=10.0),),
        canvas_size=polar_scene().canvas_size,
    )
    image, plot, scale, _ = _render(scene)
    hole, edge, kept = _pixels(view, plot, [inside_hole[0], [math.pi, 9.99], [0.0, 5.0]], scale)
    assert _centroid(image, hole, 0, radius=3) is None
    assert _centroid(image, kept, 0, radius=3) is not None
    # The marker beyond the spine is clipped at the spine: nothing reaches outside.
    assert _centroid(image, edge + np.array([0.0, 8.0]) * scale, 0, radius=2) is None


def _annulus_image(interpolation=ImageInterpolation.NEAREST):
    # 4 angle bins x 3 radius bins, distinct colors (row 0 at the top: largest radius).
    colors = np.array(
        [
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]],
            [[0, 255, 255, 255], [255, 0, 255, 255], [128, 0, 0, 255], [0, 128, 0, 255]],
            [[0, 0, 128, 255], [128, 128, 0, 255], [0, 128, 128, 255], [128, 0, 128, 255]],
        ],
        dtype=np.uint8,
    )
    return ImageVisual(
        id="visual:image",
        image=colors,
        extent=(0.0, 2 * math.pi, 1.0, 10.0),
        coordinate_space=CoordinateSpace.DATA,
        interpolation=interpolation,
        origin=ImageOrigin.UPPER,
    )


def test_data_image_is_sampled_through_the_exact_inverse():
    view = polar_view()
    visual = _annulus_image()
    scene = single_panel_scene(
        id="scene:image", view2d=view, visuals=(visual,), canvas_size=polar_scene().canvas_size
    )
    image, plot, scale, _ = _render(scene)
    for column in range(4):
        for row in range(3):
            theta = (column + 0.5) * math.pi / 2
            r = 10.0 - (row + 0.5) * 3.0
            x, y = _pixels(view, plot, [[theta, r]], scale)[0]
            assert tuple(image[int(y), int(x)]) == tuple(visual.image[row, column]), (row, column)
    # The hole (r < 1) is outside the image extent and the region: background.
    x, y = _pixels(view, plot, [[1.0, 0.5]], scale)[0]
    assert tuple(image[int(y), int(x), :3]) == (255, 255, 255)


def test_sample_image_nearest_and_linear():
    data = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 0.5]])
    image = np.array([[0.0, 1.0], [2.0, 3.0]])
    values, inside = sample_image(
        image, (0.0, 2.0, 0.0, 2.0), data, origin=ImageOrigin.LOWER, linear=False
    )
    assert list(inside) == [True, True, False]
    assert values[:2].tolist() == [0.0, 3.0]
    values, _ = sample_image(
        image, (0.0, 2.0, 0.0, 2.0), data, origin=ImageOrigin.LOWER, linear=True
    )
    assert values[1] == pytest.approx(1.5)


def test_tight_sector_box_is_not_matplotlib_square_padding():
    scene = polar_scene(view=sector_view())
    _, plot, _, state = _render(scene)
    x0, x1 = state["xlim"]
    y0, y1 = state["ylim"]
    assert (y1 - y0) / (x1 - x0) == pytest.approx(plot.height / plot.width, rel=0.01)
    assert plot.height < 0.8 * plot.width


def test_queries_on_projected_panels_refuse_unhit_families_by_name():
    with MatplotlibSession(request=SessionRequest()) as session:
        session.render(polar_scene())
        result = session.query(
            QueryRequest(
                id="query:p",
                panel_id="panel:main",
                coordinate=(240.0, 240.0),
                coordinate_space=QueryCoordinateSpace.PANEL,
                scope=QueryScope.DATA,
                requested_payload=(QueryPayload.IDENTITY,),
            )
        )
        assert session._view2d_bindings == {}
    # ARCH-POLAR-1 P6: the reference does not hit-test paths on a projected panel.
    assert result.status is QueryStatus.UNSUPPORTED
    assert result.diagnostic.startswith("GSP_POLAR_QUERY_UNSUPPORTED")
    assert "PathVisual 'visual:ring'" in result.diagnostic


def test_data_interpolation_of_chord_only_families_is_refused_by_name():
    view = polar_view()
    mesh = MeshVisual(
        id="visual:mesh",
        positions=np.array([[0.0, 2.0], [1.0, 2.0], [0.5, 8.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
        color=np.array([200, 200, 200, 255], dtype=np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    attach = VisualAttachment(mesh.id, view.panel_id, view.id, interpolation=Interpolation.DATA)
    scene = single_panel_scene(
        id="scene:m",
        view2d=view,
        visuals=(mesh,),
        attachments=(attach,),
        canvas_size=polar_scene().canvas_size,
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="GSP_ATTACH_INTERPOLATION_UNSUPPORTED"):
            session.render(scene)
    chord = replace(scene, attachments=(replace(attach, interpolation=Interpolation.CHORD),))
    _render(chord)


def test_point_updates_stay_in_data_units_through_the_projection():
    scene = polar_scene()
    moved = MARKERS + np.array([0.4, 1.0])
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        visual = replace(
            scene.visuals[1],
            positions=moved,
            colors=scene.visuals[1].colors,
        )
        session.update_point(visual)
        image = _image(session.capture())
        plot = result.layout_snapshot.only_panel().plot_rect_px
    scale = image.shape[1] / scene.canvas_size.width
    for centre in _pixels(scene.views2d[0], plot, moved, scale):
        found = _centroid(image, centre, 0)
        assert found is not None
        assert math.hypot(found[0] - centre[0], found[1] - centre[1]) < 1.0
