"""Authored stock-artist/Agg controls, without native depth claims."""

from dataclasses import replace

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pytest
from gsp.protocol import CanvasSize, StrokeJoin, SurfaceQuadVisual
from gsp_matplotlib import _surface_quads as reference


def visual(**changes):
    fields = dict(
        id="surface",
        positions=np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]),
        fill_rgba8=np.array([[200, 30, 10, 255]], np.uint8),
        edge_rgba8=np.array([[0, 0, 0, 255]], np.uint8),
        widths_px=np.array([3.0]),
        polygon_ids=(2**63 - 1,),
    )
    fields.update(changes)
    return SurfaceQuadVisual(**fields)


def axes(dpi=100):
    figure = Figure(figsize=(4, 3), dpi=dpi)
    FigureCanvasAgg(figure)
    return figure.add_subplot(projection="3d")


@pytest.mark.parametrize("join", tuple(StrokeJoin))
@pytest.mark.parametrize("dpi", (80, 160))
def test_stock_reference_preserves_source_rings_and_points_conversion_at_current_dpi(join, dpi):
    ax = axes(dpi)
    ax.set(xlim=(-2, 2), ylim=(-3, 3), zlim=(-1, 1))
    limits = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
    source = visual(join=join)
    artist = reference.render_surface_quad_visual(ax, source)
    assert type(artist) is Poly3DCollection and artist in ax.collections
    assert (
        artist.get_gid() == source.id and artist._gsp_surface_quad_polygon_ids == source.polygon_ids
    )
    assert artist._gsp_surface_quad_revision == 0
    assert artist.get_joinstyle() == join.value
    np.testing.assert_allclose(artist.get_linewidths(), source.widths_px * 72 / dpi)
    np.testing.assert_allclose(artist._facecolor3d, source.fill_rgba8 / 255.0)
    assert (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()) == limits
    assert "matplotlib_surface_quad_painter_depth" in artist._gsp_surface_quad_reference_adaptations
    ax.figure.canvas.draw()
    assert len(artist.get_paths()) == 1 and len(artist.get_paths()[0].vertices) == 5
    pixels = np.asarray(ax.figure.canvas.buffer_rgba())
    assert (
        np.count_nonzero((pixels[:, :, 0] > 150) & (pixels[:, :, 1] < 80) & (pixels[:, :, 2] < 50))
        > 100
    )


def test_resolved_canvas_scales_once_and_zero_width_or_alpha_disables_only_ring():
    ax = axes(200)
    resolved = CanvasSize.reference_px(400, 300, reference_dpi=100).resolve(device_scale=2)
    ax.figure._gsp_resolved_canvas = resolved
    artist = reference.render_surface_quad_visual(ax, visual())
    np.testing.assert_allclose(
        artist.get_linewidths(), 3 * resolved.framebuffer_per_canvas_px * 72 / 200
    )
    for source in (
        visual(widths_px=np.array([0.0])),
        visual(edge_rgba8=np.array([[0, 0, 0, 0]], np.uint8)),
    ):
        disabled = reference.render_surface_quad_visual(ax, source)
        assert disabled._edgecolor3d[0, 3] == 0 and disabled.get_linewidths()[0] == 0
        assert disabled._gsp_surface_quad_polygon_ids == source.polygon_ids


def test_failure_after_artist_attachment_removes_only_new_artist(monkeypatch):
    ax = axes()
    existing = reference.render_surface_quad_visual(ax, visual())
    original = ax.add_collection3d

    def fail(collection, **kwargs):
        original(collection, **kwargs)
        raise RuntimeError("attachment failed")

    monkeypatch.setattr(ax, "add_collection3d", fail)
    with pytest.raises(RuntimeError, match="attachment failed"):
        reference.render_surface_quad_visual(ax, replace(visual(), id="replacement", revision=1))
    assert tuple(ax.collections) == (existing,)


def test_failed_collection_constructor_does_not_change_existing_axes(monkeypatch):
    ax = axes()
    existing = reference.render_surface_quad_visual(ax, visual())

    def fail(*args, **kwargs):
        raise ValueError("constructor failed")

    monkeypatch.setattr(reference, "Poly3DCollection", fail)
    with pytest.raises(ValueError, match="constructor failed"):
        reference.render_surface_quad_visual(ax, visual())
    assert tuple(ax.collections) == (existing,)


def projected_view(perspective=True):
    from gsp.protocol import Camera3D, View3D, PerspectiveProjection3D, OrthographicProjection3D

    projection = (
        PerspectiveProjection3D(near_far=(1.0, 10.0), aspect_ratio=1.5)
        if perspective
        else OrthographicProjection3D((-1.0, 1.0), (-2.0, 2.0), (1.0, 10.0))
    )
    return View3D(
        "view", "panel", Camera3D((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), projection
    )


def projected_axes():
    figure = Figure(figsize=(6, 4), dpi=144)
    FigureCanvasAgg(figure)
    return figure.add_axes((0.2, 0.1, 0.6, 0.7))


@pytest.mark.parametrize("perspective", [True, False])
def test_projected_rings_retain_stable_source_order_after_depth_clipping(perspective):
    from gsp.protocol import project_view3d_data_point

    ax = projected_axes()
    view = projected_view(perspective)
    q = visual().positions[0]
    item = visual(
        positions=np.stack([q + [0, 0, z] for z in [2.0, 6.0, 0.0, 0.0, -8.0]]),
        polygon_ids=tuple(2**54 + i for i in range(5)),
        fill_rgba8=np.array([[i * 20, 0, 0, 255] for i in range(5)], np.uint8),
        edge_rgba8=np.array([[0, 0, 0, 255]] * 5, np.uint8),
        widths_px=np.arange(5, dtype=float),
        revision=3,
    )
    before = ax.get_xlim(), ax.get_ylim()
    col = reference.render_projected_surface_quad_visual(ax, item, view3d=view)
    ax.figure.canvas.draw()
    assert before == (ax.get_xlim(), ax.get_ylim())
    assert col._gsp_item_indices == (2, 3, 0)
    assert col._gsp_surface_quad_polygon_ids == (2**54 + 2, 2**54 + 3, 2**54)
    assert col._gsp_surface_quad_revision == 3
    np.testing.assert_array_equal(col.get_linewidths(), [1.0, 1.5, 0.0])
    assert len(col.get_paths()) == 3
    for path, index in zip(col.get_paths(), (2, 3, 0), strict=True):
        np.testing.assert_array_equal(path.codes, [1, 2, 2, 2, 79])
        xy = np.array(
            [project_view3d_data_point(view, tuple(v))[:2] for v in item.positions[index]]
        )
        expected = (
            np.array([ax.bbox.x0, ax.bbox.y0])
            + np.array([ax.bbox.width, ax.bbox.height]) * (xy + 1) / 2.0
        )
        np.testing.assert_allclose(
            col.get_transform().transform(path.vertices[:4]), expected, atol=1.0e-10
        )


@pytest.mark.parametrize("z", [6.0, -8.0, 4.5])
def test_projected_all_clipped_collection_is_empty_and_draws(z):
    ax = projected_axes()
    item = visual(positions=visual().positions + [0, 0, z])
    col = reference.render_projected_surface_quad_visual(ax, item, view3d=projected_view())
    assert not col.get_paths() and not col._gsp_surface_quad_polygon_ids
    ax.figure.canvas.draw()


@pytest.mark.parametrize("z", [5.5, -5.5, 4.5])
def test_crossing_near_far_or_camera_is_refused_before_artist_mutation(z):
    ax = projected_axes()
    pts = visual().positions.copy()
    pts[0, 1:3, 2] = z
    with pytest.raises(ValueError, match="crosses"):
        reference.render_projected_surface_quad_visual(
            ax, visual(positions=pts), view3d=projected_view()
        )
    assert not ax.collections


def test_projected_render_and_revision_checks_are_atomic():
    from gsp.backends import SessionRequest
    from gsp.protocol import QueryRequest, QueryStatus, prepare_surface_quad_replacement
    from gsp_matplotlib.session import MatplotlibSession
    from conformance.p038_support import single_panel_scene

    v = visual()
    scene = single_panel_scene(
        id="scene",
        view3d=projected_view(),
        visuals=(v,),
        canvas_size=CanvasSize.pixel_exact(480, 360),
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="per-collection"):
            session.render(scene, depth_order="approximate")
        result = session.render(scene)
        result.figure.canvas.draw()
        assert (
            session.query(QueryRequest("query", "panel", (0.0, 0.0))).status
            is QueryStatus.UNSUPPORTED
        )
        update = prepare_surface_quad_replacement(
            scene, replace(v, revision=1, widths_px=v.widths_px * 2)
        )
        current = session.render(update)
        with pytest.raises(ValueError, match="newer revision"):
            session.render(scene)
        assert session._query_target(scene.id)[1] is current


def test_projected_inset_data_box_follows_camera_and_resize():
    from gsp.protocol import DataBox3D, project_view3d_data_point

    ax = projected_axes()
    item = visual()
    view = replace(
        projected_view(),
        data_box=DataBox3D(((-0.2, 1.3), (-1.0, 1.0), (-2.0, 3.0)), (2.0, 1.0, 0.75)),
    )
    for eye, size in [((0.0, 0.0, 5.0), (6.0, 4.0)), ((1.0, 1.0, 4.0), (5.0, 6.0))]:
        view = replace(view, camera=replace(view.camera, eye=eye))
        ax.figure.set_size_inches(*size)
        artist = reference.render_projected_surface_quad_visual(ax, item, view3d=view)
        ax.figure.canvas.draw()
        xy = np.array([project_view3d_data_point(view, tuple(v))[:2] for v in item.positions[0]])
        expected = (
            np.array([ax.bbox.x0, ax.bbox.y0])
            + np.array([ax.bbox.width, ax.bbox.height]) * (xy + 1) / 2.0
        )
        np.testing.assert_allclose(
            artist.get_transform().transform(artist.get_paths()[0].vertices[:4]),
            expected,
            atol=1.0e-10,
        )
        artist.remove()


@pytest.mark.parametrize("z", [4.0, -5.0])
def test_face_exactly_on_near_or_far_is_retained(z):
    ax = projected_axes()
    item = visual(positions=visual().positions + [0, 0, z])
    col = reference.render_projected_surface_quad_visual(ax, item, view3d=projected_view())
    assert len(col.get_paths()) == 1


def test_projected_refusals_and_partial_attach_are_atomic(monkeypatch):
    ax = projected_axes()
    v = visual()
    existing = reference.render_projected_surface_quad_visual(ax, v, view3d=projected_view())
    with pytest.raises(TypeError):
        reference.render_projected_surface_quad_visual(axes(), v, view3d=projected_view())
    with pytest.raises(TypeError):
        reference.render_projected_surface_quad_visual(ax, v, view3d=None)
    with monkeypatch.context() as patch:
        patch.setattr(
            reference, "project_view3d_data_point", lambda *args, **kwargs: (1.0, np.nan, 1.0)
        )
        with pytest.raises(ValueError, match="not finite"):
            reference.render_projected_surface_quad_visual(ax, v, view3d=projected_view())
    attach = ax.add_collection

    def fail(*args, **kwargs):
        attach(*args, **kwargs)
        raise ValueError("partial attach")

    monkeypatch.setattr(ax, "add_collection", fail)
    with pytest.raises(ValueError, match="partial attach"):
        reference.render_projected_surface_quad_visual(ax, v, view3d=projected_view())
    assert tuple(ax.collections) == (existing,)
