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
