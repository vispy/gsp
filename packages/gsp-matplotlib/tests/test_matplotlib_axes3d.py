"""ARCH-3D-1 stage 3D-5: Matplotlib reference mapping of DataBox3D and Axes3DGuide."""

from __future__ import annotations

from dataclasses import replace
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.text import Text
import numpy as np
import pytest

import gsp
from gsp.protocol import (
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    Axes3DGuide,
    Axis3DSpec,
    CanvasSize,
    CoordinateSpace,
    Orbit3DPayload,
    SphereVisual,
    orbit_view3d,
    project_view3d_data_point,
    resolve_view3d_axes3d_selection,
)
from gsp_matplotlib._axes3d import PANE_PREBLEND_ADAPTATION, PANE_ZORDER, OVERLAY_ZORDER
from gsp_matplotlib.capabilities import capability_snapshot

from conformance.axes3d_support import axes3d_scene, orbit_view3d as orbit_fixture

LIMITS = ((-3.0, 3.0), (-2.0, 2.0), (-1.0, 1.5))
SIZE = (640, 480)


def _view(**kwargs):
    base = dict(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4)
    base.update(kwargs)
    return orbit_fixture(**base)


def _guide_artists(axes, guide_id="guide:axes3d"):
    return [a for a in axes.get_children() if getattr(a, "_gsp_axes3d_guide", None) == guide_id]


def _save(result, name):
    root = os.environ.get("GSP_AXES3D_SHOTS_DIR")
    if root:
        os.makedirs(root, exist_ok=True)
        result.figure.savefig(os.path.join(root, f"mpl_{name}.png"))


def test_reference_adapter_advertises_both_capabilities():
    caps = capability_snapshot().view3d_capabilities
    assert DATA_BOX3D_CAPABILITY in caps and AXES3D_GUIDE_CAPABILITY in caps


def test_guide_panes_grids_and_labels_follow_the_rule():
    view = _view()
    scene = axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*SIZE))
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        _save(result, "guide_default")
        axes = result.axes
        artists = _guide_artists(axes)
        panes = [a for a in artists if isinstance(a, Polygon)]
        lines = [a for a in artists if isinstance(a, Line2D)]
        texts = [a for a in artists if isinstance(a, Text)]
        assert len(panes) == 3
        assert {a.get_text() for a in texts} >= {"x", "y", "z"}
        assert all(p.get_zorder() == PANE_ZORDER for p in panes)
        data = [c for c in axes.collections if c.get_gid() == "visual:markers"]
        assert data and all(PANE_ZORDER < c.get_zorder() < OVERLAY_ZORDER for c in data)
        assert all(t.get_zorder() == OVERLAY_ZORDER for t in texts)
        # Panes lie on the reference far faces.
        width, height = axes.get_window_extent().width, axes.get_window_extent().height
        selection = resolve_view3d_axes3d_selection(view, LIMITS, (width, height))
        x_far = LIMITS[0][selection["x"].far_side]
        ndc = project_view3d_data_point(
            view, (x_far, LIMITS[1][0], LIMITS[2][0]), aspect_ratio=width / height
        )
        corner = ((ndc[0] + 1) / 2, (ndc[1] + 1) / 2)
        assert np.min(np.hypot(*(panes[0].get_xy() - np.asarray(corner)).T)) < 1e-9
        assert len(lines) > 12  # axis lines, ticks and grid lines


def test_markers_project_through_the_data_box():
    view = _view(box_aspect=(1.0, 1.0, 0.5))
    scene = axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*SIZE))
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        collection = next(c for c in result.axes.collections if c.get_gid() == "visual:markers")
        offsets = np.asarray(collection.get_offsets())
        box = result.axes.get_window_extent()
        expected = [
            project_view3d_data_point(view, tuple(p), aspect_ratio=box.width / box.height)
            for p in scene.visuals[0].positions
        ]
        expected = (np.asarray(expected)[:, :2] + 1.0) * 0.5
        assert np.allclose(np.sort(offsets, axis=0), np.sort(expected, axis=0), atol=1e-12)


def test_hidden_parts_draw_nothing_and_translucent_panes_are_reported():
    view = _view()
    guide = Axes3DGuide(
        id="guide:axes3d",
        view_id=view.id,
        limits=LIMITS,
        axes=(
            Axis3DSpec(pane_color=(0.2, 0.4, 0.9, 0.5), grid_visible=False, axis_visible=False),
            Axis3DSpec(pane_visible=False, grid_visible=False, axis_visible=False),
            Axis3DSpec(pane_visible=False, grid_visible=False, axis_visible=False),
        ),
    )
    scene = axes3d_scene(view, guide=guide, canvas_size=CanvasSize.pixel_exact(*SIZE))
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        artists = _guide_artists(result.axes)
        assert len(artists) == 1 and isinstance(artists[0], Polygon)
        face = artists[0].get_facecolor()
        assert face[3] == 1.0 and face[0] == pytest.approx(0.2 * 0.5 + 0.5, abs=1e-6)
        assert PANE_PREBLEND_ADAPTATION in session.diagnostics


def test_camera_update_redraws_the_guide_without_growing_artists():
    view = _view()
    scene = axes3d_scene(view, canvas_size=CanvasSize.pixel_exact(*SIZE))
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene)
        binding = session._view3d_bindings[result.axes]
        before = _guide_artists(result.axes)
        before_xy = [p.get_xy().copy() for p in before if isinstance(p, Polygon)]
        turned = orbit_view3d(view, Orbit3DPayload(delta_yaw_radians=2.4, delta_pitch_radians=0.0))
        binding._accept(turned)
        after = _guide_artists(result.axes)
        after_xy = [p.get_xy() for p in after if isinstance(p, Polygon)]
        assert abs(len(after) - len(before)) <= 6  # tick counts follow edge lengths
        assert not all(np.allclose(a, b) for a, b in zip(before_xy, after_xy))
        assert binding.view.data_box == view.data_box


def test_spheres_on_data_box_views_are_refused():
    view = _view()
    scene = axes3d_scene(view)
    sphere = SphereVisual(
        id="visual:sphere",
        positions=np.zeros((1, 3)),
        radii=0.1,
        colors=np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        coordinate_space=CoordinateSpace.DATA,
    )
    attachment = replace(scene.attachments[0], visual_id=sphere.id)
    scene = replace(
        scene, visuals=(*scene.visuals, sphere), attachments=(*scene.attachments, attachment)
    )
    with gsp.open_session("matplotlib") as session:
        with pytest.raises(NotImplementedError, match="view3d_data_box_visual_unsupported"):
            session.render(scene)


def test_large_offset_float64_markers_keep_their_place():
    offset_limits = ((1.0e6, 1.0e6 + 6.0), (-2.0, 2.0), (5.0e7, 5.0e7 + 2.5))
    base_limits = tuple((0.0, hi - lo) for lo, hi in offset_limits)
    kwargs = dict(azimuth_deg=-60, elevation_deg=28, distance=3.4)
    base = axes3d_scene(
        orbit_fixture(limits=base_limits, **kwargs), canvas_size=CanvasSize.pixel_exact(*SIZE)
    )
    shifted = base.visuals[0].positions + np.array([lo for lo, _ in offset_limits])
    offset = axes3d_scene(
        orbit_fixture(limits=offset_limits, **kwargs),
        positions=shifted,
        canvas_size=CanvasSize.pixel_exact(*SIZE),
    )
    with gsp.open_session("matplotlib") as session:
        a = session.render(base)
        b = session.render(offset)
        _save(b, "offset_1e6_5e7")
        pa = next(c for c in a.axes.collections if c.get_gid() == "visual:markers").get_offsets()
        pb = next(c for c in b.axes.collections if c.get_gid() == "visual:markers").get_offsets()
        assert np.allclose(np.asarray(pa), np.asarray(pb), atol=1e-9)
