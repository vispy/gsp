"""Exercise real Matplotlib callback dispatch and canonical camera/artist updates."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
from matplotlib.backend_bases import MouseEvent, ResizeEvent
import numpy as np
import pytest

import gsp
from conformance.p038_support import single_panel_scene
from gsp.protocol import (
    Camera3D,
    CoordinateSpace,
    MeshVisual,
    OrthographicProjection3D,
    PointVisual,
    View2D,
    View3D,
)
from gsp.protocol.view3d import trackball_camera3d


def scene3d():
    return single_panel_scene(
        id="scene:grab",
        visuals=(
            MeshVisual(
                id="visual:mesh",
                positions=np.array(
                    [[-0.4, -0.4, 0], [0.4, -0.4, 0], [0, 0.4, 0]], dtype=np.float32
                ),
                faces=np.array([[0, 1, 2]], dtype=np.uint32),
                color=np.array([220, 50, 30, 255], dtype=np.uint8),
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
        view3d=View3D(
            id="view:3d",
            panel_id="panel:main",
            camera=Camera3D(eye=(0, 0, 4), target=(0, 0, 0), up=(0, 1, 0)),
            projection=OrthographicProjection3D(xlim=(-1, 1), ylim=(-1, 1)),
        ),
    )


def event(result, name, xy, **kwargs):
    e = MouseEvent(name, result.figure.canvas, *xy, **kwargs)
    result.figure.canvas.callbacks.process(name, e)


def drag(result, dx, dy, button=1):
    box = result.axes.bbox
    start = (box.x0 + box.width * 0.5, box.y0 + box.height * 0.5)
    event(result, "button_press_event", start, button=button)
    event(result, "motion_notify_event", (start[0] + dx, start[1] + dy), button=button)
    event(result, "button_release_event", (start[0] + dx, start[1] + dy), button=button)


@pytest.mark.parametrize("dx,dy", [(40, 0), (0, 40)])
def test_virtual_sphere_moves_the_object_with_the_pointer_and_remains_stable(dx, dy):
    camera = Camera3D(eye=(0, 0, 4), target=(0, 0, 0), up=(0, 1, 0))
    moved = trackball_camera3d(camera, (0, 0), (dx / 100, dy / 100))
    assert moved.eye[0] < 0 if dx else moved.eye[1] < 0
    for _ in range(40):
        moved = trackball_camera3d(moved, (0, 0), (0.1, 0.45))
        basis = moved.basis()
        assert np.linalg.norm(np.array(moved.eye) - moved.target) == pytest.approx(4)
        assert np.dot(basis.forward, basis.true_up) == pytest.approx(0, abs=1e-12)
    antipodal = trackball_camera3d(camera, (-1, 0), (1, 0))
    assert np.isfinite(antipodal.eye).all()
    assert np.linalg.norm(np.array(antipodal.eye) - antipodal.target) == pytest.approx(4)


@pytest.mark.parametrize("consumed", [False, True])
def test_3d_drag_updates_camera_artists_and_snapshot_without_resource_growth(consumed):
    scene = scene3d()
    with gsp.open_session("matplotlib") as session:
        initial = session.render(scene)
        result = (
            session.display(scene, layout_snapshot=initial.layout_snapshot) if consumed else initial
        )
        binding = session._view3d_bindings[result.axes]
        count = len(result.axes.collections)
        before = [
            path.vertices.copy()
            for collection in result.axes.collections
            for path in collection.get_paths()
        ]
        old = result.view_snapshot_id
        drag(result, 30, 20)
        assert binding.view.revision > 0
        assert binding.view.camera != scene.views3d[0].camera
        assert result.view_snapshot_id != old
        assert result.view3d_projection_snapshot.eye == binding.view.camera.eye
        after = [
            path.vertices.copy()
            for collection in result.axes.collections
            for path in collection.get_paths()
        ]
        assert any(not np.allclose(a, b) for a, b in zip(before, after, strict=True))
        for _ in range(5):
            drag(result, 20, -10)
        assert len(result.axes.collections) == count
        if consumed:
            assert result.layout_snapshot == initial.layout_snapshot
    assert binding.closed


def test_3d_pan_zoom_reset_toolbar_and_consumed_resize():
    scene = scene3d()
    with gsp.open_session("matplotlib") as session:
        initial = session.render(scene)
        result = session.display(scene, layout_snapshot=initial.layout_snapshot)
        binding = session._view3d_bindings[result.axes]
        drag(result, 30, 15, button=3)
        assert binding.view.camera.target[0] < 0
        assert binding.view.camera.target[1] < 0
        center = result.axes.bbox.get_points().mean(axis=0)
        event(result, "scroll_event", center, button="up", step=1)
        assert binding.view.projection.xlim[1] - binding.view.projection.xlim[0] < 2
        event(result, "button_press_event", center, button=1, dblclick=True)
        assert binding.view.camera == binding.home.camera
        assert binding.view.projection == binding.home.projection
        result.figure.canvas.toolbar = SimpleNamespace(mode="pan/zoom")
        drag(result, 30, 20)
        assert binding.view.camera == binding.home.camera
        result.figure.canvas.toolbar = None
        result.figure.set_size_inches(result.figure.get_size_inches() * 1.2)
        result.figure.canvas.callbacks.process(
            "resize_event", ResizeEvent("resize_event", result.figure.canvas)
        )
        assert binding.layout_stale
        assert any("stale_after_resize" in d for d in session.diagnostics)
        drag(result, 30, 20)
        assert binding.view.camera == binding.home.camera


def test_2d_direct_grab_scroll_anchor_and_reset():
    scene = single_panel_scene(
        id="scene:2d",
        visuals=(
            PointVisual(
                id="visual:p",
                positions=np.array([[0, 0]], dtype=np.float32),
                colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
                sizes=10,
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
        view2d=View2D(id="view:2d", panel_id="panel:main", x_range=(-1, 1), y_range=(-1, 1)),
    )
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene)
        binding = session._view2d_bindings[result.axes]
        before = result.axes.transData.transform((0, 0))
        drag(result, 30, 20)
        after = result.axes.transData.transform((0, 0))
        np.testing.assert_allclose(after - before, (30, 20), atol=1.1)
        center = result.axes.bbox.get_points().mean(axis=0)
        event(result, "scroll_event", center, button="up", step=1)
        assert np.diff(binding.view.x_range)[0] < 2
        event(result, "button_press_event", center, button=1, dblclick=True)
        assert binding.view == binding.home


def test_automatic_3d_resize_reprojects_without_growing_artists():
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene3d())
        count = len(result.axes.collections)
        result.figure.set_size_inches(result.figure.get_size_inches() * 1.2)
        result.figure.canvas.callbacks.process(
            "resize_event", ResizeEvent("resize_event", result.figure.canvas)
        )
        assert not session._view3d_bindings[result.axes].layout_stale
        drag(result, 30, 10)
        assert len(result.axes.collections) == count


def test_mixed_panel_gestures_leave_other_camera_and_layout_unchanged():
    from gsp.protocol import (
        Panel,
        ExplicitPanelLayoutV1,
        PanelPlacement,
        NormalizedRenderTargetRect,
    )

    panels = (Panel("panel:left"), Panel("panel:right"))
    view = scene3d().views3d[0]
    from dataclasses import replace

    view3d = replace(view, panel_id=panels[0].id)
    view2d = View2D(id="view:right", panel_id=panels[1].id)
    scene = gsp.Scene(
        id="scene:mixed",
        panels=panels,
        panel_layout=ExplicitPanelLayoutV1(
            (
                PanelPlacement(panels[0].id, NormalizedRenderTargetRect(0, 0, 0.5, 1)),
                PanelPlacement(panels[1].id, NormalizedRenderTargetRect(0.5, 0, 0.5, 1)),
            )
        ),
        views3d=(view3d,),
        views2d=(view2d,),
    )
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene)
        left = result.axes_for_panel(panels[0].id)
        right = result.axes_for_panel(panels[1].id)
        binding = session._view3d_bindings[left]
        untouched = result.layout_snapshot.panel(panels[1].id)
        box = left.bbox
        start = box.get_points().mean(axis=0)
        event(result, "button_press_event", start, button=1)
        event(result, "motion_notify_event", start + (20, 10), button=1)
        event(result, "button_release_event", start + (20, 10), button=1)
        assert binding.view.camera != view3d.camera
        assert session._view2d_bindings[right].view == view2d
        assert result.layout_snapshot.panel(panels[1].id) == untouched
        camera = binding.view.camera
        start = right.bbox.get_points().mean(axis=0)
        event(result, "button_press_event", start, button=1)
        event(result, "motion_notify_event", start + (20, 10), button=1)
        event(result, "button_release_event", start + (20, 10), button=1)
        assert binding.view.camera == camera
        assert session._view2d_bindings[right].view != view2d
