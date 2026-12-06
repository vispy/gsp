import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from gsp.protocol import (
    Camera3D,
    OrthographicProjection3D,
    PerspectiveProjection3D,
    SphereVisual,
    View3D,
)
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.protocol_renderer import render_sphere_visual


def _view3d() -> View3D:
    return View3D(
        id="view:3d",
        panel_id="panel:1",
        camera=Camera3D(eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)),
        projection=OrthographicProjection3D(
            xlim=(-2.0, 2.0), ylim=(-2.0, 2.0), near_far=(0.1, 20.0)
        ),
    )


def test_matplotlib_sphere_projects_data_radii_and_orders_near_last() -> None:
    figure, axes = plt.subplots(figsize=(4, 4), dpi=100)
    try:
        figure.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        visual = SphereVisual(
            id="sphere:adapted",
            positions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            radii=np.array([0.5, 1.0], dtype=np.float32),
            colors=np.array([[255, 0, 0, 255], [0, 0, 255, 255]], dtype=np.uint8),
        )
        artist = render_sphere_visual(axes, visual, view3d=_view3d())
        assert artist.get_gid() == visual.id
        np.testing.assert_allclose(
            np.asarray(artist.get_offsets(), dtype=np.float64),
            [[0.5, 0.5], [0.5, 0.5]],
        )
        np.testing.assert_allclose(
            artist.get_facecolor(),
            [[1, 0, 0, 1], [0, 0, 1, 1]],
        )
        np.testing.assert_allclose(artist.get_sizes(), [5184.0, 20736.0])
    finally:
        plt.close(figure)


def test_matplotlib_perspective_sphere_near_center_has_larger_projected_size() -> None:
    figure, axes = plt.subplots(figsize=(4, 4), dpi=100)
    try:
        figure.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        view3d = View3D(
            id="view:perspective",
            panel_id="panel:1",
            camera=Camera3D(
                eye=(0.0, 0.0, 5.0),
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
            ),
            projection=PerspectiveProjection3D(
                fov_y_degrees=45.0,
                near_far=(0.1, 20.0),
            ),
        )
        visual = SphereVisual(
            id="sphere:perspective",
            positions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            radii=0.5,
            colors=np.array([255, 0, 0, 255], dtype=np.uint8),
        )

        artist = render_sphere_visual(axes, visual, view3d=view3d)

        far_area, near_area = artist.get_sizes()
        assert near_area > far_area
    finally:
        plt.close(figure)


def test_matplotlib_sphere_capability_is_adapted_without_analytic_depth() -> None:
    caps = capability_snapshot()
    assert caps.supports_visual("sphere")
    assert caps.supports_view3d_capability("spherevisual.v1")
    assert not caps.supports_view3d_capability("spherevisual.analytic_surface_depth.v1")
    metadata = caps.metadata["spherevisual"]
    assert isinstance(metadata, str)
    assert "analytic surface depth is not claimed" in metadata
    assert "center-depth painter ordering" in metadata
    assert "view-plane approximation" in metadata


def _lit_sphere_pixels(direction, alpha=255):
    from dataclasses import replace
    from gsp.protocol import DirectionalLight3D

    figure, axes = plt.subplots(figsize=(4, 4), dpi=100)
    try:
        figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
        visual = SphereVisual(
            id="sphere:lit",
            positions=np.array([[0, 0, 0]], dtype=np.float32),
            radii=1.0,
            colors=np.array([255, 0, 0, alpha], dtype=np.uint8),
        )
        view = replace(
            _view3d(),
            ambient_light_intensity=0.2,
            directional_light=DirectionalLight3D(direction_to_light=direction, intensity=0.7),
        )
        render_sphere_visual(axes, visual, view3d=view)
        figure.canvas.draw()
        assert len(axes.collections) == 1
        assert len(axes.images) == 0  # shaded stamps share their collection's draw/lifetime
        return np.asarray(figure.canvas.buffer_rgba()).copy()
    finally:
        plt.close(figure)


def test_sphere_reference_lighting_follows_world_direction_and_preserves_alpha():
    right = _lit_sphere_pixels((1, 0, 1))
    left = _lit_sphere_pixels((-1, 0, 1))
    assert int(right[200, 250, 0]) > int(right[200, 150, 0]) + 30
    assert int(left[200, 150, 0]) > int(left[200, 250, 0]) + 30
    translucent = _lit_sphere_pixels((1, 0, 1), 128)
    np.testing.assert_allclose(
        translucent[200, 200, :3], (right[200, 200, :3].astype(float) + 255) / 2, atol=2
    )
    np.testing.assert_array_equal(right[10, 10], (255, 255, 255, 255))


def test_opt_in_lambert_uses_ray_sphere_normals_under_perspective() -> None:
    from dataclasses import replace
    from gsp.protocol import DirectionalLight3D
    from gsp_matplotlib._sphere_reference import sphere_ray_stamp

    view = replace(
        _view3d(),
        projection=PerspectiveProjection3D(near_far=(0.1, 20)),
        directional_light=DirectionalLight3D(direction_to_light=(0, 0, 9), intensity=1),
    )
    rgba, extent = sphere_ray_stamp([0, 0, 0], 1, [0.6, 0.3, 0.15, 0.4], view, 1, 101)
    np.testing.assert_allclose(rgba[50, 50], [0.6, 0.3, 0.15, 0.4])
    # The tangent ray has zero z-normal contribution at the projected limb.
    assert rgba[50, 1, 0] < rgba[50, 50, 0] * 0.5
    np.testing.assert_allclose(extent[0], 1 - extent[1])
    # A view-plane hemisphere would point +z at the off-axis sphere stamp center.
    offaxis, _ = sphere_ray_stamp([1.5, 0, 0], 1, [1, 1, 1, 1], view, 1, 101)
    assert 0.8 < offaxis[50, 50, 0] < 0.99
    assert offaxis[0, 0, 3] == 0


def test_opt_in_sphere_material_capabilities_do_not_add_depth_claim() -> None:
    from gsp.protocol import (
        SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY,
        SPHERE_VISUAL_SHADING_UNLIT_RGBA_CAPABILITY,
        SPHERE_VISUAL_ANALYTIC_SURFACE_DEPTH_CAPABILITY,
    )

    snapshot = capability_snapshot()
    assert SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY in snapshot.view3d_capabilities
    assert SPHERE_VISUAL_SHADING_UNLIT_RGBA_CAPABILITY in snapshot.view3d_capabilities
    assert SPHERE_VISUAL_ANALYTIC_SURFACE_DEPTH_CAPABILITY not in snapshot.view3d_capabilities
