"""Raster regressions for the adapter's opt-in representative-depth painter."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

from matplotlib.backend_bases import ResizeEvent
import matplotlib.pyplot as plt
import numpy as np
import pytest
from conformance.p038_support import single_panel_scene

import gsp
from gsp.protocol import (
    Camera3D,
    CanvasSize,
    CoordinateSpace,
    DepthMode,
    ExplicitPanelLayoutV1,
    MESH3D_OPAQUE_DEPTH_CAPABILITY,
    MeshColorMode,
    MeshVisual,
    NormalizedRenderTargetRect,
    OrthographicProjection3D,
    PanelPlacement,
    PerspectiveProjection3D,
    PixelVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    SphereVisual,
    SphereShading,
    VectorCap,
    VectorVisual,
    View3D,
)
from gsp_matplotlib.capabilities import capability_snapshot

RED = (255, 0, 0)
BLUE = (0, 0, 255)
FAMILIES = ("mesh", "sphere", "pixel", "vector", "point", "line", "triangle")


def _view(perspective=False):
    projection = (
        PerspectiveProjection3D(fov_y_degrees=45, near_far=(0.1, 20))
        if perspective
        else OrthographicProjection3D(xlim=(-2, 2), ylim=(-2, 2), near_far=(0.1, 20))
    )
    return View3D(
        id="view:depth",
        panel_id="panel:main",
        camera=Camera3D(eye=(0, 0, 5), target=(0, 0, 0), up=(0, 1, 0)),
        projection=projection,
    )


def _visual(family, id, centers, rgb):
    centers = np.asarray(centers, dtype=np.float32)
    rgba = np.asarray((*rgb, 255), dtype=np.uint8)
    if family == "sphere":
        return SphereVisual(id=id, positions=centers, radii=0.36, colors=rgba)
    if family == "pixel":
        return PixelVisual(id=id, positions=centers, pixel_size_px=32, colors=rgba)
    if family == "vector":
        return VectorVisual(
            id=id,
            positions=centers - np.array([0.3, 0, 0], dtype=np.float32),
            vectors=np.tile(np.array([0.6, 0, 0], dtype=np.float32), (len(centers), 1)),
            colors=rgba,
            widths_px=20,
            end_cap=VectorCap.TRIANGLE_OUT,
        )
    if family == "point":
        return PrimitiveVisual(
            id=id,
            positions=centers,
            colors=rgba,
            topology=PrimitiveTopology.POINT_LIST,
        )
    offsets = (
        [[-0.35, 0, 0], [0.35, 0, 0]]
        if family == "line"
        else [[-0.45, -0.4, 0], [0.45, -0.4, 0], [0, 0.5, 0]]
    )
    positions = (centers[:, None, :] + np.asarray(offsets, dtype=np.float32)).reshape(-1, 3)
    if family == "mesh":
        return MeshVisual(
            id=id,
            positions=positions,
            faces=np.arange(len(positions), dtype=np.uint32).reshape(-1, 3),
            coordinate_space=CoordinateSpace.DATA,
            color=rgba,
            color_mode=MeshColorMode.UNIFORM,
        )
    return PrimitiveVisual(
        id=id,
        positions=positions,
        colors=rgba,
        topology=(
            PrimitiveTopology.LINE_LIST if family == "line" else PrimitiveTopology.TRIANGLE_LIST
        ),
    )


def _scene(visuals, *, perspective=False, layers=None, allocation=None):
    extra = {}
    if allocation is not None:
        # An inset allocation leaves canvas pixels outside the View3D plot rectangle.
        extra["panel_layout"] = ExplicitPanelLayoutV1(
            placements=(
                PanelPlacement(
                    panel_id="panel:main", allocation_rect=NormalizedRenderTargetRect(*allocation)
                ),
            )
        )
    scene = single_panel_scene(
        id="scene:depth",
        visuals=tuple(visuals),
        view3d=_view(perspective),
        canvas_size=CanvasSize.pixel_exact(400, 400),
        **extra,
    )
    if layers is not None:
        scene = replace(
            scene,
            attachments=tuple(
                replace(attachment, z_order=layer)
                for attachment, layer in zip(scene.attachments, layers, strict=True)
            ),
        )
    return scene


def _rgb(result, xy=(0.5, 0.5)):
    result.figure.canvas.draw()
    pixels = np.asarray(result.figure.canvas.buffer_rgba())
    x, y = result.axes.transAxes.transform(xy)
    return pixels[pixels.shape[0] - 1 - int(y), int(x), :3].astype(int)


def _assert_color(result, rgb, xy=(0.5, 0.5)):
    np.testing.assert_allclose(_rgb(result, xy), rgb, atol=8)


@pytest.mark.parametrize("perspective", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_near_geometry_wins_independently_of_visual_insertion(perspective, reverse):
    visuals = [
        _visual("mesh", "mesh:near", [(0, 0, 1)], BLUE),
        _visual("sphere", "sphere:far", [(0, 0, -1)], RED),
    ]
    with gsp.open_session("matplotlib") as session:
        result = session.render(
            _scene(visuals[::-1] if reverse else visuals, perspective=perspective),
            depth_order="approximate",
        )
        _assert_color(result, BLUE)


@pytest.mark.parametrize("family", FAMILIES)
def test_individual_items_interleave_with_another_visual(family):
    # The same blue visual must occur on both sides of the red visual in draw order.
    # Sorting whole visuals, or regrouping nonconsecutive runs, fails one sample.
    blue = _visual(family, "visual:blue", [(-0.7, 0, -1), (0.7, 0, 1)], BLUE)
    red = _visual(family, "visual:red", [(-0.7, 0, 0), (0.7, 0, 0)], RED)
    with gsp.open_session("matplotlib") as session:
        # Tiny point markers have different Matplotlib fast paths for a one-item
        # versus a multi-item collection. Match the reference coverage per item.
        references = (
            tuple(
                _visual(family, f"visual:red:{i}", [(x, 0, 0)], RED)
                for i, x in enumerate((-0.7, 0.7))
            )
            if family == "point"
            else (red,)
        )
        result = session.render(_scene((blue, *references)), depth_order="approximate")
        for xy, expected in (((0.325, 0.5), RED), ((0.675, 0.5), BLUE)):
            if family in ("point", "line"):
                # Primitive raster coverage is subpixel and antialiased; the front
                # color must dominate even when the background contributes.
                result.figure.canvas.draw()
                pixels = np.asarray(result.figure.canvas.buffer_rgba())
                x, y = result.axes.transAxes.transform(xy)
                row, col = pixels.shape[0] - int(y), int(x)
                actual = pixels[row - 1 : row + 2, col - 1 : col + 2, :3].astype(int).sum((0, 1))
                channel = int(np.argmax(expected))
                # Tiny point coverage depends on Matplotlib's collection fast
                # path. The front color must dominate; absolute coverage is not
                # a depth guarantee. A reversed order reverses this inequality.
                assert actual[channel] > max(np.delete(actual, channel))
            else:
                _assert_color(result, expected, xy)


def test_default_and_explicit_legacy_preserve_existing_visual_order():
    scene = _scene(
        (
            _visual("mesh", "mesh:near", [(0, 0, 1)], BLUE),
            _visual("sphere", "sphere:far", [(0, 0, -1)], RED),
        )
    )
    with gsp.open_session("matplotlib") as session:
        default = session.render(scene)
        legacy = session.render(scene, depth_order="legacy")
        _assert_color(default, RED)
        np.testing.assert_array_equal(_rgb(default), _rgb(legacy))


@pytest.mark.parametrize("layers,expected", [((0, 1), RED), ((1, 0), BLUE)])
def test_explicit_attachment_layers_override_camera_depth(layers, expected):
    scene = _scene(
        (
            _visual("pixel", "pixel:near", [(0, 0, 1)], BLUE),
            _visual("mesh", "mesh:far", [(0, 0, -1)], RED),
        ),
        layers=layers,
    )
    with gsp.open_session("matplotlib") as session:
        _assert_color(session.render(scene, depth_order="approximate"), expected)


def test_equal_depth_ties_preserve_visual_and_item_order():
    blue = _visual("pixel", "pixel:blue", [(0, 0, 0)], BLUE)
    red = _visual("pixel", "pixel:red", [(0, 0, 0)], RED)
    # Equal-depth items inside one visual must retain source order too.
    batch = replace(
        blue,
        positions=np.zeros((2, 3), dtype=np.float32),
        colors=np.array(
            [(*BLUE, 255), (*RED, 255)],
            dtype=np.uint8,
        ),
    )
    with gsp.open_session("matplotlib") as session:
        for visuals, expected in (((blue, red), RED), ((red, blue), BLUE), ((batch,), RED)):
            _assert_color(session.render(_scene(visuals), depth_order="approximate"), expected)


@pytest.mark.parametrize("overlay", ["ndc", "depth-disabled"])
def test_equal_layer_overlays_follow_sorted_geometry(overlay):
    red = _visual("mesh", "mesh:overlay", [(0, 0, -1)], RED)
    red = (
        replace(red, coordinate_space=CoordinateSpace.NDC)
        if overlay == "ndc"
        else replace(red, depth_test=DepthMode.DISABLED, depth_write=DepthMode.DISABLED)
    )
    scene = _scene((red, _visual("pixel", "pixel:near", [(0, 0, 1)], BLUE)))
    with gsp.open_session("matplotlib") as session:
        _assert_color(session.render(scene, depth_order="approximate"), RED)


def test_live_camera_reversal_and_resize_keep_mode_and_bound_artists():
    scene = _scene(
        (
            _visual("pixel", "pixel:blue", [(0, 0, 1)], BLUE),
            _visual("mesh", "mesh:red", [(0, 0, -1)], RED),
        )
    )
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene, depth_order="approximate")
        binding = session._view3d_bindings[result.axes]
        count = len(result.axes.get_children())
        _assert_color(result, BLUE)
        for eye, expected in (((0, 0, -5), RED), ((0, 0, 5), BLUE)) * 3:
            binding._accept(replace(binding.view, camera=replace(binding.view.camera, eye=eye)))
            _assert_color(result, expected)
            assert len(result.axes.get_children()) == count
        result.figure.set_size_inches(5, 5)
        result.figure.canvas.callbacks.process(
            "resize_event",
            ResizeEvent("resize_event", result.figure.canvas),
        )
        _assert_color(result, BLUE)
        assert len(result.axes.get_children()) == count


@pytest.mark.parametrize("method", ["render", "display"])
def test_invalid_mode_is_rejected_before_figure_allocation(monkeypatch, method):
    scene = _scene((_visual("pixel", "pixel:test", [(0, 0, 0)], RED),))
    with gsp.open_session("matplotlib") as session:

        def forbidden(*args, **kwargs):
            pytest.fail("invalid depth_order allocated a figure")

        monkeypatch.setattr(plt, "figure", forbidden)
        with pytest.raises(ValueError, match="depth_order"):
            getattr(session, method)(scene, depth_order="strict")


@pytest.mark.parametrize("extension", ["png", "svg", "pdf"])
def test_depth_option_does_not_leak_into_savefig(tmp_path, extension):
    scene = _scene((_visual("sphere", "sphere:test", [(0, 0, 0)], BLUE),))
    path = tmp_path / f"approximate.{extension}"
    with gsp.open_session("matplotlib") as session:
        session.render(scene, target=path, depth_order="approximate")
    assert path.stat().st_size > 100


def test_approximation_metadata_keeps_strict_depth_unadvertised():
    caps = capability_snapshot()
    assert "approximate" in str(caps.metadata["depth_order"])
    assert not caps.supports_view3d_capability("spherevisual.analytic_surface_depth.v1")
    assert not caps.supports_view3d_capability(MESH3D_OPAQUE_DEPTH_CAPABILITY)


def test_lambert_sphere_stamp_sorts_between_other_visuals():
    blue = replace(
        _visual("sphere", "sphere:lit", [(-0.7, 0, -1), (0.7, 0, 1)], BLUE),
        shading=SphereShading.LAMBERT,
    )
    red = _visual("mesh", "mesh:red", [(-0.7, 0, 0), (0.7, 0, 0)], RED)
    scene = _scene((blue, red))
    scene = replace(scene, views3d=(replace(scene.views3d[0], ambient_light_intensity=0.5),))
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene, depth_order="approximate")
        _assert_color(result, RED, (0.325, 0.5))
        actual = _rgb(result, (0.675, 0.5))
        assert actual[2] > 50 and actual[0] < 8 and actual[1] < 8


def test_vector_head_and_stem_form_one_ordering_unit():
    blue = _visual("vector", "vector:blue", [(0, 0, 1)], BLUE)
    red = _visual("mesh", "mesh:red", [(0, 0, -1)], RED)
    with gsp.open_session("matplotlib") as session:
        result = session.render(_scene((blue, red)), depth_order="approximate")
        _assert_color(result, BLUE)
        # Head is at x=.3 (axes x=.575); the cap must survive the later red mesh.
        _assert_color(result, BLUE, (0.575, 0.5))


@pytest.mark.parametrize("family", ["mesh", "sphere", "sphere-lambert", "pixel", "vector"])
def test_split_artists_remain_clipped_to_plot(family):
    # The second item overlaps the plot boundary and is emitted in a separate run.
    blue = _visual(
        "sphere" if family == "sphere-lambert" else family,
        "visual:blue",
        [(-0.7, 0, -1), (2, 0, 1)],
        BLUE,
    )
    if family == "sphere-lambert":
        blue = replace(blue, shading=SphereShading.LAMBERT)
    red = _visual("mesh", "mesh:red", [(-0.7, 0, 0)], RED)
    with gsp.open_session("matplotlib") as session:
        scene = _scene((blue, red), allocation=(0.1, 0.1, 0.8, 0.8))
        result = session.render(scene, depth_order="approximate")
        _assert_color(result, (255, 255, 255), (1.025, 0.5))
        artists = [artist for artist in result.axes.get_children() if artist.get_gid() == blue.id]
        assert len(artists) >= 2
        assert all(artist.get_clip_on() and artist.get_clip_box() is not None for artist in artists)


def test_depth_disabled_mesh_preserves_face_source_order():
    mesh = _visual("mesh", "mesh:disabled", [(0, 0, 1), (0, 0, -1)], BLUE)
    mesh = replace(
        mesh,
        depth_test=DepthMode.DISABLED,
        depth_write=DepthMode.DISABLED,
        color_mode=MeshColorMode.FACE,
        color=np.array([(*RED, 255), (*BLUE, 255)], dtype=np.uint8),
    )
    with gsp.open_session("matplotlib") as session:
        _assert_color(session.render(_scene((mesh,)), depth_order="approximate"), BLUE)


def test_depth_test_without_write_has_specific_adaptation_diagnostic():
    mesh = replace(
        _visual("mesh", "mesh:no-write", [(0, 0, 0)], RED),
        depth_test=DepthMode.ENABLED,
        depth_write=DepthMode.DISABLED,
    )
    with gsp.open_session("matplotlib") as session:
        session.render(_scene((mesh,)), depth_order="approximate")
        assert any(
            "matplotlib_depth_write_disabled_adapted" in item for item in session.diagnostics
        )


def test_compatible_clouds_batch_without_losing_ownership_on_redraw():
    rng = np.random.default_rng(42)
    blue = _visual("point", "points:blue", rng.uniform(-0.8, 0.8, (200, 3)), BLUE)
    red = _visual("point", "points:red", rng.uniform(-0.8, 0.8, (200, 3)), RED)
    with gsp.open_session("matplotlib") as session:
        result = session.render(_scene((blue, red)), depth_order="approximate")
        binding = session._view3d_bindings[result.axes]
        for _ in range(5):
            assert len(result.axes.collections) == 1
            collection = result.axes.collections[0]
            assert set(collection._gsp_visual_ids) == {blue.id, red.id}
            assert len(collection.get_offsets()) == 400
            assert len(collection.get_facecolors()) == 400
            binding._accept(binding.view)


@pytest.mark.parametrize(
    "topology,offsets",
    [
        (PrimitiveTopology.LINE_LIST, [[-0.4, 0, 0], [0.4, 0, 0]]),
        (PrimitiveTopology.LINE_STRIP, [[-0.4, 0, 0], [0, 0, 0], [0.4, 0, 0]]),
        (
            PrimitiveTopology.TRIANGLE_LIST,
            [[-0.4, -0.4, 0], [0.4, -0.4, 0], [0, 0.5, 0]],
        ),
        (
            PrimitiveTopology.TRIANGLE_STRIP,
            [[-0.4, -0.4, 0], [0.4, -0.4, 0], [-0.4, 0.4, 0], [0.4, 0.4, 0]],
        ),
    ],
)
def test_indexed_primitive_topologies_sort_against_mesh(topology, offsets):
    positions = np.asarray(offsets, dtype=np.float32) + [0, 0, 1]
    blue = PrimitiveVisual(
        id="primitive:indexed",
        positions=positions.astype(np.float32),
        indices=np.arange(len(positions) - 1, -1, -1, dtype=np.uint32),
        topology=topology,
        colors=np.array([*BLUE, 255], dtype=np.uint8),
    )
    red = _visual("mesh", "mesh:behind", [(0, 0, 0)], RED)
    with gsp.open_session("matplotlib") as session:
        result = session.render(_scene((blue, red)), depth_order="approximate")
        actual = _rgb(result)
        if topology in (PrimitiveTopology.LINE_LIST, PrimitiveTopology.LINE_STRIP):
            # A subpixel stroke can fall in the adjacent raster row. The mesh
            # covers this whole sample region, so blue coverage proves that
            # the nearer line was emitted after it.
            pixels = np.asarray(result.figure.canvas.buffer_rgba())
            x, y = result.axes.transAxes.transform((0.5, 0.5))
            row, col = pixels.shape[0] - int(y), int(x)
            assert pixels[row - 1 : row + 2, col - 1 : col + 2, 2].max() > 20
        else:
            assert actual[2] > actual[0]
