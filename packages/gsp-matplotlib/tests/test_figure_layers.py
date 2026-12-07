"""Shared layer pixel/identity controls, with opt-in real native execution."""

from dataclasses import replace
from io import BytesIO
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image
import pytest

import gsp
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    FigureImageLayer,
    FigureLayerPhase,
    Panel,
    PanelPlacement,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    PointVisual,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.updates import FIGURE_LAYERS_CAPABILITY


def snapshot(scale=1.0):
    width, height = round(200 * scale), round(160 * scale)
    under = np.full((height, width, 4), (20, 40, 80, 255), np.uint8)
    under[:10, :10] = (0, 200, 100, 255)
    under[-10:, :10] = (200, 100, 0, 255)
    over = np.zeros_like(under)
    over[10:30, 30:70] = (255, 200, 0, 128)
    over[height // 2 - 15 : height // 2 + 15, width // 2 - 15 : width // 2 + 15] = (
        220,
        20,
        180,
        255,
    )
    point = PointVisual(
        "visual:point",
        np.array([[0, 0]], np.float32),
        np.array([[230, 20, 20, 255]], np.uint8),
        sizes=np.array([16], np.float32),
        coordinate_space=CoordinateSpace.DATA,
    )
    return gsp.Scene(
        "scene:layers",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        visuals=(point,),
        views2d=(View2D("view:main", "panel:main", x_range=(-1, 1), y_range=(-1, 1)),),
        attachments=(VisualAttachment(point.id, "panel:main", "view:main"),),
        canvas_size=CanvasSize.reference_px(200, 160).with_requested_device_scale(scale),
        figure_layers=(
            FigureImageLayer("layer:over", over, FigureLayerPhase.OVERLAY),
            FigureImageLayer("layer:under", under, FigureLayerPhase.UNDERLAY),
        ),
    )


def pixels(result, backend):
    if backend == "datoviz":
        return np.asarray(Image.open(BytesIO(result.capture_png_bytes())))
    result.figure.canvas.draw()
    return np.asarray(result.figure.canvas.buffer_rgba()).copy()


@pytest.fixture(params=("matplotlib", "datoviz"))
def backend(request):
    if request.param == "datoviz" and os.environ.get("GSP_COMPAT_NATIVE_TESTS") != "1":
        pytest.skip("real native layers require explicit runtime and shared GPU lease")
    return request.param


@pytest.mark.parametrize("scale", [1.0, 1.25, 2.0])
def test_layer_alpha_order_origin_and_retained_values(backend, scale):
    scene = snapshot(scale)
    with gsp.open_session(backend=backend) as session:
        assert isinstance(session, gsp.FigureLayerSession)
        assert FIGURE_LAYERS_CAPABILITY in session.capabilities.extensions
        result = session.render(scene)
        before = pixels(result, backend)
        height, width = before.shape[:2]
        assert (width, height) == (round(200 * scale), round(160 * scale))
        np.testing.assert_allclose(before[5, 5, :3], (0, 200, 100), atol=1)
        np.testing.assert_allclose(before[-5, 5, :3], (200, 100, 0), atol=1)
        np.testing.assert_allclose(before[20, 50, :3], (138, 120, 40), atol=2)
        np.testing.assert_allclose(before[height // 2, width // 2, :3], (220, 20, 180), atol=1)
        if backend == "matplotlib":
            handles = tuple(id(image) for _, image in result.figure_layer_images)
            point = result.axes.collections[0]
        else:
            handles = dict(result.figure_layer_handles)
            point = result.visuals["visual:point"]
        replacement = tuple(
            replace(layer, image=np.zeros_like(layer.image))
            if layer.phase is FigureLayerPhase.OVERLAY
            else layer
            for layer in scene.figure_layers
        )
        assert session.update_figure_layers(replacement, expected_revision=0) == 1
        after = pixels(result, backend)
        np.testing.assert_allclose(after[height // 2, width // 2, :3], (230, 20, 20), atol=2)
        if backend == "matplotlib":
            assert tuple(id(image) for _, image in result.figure_layer_images) == handles
            assert result.axes.collections[0] is point
        else:
            assert result.figure_layer_handles == handles
            assert result.visuals["visual:point"] is point
        with pytest.raises(ValueError, match="revision"):
            session.update_figure_layers(scene.figure_layers, expected_revision=0)
        np.testing.assert_array_equal(pixels(result, backend), after)
        assert session.scene_revision() == 1
        with pytest.raises(ValueError, match="offscreen-only"):
            session.display(scene)
        with pytest.raises(ValueError, match="offscreen-only"):
            session.run()


def test_matplotlib_upload_failure_holds_scene_without_revision_change(monkeypatch):
    scene = snapshot()
    with gsp.open_session(backend="matplotlib") as session:
        result = session.render(scene)
        images = dict(result.figure_layer_images)
        first, second = [images[layer.id] for layer in scene.figure_layers]
        original_first = first.get_array().copy()

        def fail(_array):
            raise RuntimeError("injected second-layer failure")

        monkeypatch.setattr(second, "set_data", fail)
        replacement = tuple(
            replace(layer, image=np.zeros_like(layer.image)) for layer in scene.figure_layers
        )
        with pytest.raises(RuntimeError, match="injected"):
            session.update_figure_layers(replacement, expected_revision=0)
        assert not np.array_equal(first.get_array(), original_first)
        assert session._scene_revisions[scene.id] == 0
        with pytest.raises(RuntimeError, match="close or render"):
            session.update_figure_layers(scene.figure_layers, expected_revision=0)
        recovered = session.render(scene)
        assert session.scene_revision() == 1
        assert recovered is not result


def test_layers_span_multiple_panels_and_keep_equal_order_stable(backend):
    original = snapshot()
    point = original.visuals[0]
    points = tuple(replace(point, id=f"visual:{i}") for i in range(2))
    panels = tuple(Panel(f"panel:{i}") for i in range(2))
    views = tuple(
        View2D(f"view:{i}", p.id, x_range=(-1, 1), y_range=(-1, 1)) for i, p in enumerate(panels)
    )
    patches = []
    for i, color in enumerate(((20, 200, 200, 255), (200, 100, 0, 255))):
        patch = np.zeros((160, 200, 4), np.uint8)
        patch[:8, 20:30] = color
        patches.append(FigureImageLayer(f"layer:tie:{i}", patch, FigureLayerPhase.OVERLAY, order=4))
    scene = replace(
        original,
        panels=panels,
        visuals=points,
        views2d=views,
        attachments=tuple(
            VisualAttachment(v.id, p.id, view.id)
            for v, p, view in zip(points, panels, views, strict=True)
        ),
        panel_layout=ExplicitPanelLayoutV1(
            placements=tuple(
                PanelPlacement(p.id, NormalizedRenderTargetRect(i * 0.6, 0, 0.4, 1))
                for i, p in enumerate(panels)
            )
        ),
        figure_layers=(*patches, *original.figure_layers),
    )
    with gsp.open_session(backend=backend) as session:
        result = session.render(scene)
        image = pixels(result, backend)
        np.testing.assert_allclose(image[3, 25, :3], (200, 100, 0), atol=1)
        np.testing.assert_allclose(image[80, 40, :3], (230, 20, 20), atol=2)
        np.testing.assert_allclose(image[80, 160, :3], (230, 20, 20), atol=2)
        np.testing.assert_allclose(image[100, 100, :3], (20, 40, 80), atol=1)


def test_matplotlib_rejects_physical_size_mismatch_and_changed_target():
    scene = snapshot()
    with gsp.open_session(backend="matplotlib") as session:
        with pytest.raises(ValueError, match="physical target"):
            session.render(replace(scene, canvas_size=CanvasSize.pixel_exact(220, 160)))
        result = session.render(scene)
        result.figure.set_size_inches(3, 2)
        with pytest.raises(ValueError, match="target changed"):
            session.update_figure_layers(scene.figure_layers, expected_revision=0)


def test_matplotlib_export_keeps_fixed_target_despite_global_tight_setting(tmp_path):
    scene = snapshot()
    path = tmp_path / "layers.png"
    with matplotlib.rc_context({"savefig.bbox": "tight"}):
        with gsp.open_session(backend="matplotlib") as session:
            session.render(scene, target=path)
            assert Image.open(path).size == (200, 160)
            with pytest.raises(ValueError, match="uncropped"):
                session.render(scene, target=path, bbox_inches="tight")
            with pytest.raises(ValueError, match="PNG"):
                session.render(scene, target=tmp_path / "unsupported.svg")
            with pytest.raises(ValueError, match="PNG"):
                session.render(scene, target=path, format="svg")


def test_matplotlib_layer_canvas_is_unmanaged_and_close_releases_artists():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    before = plt.get_fignums()
    session = gsp.open_session(backend="matplotlib")
    result = session.render(snapshot())
    assert type(result.figure.canvas) is FigureCanvasAgg
    assert result.figure.canvas.manager is None
    assert plt.get_fignums() == before
    session.close()
    assert not result.figure_layer_images
    assert not result.figure.images
    assert not result.figure.axes
    session.close()
