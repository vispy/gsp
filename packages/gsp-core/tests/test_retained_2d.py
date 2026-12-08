"""Whole-scene preflight and payload retention for ordinary native 2D updates."""

from dataclasses import replace

import numpy as np
import pytest
from gsp import Scene
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    ImageVisual,
    Panel,
    PointVisual,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.retained import prepare_retained_2d_update


@pytest.fixture
def scene():
    p = PointVisual(
        "points",
        np.array([[0, 0], [1, 1]], np.float32),
        np.array([[255, 0, 0, 255]] * 2, np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    i = ImageVisual("image", np.zeros((2, 3, 4), np.uint8), (0, 3, 0, 2), CoordinateSpace.DATA)
    return Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(p, i),
        views2d=(View2D("view", "panel"),),
        attachments=tuple(VisualAttachment(v.id, "panel", "view") for v in (p, i)),
    )


def test_unchanged_values_reuse_payloads_and_noop_visual_tuple(scene):
    point, image = scene.visuals
    proposed = replace(scene, visuals=(replace(point), replace(image)))
    result = prepare_retained_2d_update(scene, proposed)
    assert result.visuals is scene.visuals
    recolored = replace(point, colors=np.array([[0, 0, 255, 255]] * 2, np.uint8))
    result = prepare_retained_2d_update(scene, replace(scene, visuals=(recolored, image)))
    assert result.visuals[0].positions is point.positions
    assert result.visuals[1] is image
    np.testing.assert_array_equal(result.visuals[0].colors, recolored.colors)


def test_ranges_and_image_values_can_change_together(scene):
    point, image = scene.visuals
    updated = replace(
        scene,
        visuals=(point, replace(image, image=np.full((2, 3, 4), 255, np.uint8))),
        views2d=(replace(scene.views2d[0], x_range=(-2, 4)),),
    )
    result = prepare_retained_2d_update(scene, updated)
    assert result.views2d[0].x_range == (-2, 4)
    assert result.visuals[0] is point
    assert np.all(result.visuals[1].image == 255)


@pytest.mark.parametrize("bad", ["points", "image", "topology", "canvas", "attachment"])
def test_structural_changes_are_rejected_before_backend_mutation(scene, bad):
    point, image = scene.visuals
    if bad == "points":
        candidate = replace(
            scene,
            visuals=(
                replace(
                    point, positions=np.zeros((1, 2), np.float32), colors=np.zeros((1, 4), np.uint8)
                ),
                image,
            ),
        )
    elif bad == "image":
        candidate = replace(
            scene, visuals=(point, replace(image, image=np.zeros((4, 4, 4), np.uint8)))
        )
    elif bad == "topology":
        candidate = replace(scene, visuals=(image, point))
    elif bad == "canvas":
        candidate = replace(scene, canvas_size=CanvasSize.reference_px(400, 300))
    else:
        candidate = replace(
            scene, attachments=(replace(scene.attachments[0], visible=False), scene.attachments[1])
        )
    with pytest.raises(ValueError):
        prepare_retained_2d_update(scene, candidate)


@pytest.fixture
def path_scene(scene):
    from gsp.protocol import PathVisual

    path = PathVisual(
        "path",
        np.array([[0, 0], [1, 1], [2, 0], [3, 1]], np.float64),
        (4,),
        np.array([[255, 0, 0, 255]], np.uint8),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    return replace(
        scene,
        visuals=(*scene.visuals, path),
        attachments=(*scene.attachments, VisualAttachment(path.id, "panel", "view")),
    )


def test_path_values_retain_unchanged_payloads_and_other_visuals(path_scene):
    path = path_scene.visuals[-1]
    result = prepare_retained_2d_update(
        path_scene,
        replace(path_scene, visuals=(*path_scene.visuals[:-1], replace(path, widths=3.0))),
    )
    assert result.visuals[0] is path_scene.visuals[0]
    assert result.visuals[-1].positions is path.positions
    assert result.visuals[-1].colors is path.colors
    assert result.visuals[-1].widths == 3.0


@pytest.mark.parametrize("change", ["vertices", "partition", "cap", "transform", "storage"])
def test_path_structure_rejected_before_publication(path_scene, change):
    from gsp.protocol import StrokeCap

    path = path_scene.visuals[-1]
    if change == "vertices":
        candidate = replace(path, positions=np.zeros((3, 2)), path_lengths=(3,))
    elif change == "partition":
        candidate = replace(path, path_lengths=(2, 2), colors=np.tile(path.colors, (2, 1)))
    elif change == "cap":
        candidate = replace(path, cap=StrokeCap.ROUND)
    elif change == "storage":
        candidate = replace(path, widths=np.array([2.0], np.float32))
    else:
        candidate = replace(path, coordinate_space=CoordinateSpace.NDC)
    with pytest.raises(ValueError):
        prepare_retained_2d_update(
            path_scene, replace(path_scene, visuals=(*path_scene.visuals[:-1], candidate))
        )


def test_coordinated_frame_contract_still_rejects_paths(path_scene):
    from gsp.updates import prepare_visual_replacements

    with pytest.raises(TypeError, match="PointVisual or ImageVisual"):
        prepare_visual_replacements(path_scene, (replace(path_scene.visuals[-1], widths=4.0),))
