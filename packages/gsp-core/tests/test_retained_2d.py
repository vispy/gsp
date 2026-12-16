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
from gsp.retained import prepare_retained_2d_update, RetainedStructureError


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
    with pytest.raises(
        RetainedStructureError if bad in ("points", "topology", "attachment") else ValueError
    ):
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


@pytest.fixture
def primitive_scene(scene):
    from gsp.protocol import PrimitiveTopology, PrimitiveVisual

    bars = PrimitiveVisual(
        "bars",
        PrimitiveTopology.TRIANGLE_LIST,
        np.array([[0, 0], [1, 0], [1, 2], [0, 0], [1, 2], [0, 2]], np.float64),
        np.tile(np.array([[40, 120, 200, 255]], np.uint8), (6, 1)),
        coordinate_space=CoordinateSpace.DATA,
    )
    return replace(
        scene,
        visuals=(*scene.visuals, bars),
        attachments=(*scene.attachments, VisualAttachment(bars.id, "panel", "view")),
    )


def test_primitive_values_retain_unchanged_payloads_and_other_visuals(primitive_scene):
    bars = primitive_scene.visuals[-1]
    taller = bars.positions.copy()
    taller[[2, 4, 5], 1] = 3
    result = prepare_retained_2d_update(
        primitive_scene,
        replace(
            primitive_scene,
            visuals=(*primitive_scene.visuals[:-1], replace(bars, positions=taller)),
        ),
    )
    assert result.visuals[0] is primitive_scene.visuals[0]
    assert result.visuals[-1].colors is bars.colors
    np.testing.assert_array_equal(result.visuals[-1].positions, taller)
    unchanged = prepare_retained_2d_update(
        primitive_scene,
        replace(primitive_scene, visuals=(*primitive_scene.visuals[:-1], replace(bars))),
    )
    assert unchanged.visuals[-1] is bars


@pytest.mark.parametrize("change", ["vertices", "topology", "indices", "transform", "storage"])
def test_primitive_structure_rejected_before_publication(primitive_scene, change):
    from gsp.protocol import PrimitiveTopology

    bars = primitive_scene.visuals[-1]
    if change == "vertices":
        candidate = replace(bars, positions=bars.positions[:3], colors=bars.colors[:3])
    elif change == "topology":
        candidate = replace(bars, topology=PrimitiveTopology.TRIANGLE_STRIP)
    elif change == "indices":
        candidate = replace(bars, indices=np.arange(6, dtype=np.uint32))
    elif change == "transform":
        from gsp.protocol import InlineAffineTransform2D, VisualTransformBinding

        matrix = np.diag([2.0, 1.0, 1.0])
        candidate = replace(
            bars, transform=VisualTransformBinding(inline=InlineAffineTransform2D(matrix))
        )
    else:
        candidate = replace(bars, colors=bars.colors[0])
    with pytest.raises(ValueError, match="primitive"):
        prepare_retained_2d_update(
            primitive_scene,
            replace(primitive_scene, visuals=(*primitive_scene.visuals[:-1], candidate)),
        )


def test_coordinated_frame_contract_still_rejects_primitives(primitive_scene):
    from gsp.updates import prepare_visual_replacements

    with pytest.raises(TypeError, match="PointVisual or ImageVisual"):
        prepare_visual_replacements(primitive_scene, (primitive_scene.visuals[-1],))


@pytest.fixture
def marker_scene(scene):
    from gsp.protocol import MarkerShape, MarkerVisual

    markers = MarkerVisual(
        "markers",
        np.array([[0, 0], [1, 2], [2, 1]], np.float64),
        MarkerShape.SQUARE,
        fill_colors=np.tile(np.array([[40, 120, 200, 255]], np.uint8), (3, 1)),
        sizes=np.array([8, 9, 10], np.float32),
        angle=np.pi / 2,
        coordinate_space=CoordinateSpace.DATA,
    )
    return replace(
        scene,
        visuals=(*scene.visuals, markers),
        attachments=(*scene.attachments, VisualAttachment(markers.id, "panel", "view")),
    )


def test_marker_values_retain_unchanged_payloads(marker_scene):
    markers = marker_scene.visuals[-1]
    moved = markers.positions + 1
    result = prepare_retained_2d_update(
        marker_scene,
        replace(
            marker_scene, visuals=(*marker_scene.visuals[:-1], replace(markers, positions=moved))
        ),
    )
    assert result.visuals[0] is marker_scene.visuals[0]
    assert result.visuals[-1].fill_colors is markers.fill_colors
    assert result.visuals[-1].sizes is markers.sizes
    np.testing.assert_array_equal(result.visuals[-1].positions, moved)
    unchanged = prepare_retained_2d_update(
        marker_scene,
        replace(marker_scene, visuals=(*marker_scene.visuals[:-1], replace(markers))),
    )
    assert unchanged.visuals[-1] is markers


@pytest.mark.parametrize("change", ["count", "shape", "source_indices", "stroke", "storage"])
def test_marker_structure_rejected_before_publication(marker_scene, change):
    from gsp.protocol import MarkerShape

    markers = marker_scene.visuals[-1]
    if change == "count":
        candidate = replace(
            markers,
            positions=markers.positions[:2],
            fill_colors=markers.fill_colors[:2],
            sizes=markers.sizes[:2],
        )
    elif change == "shape":
        candidate = replace(markers, shape=MarkerShape.DIAMOND)
    elif change == "source_indices":
        candidate = replace(
            markers, source_indices=np.arange(len(markers.positions), dtype=np.int64)
        )
    elif change == "stroke":
        candidate = replace(markers, stroke_width=1.0)
    else:
        candidate = replace(markers, sizes=8.0)
    with pytest.raises(ValueError, match="marker"):
        prepare_retained_2d_update(
            marker_scene,
            replace(marker_scene, visuals=(*marker_scene.visuals[:-1], candidate)),
        )


def _masked_disc_scene(marker_scene, indices):
    from gsp.protocol import MarkerShape

    markers = marker_scene.visuals[-1]
    disc = replace(
        markers,
        shape=MarkerShape.DISC,
        positions=markers.positions[:2],
        fill_colors=markers.fill_colors[:2],
        sizes=markers.sizes[:2],
        source_indices=None if indices is None else np.array(indices, np.int64),
    )
    return replace(marker_scene, visuals=(*marker_scene.visuals[:-1], disc))


@pytest.mark.parametrize(
    ("before", "after"), [([2, 7], [3, 8]), ([2, 7], [7, 2]), (None, [2, 7]), ([2, 7], None)]
)
def test_marker_source_rows_change_requests_scene_rebuild(marker_scene, before, after):
    old = _masked_disc_scene(marker_scene, before)
    proposed = _masked_disc_scene(marker_scene, after)
    with pytest.raises(RetainedStructureError, match="marker update cannot change source_indices"):
        prepare_retained_2d_update(old, proposed)


def test_equal_marker_source_rows_are_retained(marker_scene):
    old = _masked_disc_scene(marker_scene, [2, 7])
    proposed = _masked_disc_scene(marker_scene, [2, 7])
    disc = proposed.visuals[-1]
    moved = replace(disc, positions=disc.positions + 1)
    result = prepare_retained_2d_update(
        old, replace(proposed, visuals=(*proposed.visuals[:-1], moved))
    )
    assert result.visuals[-1].source_indices is old.visuals[-1].source_indices
    np.testing.assert_array_equal(result.visuals[-1].positions, moved.positions)


def test_unsupported_marker_style_change_is_not_a_rebuild_request(marker_scene):
    old = _masked_disc_scene(marker_scene, [2, 7])
    styled = replace(old.visuals[-1], stroke_width=1.0)
    with pytest.raises(ValueError, match="cannot change stroke_width") as error:
        prepare_retained_2d_update(old, replace(old, visuals=(*old.visuals[:-1], styled)))
    assert not isinstance(error.value, RetainedStructureError)


def test_text_visuals_are_retained_unchanged_only(scene):
    from gsp.protocol import TextVisual

    text = TextVisual(
        "label", ("a",), np.array([[0.5, 0.5]]), CoordinateSpace.DATA, offset_px=np.ones((1, 2))
    )
    with_text = replace(
        scene,
        visuals=(*scene.visuals, text),
        attachments=(*scene.attachments, VisualAttachment("label", "panel", "view")),
    )
    point = with_text.visuals[0]
    moved = replace(point, positions=np.array([[1, 1], [2, 2]], np.float32))
    result = prepare_retained_2d_update(
        with_text, replace(with_text, visuals=(moved, with_text.visuals[1], replace(text)))
    )
    assert result.visuals[2] is text
    with pytest.raises(ValueError, match="cannot change text visuals"):
        prepare_retained_2d_update(
            with_text,
            replace(with_text, visuals=(*with_text.visuals[:2], replace(text, texts=("b",)))),
        )


def test_marker_angles_update_without_replacing_positions(marker_scene):
    markers = marker_scene.visuals[-1]
    rotated = replace(markers, angle=0.7)
    updated = prepare_retained_2d_update(
        marker_scene, replace(marker_scene, visuals=(*marker_scene.visuals[:-1], rotated))
    )
    assert updated.visuals[-1].positions is markers.positions
    assert updated.visuals[-1].angle == 0.7
