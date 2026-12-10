"""GSP-SCENE-023 CoordinateSpace.AXES validation."""

import dataclasses

import numpy as np
import pytest
from conformance.axes_text_support import axes_text_scene
from gsp.protocol import (
    CoordinateSpace,
    LayoutCapability,
    PointVisual,
    TextVisual,
    VisualAttachment,
)


def test_axes_text_scene_validates() -> None:
    scene = axes_text_scene()
    visual = next(v for v in scene.visuals if v.id == "text:axes")
    assert visual.coordinate_space is CoordinateSpace.AXES
    assert LayoutCapability().axes_text is False


def _with_attachment(scene, attachment):  # type: ignore[no-untyped-def]
    return dataclasses.replace(
        scene,
        attachments=tuple(
            attachment if a.visual_id == attachment.visual_id else a for a in scene.attachments
        ),
    )


def test_axes_text_requires_a_view2d_attachment() -> None:
    scene = axes_text_scene()
    with pytest.raises(ValueError, match="requires a View2D attachment"):
        _with_attachment(scene, VisualAttachment("text:axes", "panel:top", None))


def test_axes_space_is_text_only() -> None:
    scene = axes_text_scene()
    points = PointVisual(
        "points:axes",
        np.asarray([[0.5, 0.5]]),
        colors=np.asarray([[0, 0, 0, 255]], dtype=np.uint8),
        sizes=np.asarray([4.0], dtype=np.float32),
        coordinate_space=CoordinateSpace.AXES,
    )
    with pytest.raises(ValueError, match="only supported for 2D TextVisual"):
        dataclasses.replace(
            scene,
            visuals=(*scene.visuals, points),
            attachments=(
                *scene.attachments,
                VisualAttachment(points.id, "panel:top", "view:top"),
            ),
        )


def test_axes_text_refuses_positions3d() -> None:
    scene = axes_text_scene()
    text = TextVisual("text:3d", ("a",), np.asarray([[0.5, 0.5, 0.5]]), CoordinateSpace.AXES)
    with pytest.raises(ValueError):
        dataclasses.replace(
            scene,
            visuals=(*scene.visuals, text),
            attachments=(*scene.attachments, VisualAttachment(text.id, "panel:top", "view:top")),
        )
