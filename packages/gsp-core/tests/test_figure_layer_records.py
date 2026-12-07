from dataclasses import replace

import numpy as np
import pytest

from gsp import Scene
from gsp.protocol import (
    CanvasSize,
    FigureImageLayer,
    FigureLayerPhase,
    Panel,
    full_target_panel_layout,
)
from gsp.updates import prepare_figure_layer_update


def layer(image=None, **kwargs):
    return FigureImageLayer(
        "layer:under",
        np.zeros((8, 10, 4), np.uint8) if image is None else image,
        FigureLayerPhase.UNDERLAY,
        **kwargs,
    )


def scene():
    return Scene(
        "scene:layers",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        canvas_size=CanvasSize.pixel_exact(10, 8),
        figure_layers=(layer(),),
    )


def test_owned_pixels_and_scene_layer_sequence():
    pixels = np.zeros((8, 20, 4), np.uint8)[:, ::2]
    value = layer(pixels)
    pixels[:] = 255
    assert not value.image.any()
    assert value.image.flags.c_contiguous
    with pytest.raises(ValueError):
        value.image.setflags(write=True)
    values = [value]
    snapshot = replace(scene(), figure_layers=values)
    values.clear()
    assert snapshot.figure_layers == (value,)


@pytest.mark.parametrize(
    "image",
    [np.zeros((2, 2, 4), np.float32), np.zeros((0, 3, 4), np.uint8), np.zeros((2, 2, 3), np.uint8)],
)
def test_invalid_pixels(image):
    with pytest.raises((ValueError, TypeError)):
        layer(image)


def test_rejects_bad_layer_metadata_and_scene_relationships():
    with pytest.raises(TypeError):
        layer(order=True)
    with pytest.raises(TypeError):
        replace(layer(), phase="underlay")
    with pytest.raises(ValueError, match="unique"):
        replace(scene(), figure_layers=(layer(), layer()))
    with pytest.raises(ValueError, match="collide"):
        replace(scene(), figure_layers=(replace(layer(), id="panel:main"),))
    with pytest.raises(ValueError, match="canvas_size"):
        replace(scene(), canvas_size=None)


def test_preflight_validates_entire_update_and_revision_without_mutating_scene():
    original = scene()
    values = (replace(layer(), image=np.full((8, 10, 4), 128, np.uint8)),)

    def prepare(layers=values, revision=2):
        return prepare_figure_layer_update(
            original, layers, expected_revision=revision, current_revision=2, width=10, height=8
        )

    updated = prepare()
    assert not original.figure_layers[0].image.any()
    assert np.all(updated.figure_layers[0].image == 128)
    for layers in (
        (),
        (replace(values[0], order=1),),
        (replace(values[0], image=np.zeros((9, 10, 4), np.uint8)),),
    ):
        with pytest.raises(ValueError):
            prepare(layers)
    for revision in (1, True, 2.0):
        with pytest.raises(ValueError, match="revision"):
            prepare(revision=revision)
