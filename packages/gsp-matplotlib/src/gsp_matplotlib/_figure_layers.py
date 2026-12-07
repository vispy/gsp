"""Full-target figure images; no data-space transforms or automatic guides."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gsp import Scene
from gsp.protocol import FigureLayerPhase
from gsp.protocol.figure_layers import ordered_figure_layers, validate_figure_layer_size

if TYPE_CHECKING:
    from .protocol_renderer import MatplotlibProtocolRenderResult


def install_figure_layers(scene: Scene, result: MatplotlibProtocolRenderResult) -> None:
    if not scene.figure_layers:
        return
    canvas = result.resolved_canvas
    validate_figure_layer_size(
        scene.figure_layers, canvas.framebuffer_width, canvas.framebuffer_height
    )
    for axes in result.figure.axes:
        axes.set_axis_off()
        axes.patch.set_visible(False)
    images = []
    for phase in FigureLayerPhase:
        layers = ordered_figure_layers(scene.figure_layers, phase)
        for index, layer in enumerate(layers):
            zorder = index - len(layers) if phase is FigureLayerPhase.UNDERLAY else index + 1
            image = result.figure.figimage(layer.image, origin="upper", zorder=zorder)
            image.set_gid(layer.id)
            images.append((layer.id, image))
    object.__setattr__(result, "figure_layer_images", tuple(images))


def update_figure_layers(scene: Scene, result: MatplotlibProtocolRenderResult) -> None:
    """The caller preflights the full replacement and owns failure containment."""
    images = dict(result.figure_layer_images)
    for layer in scene.figure_layers:
        images[layer.id].set_data(layer.image)
