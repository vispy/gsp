"""Full-target decoration rasters, independent of data-panel coordinates."""

from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

from .ids import validate_id
from .ownership import freeze_array_fields


class FigureLayerPhase(str, Enum):
    UNDERLAY = "underlay"
    OVERLAY = "overlay"


@dataclass(frozen=True, slots=True)
class FigureImageLayer:
    """Owned straight RGBA8, encoded-sRGB pixels with a top-left origin.

    Pixels cover the full physical render target at one source pixel per
    framebuffer pixel. Ordering is phase, then order, then scene tuple order.
    """

    id: str
    image: npt.NDArray[np.uint8]
    phase: FigureLayerPhase
    order: int = 0

    def __post_init__(self) -> None:
        validate_id(self.id)
        if not isinstance(self.phase, FigureLayerPhase):
            raise TypeError("figure layer phase must be a FigureLayerPhase")
        if type(self.order) is not int:
            raise TypeError("figure layer order must be an integer")
        if not isinstance(self.image, np.ndarray) or self.image.dtype != np.dtype(np.uint8):
            raise TypeError("figure layer image must be a uint8 numpy array")
        if self.image.ndim != 3 or self.image.shape[2] != 4 or min(self.image.shape[:2]) <= 0:
            raise ValueError("figure layer image must have positive shape (H, W, 4)")
        freeze_array_fields(self)


def ordered_figure_layers(
    layers: tuple[FigureImageLayer, ...], phase: FigureLayerPhase
) -> tuple[FigureImageLayer, ...]:
    """Return stable phase-local draw order."""
    return tuple(sorted((layer for layer in layers if layer.phase is phase), key=lambda x: x.order))


def validate_figure_layer_size(
    layers: tuple[FigureImageLayer, ...], width: int, height: int
) -> None:
    """Require exact resolved physical dimensions before touching a renderer."""
    if any(layer.image.shape[:2] != (height, width) for layer in layers):
        raise ValueError(f"figure layer image must match physical target {width} x {height}")
