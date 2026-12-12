"""MarkerVisual shape vocabulary and serialization."""

import json

import numpy as np
from gsp.protocol import MarkerShape, MarkerVisual


def test_thin_diamond_serialization_and_scalar_broadcast() -> None:
    visual = MarkerVisual(
        id="visual:markers",
        positions=np.zeros((2, 2), dtype=np.float32),
        shape=MarkerShape.THIN_DIAMOND,
        fill_colors=np.zeros((2, 4), dtype=np.uint8),
    )
    encoded = json.dumps(visual.shape)
    assert encoded == '"thin_diamond"'
    assert MarkerShape(json.loads(encoded)) is MarkerShape.THIN_DIAMOND
    assert visual.shape_values() == (MarkerShape.THIN_DIAMOND,) * 2
