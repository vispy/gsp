"""Data-anchored screen-space triangles (primitivevisual.pixel_offset.v1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gsp.protocol import (
    CoordinateChannel,
    CoordinateMapping2D,
    CoordinateSpace,
    PrimitiveTopology,
    PrimitiveVisual,
    VisualTransformBinding,
)

OFFSETS = np.array([[-4, -4], [4, -4], [0, 5], [0, 0], [9, 0], [0, 9]], dtype=np.float32)


def _visual(**changes: Any) -> PrimitiveVisual:
    values: dict[str, Any] = dict(
        id="markers",
        topology=PrimitiveTopology.TRIANGLE_LIST,
        positions=np.repeat([[0.0, 1.0], [2.0, 3.0]], 3, axis=0),
        colors=np.repeat(np.array([[255, 0, 0, 255], [0, 0, 255, 90]], np.uint8), 3, axis=0),
        offsets_px=OFFSETS,
    )
    return PrimitiveVisual(**(values | changes))


def test_offsets_are_owned_and_optional() -> None:
    source = OFFSETS.copy()
    visual = _visual(offsets_px=source)
    source[:] = 0
    assert visual.offsets_px is not None
    np.testing.assert_array_equal(visual.offsets_px, OFFSETS)
    assert not visual.offsets_px.flags.writeable
    assert _visual(offsets_px=None).offsets_px is None
    _visual(colors=np.array([0.0, 0.0, 0.0, 0.5]))  # One color for every triangle.


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"offsets_px": np.zeros((5, 2))}, "shape"),
        ({"offsets_px": np.full((6, 2), np.nan)}, "finite"),
        ({"topology": PrimitiveTopology.TRIANGLE_STRIP}, "unindexed triangle list"),
        ({"indices": np.arange(6)}, "unindexed triangle list"),
        ({"positions": np.zeros((6, 3))}, "2D DATA"),
        ({"coordinate_space": CoordinateSpace.NDC}, "2D DATA"),
        ({"transform": VisualTransformBinding("transform")}, "transforms"),
        ({"positions": np.arange(12.0).reshape(6, 2)}, "one anchor"),
        ({"colors": np.arange(24, dtype=np.uint8).reshape(6, 4)}, "one color"),
    ],
)
def test_unrepresented_geometry_is_refused(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _visual(**changes)


def test_mixed_coordinates_are_refused() -> None:
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], dtype=np.float64)
    with pytest.raises(ValueError, match="pixel offsets do not support"):
        _visual(
            positions=corners,
            colors=np.array([0, 0, 0, 255], np.uint8),
            coordinate_mapping=CoordinateMapping2D(
                CoordinateChannel.DATA, CoordinateChannel.PLOT_FRACTION
            ),
        )


@pytest.mark.parametrize("offsets", [OFFSETS.tolist(), OFFSETS.astype(np.int64)])
def test_offsets_need_float_arrays(offsets: Any) -> None:
    with pytest.raises(TypeError, match="offsets_px"):
        _visual(offsets_px=offsets)
