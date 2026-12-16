"""Data-anchored screen-space strokes of ``SegmentVisual`` (segmentvisual.pixel_offset.v1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, SegmentVisual, StrokeCap


def _visual(**changes: Any) -> SegmentVisual:
    anchors = np.array([[0.0, 1.0], [2.0, 3.0]])
    values: dict[str, Any] = dict(
        id="caps",
        start_positions=anchors,
        end_positions=anchors,
        colors=np.tile(np.array([0, 0, 0, 255], np.uint8), (2, 1)),
        widths=1.0,
        coordinate_space=CoordinateSpace.DATA,
        start_offsets_px=np.array([[-4.0, 0.0], [0.0, -4.0]]),
        end_offsets_px=np.array([[4.0, 0.0], [0.0, 4.0]]),
    )
    return SegmentVisual(**(values | changes))


def test_offsets_are_owned_and_stacked() -> None:
    offsets = _visual().offset_values()
    assert offsets is not None
    np.testing.assert_array_equal(offsets, [[[-4, 0], [4, 0]], [[0, -4], [0, 4]]])
    ordinary = _visual(start_offsets_px=None, end_offsets_px=None)
    assert ordinary.offset_values() is None


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"end_offsets_px": None}, "together"),
        ({"end_offsets_px": np.zeros((1, 2))}, "shape"),
        ({"end_offsets_px": np.array([[np.nan, 0.0], [0.0, 4.0]])}, "finite"),
        ({"end_offsets_px": np.array([[-4.0, 0.0], [0.0, 4.0]])}, "nonzero length"),
        ({"end_positions": np.array([[0.0, 1.0], [2.0, 4.0]])}, "equal start and end"),
        ({"start_positions": np.zeros((2, 3)), "end_positions": np.zeros((2, 3))}, "2D"),
        ({"cap": StrokeCap.ROUND}, "butt or square"),
    ],
)
def test_invalid_offsets_are_refused(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _visual(**changes)


@pytest.mark.parametrize("offsets", [[[4.0, 0.0], [0.0, 4.0]], np.ones((2, 2), np.int64)])
def test_offsets_need_float_arrays(offsets: Any) -> None:
    with pytest.raises(TypeError):
        _visual(end_offsets_px=offsets)
