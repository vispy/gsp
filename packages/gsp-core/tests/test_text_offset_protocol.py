"""GSP-VIS-020 TextVisual display-plane logical-pixel offsets."""

import numpy as np
import pytest

from gsp.protocol import CoordinateSpace, TextVisual


def _text(**kwargs: object) -> TextVisual:
    return TextVisual(
        "t",
        ("a", "b"),
        np.zeros((2, 2)),
        CoordinateSpace.DATA,
        **kwargs,  # type: ignore[arg-type]
    )


def test_offsets_default_to_zero_and_are_owned() -> None:
    assert _text().offset_values().tolist() == [[0.0, 0.0], [0.0, 0.0]]
    source = np.array([[1.0, 2.0], [-3.0, 4.0]])
    visual = _text(offset_px=source)
    source[0, 0] = 99.0
    assert visual.offset_values().tolist() == [[1.0, 2.0], [-3.0, 4.0]]
    assert not visual.offset_px.flags.writeable  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("offset", "error"),
    [
        (np.zeros((1, 2)), ValueError),
        (np.zeros((2, 3)), ValueError),
        (np.array([[0.0, np.nan], [0.0, 0.0]]), ValueError),
        (np.zeros((2, 2), dtype=np.int32), TypeError),
        ([[0.0, 0.0], [0.0, 0.0]], TypeError),
    ],
)
def test_invalid_offsets_are_rejected(offset: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        _text(offset_px=offset)


def test_offsets_are_2d_only() -> None:
    with pytest.raises(ValueError, match="2D"):
        TextVisual("t", ("a",), np.zeros((1, 3)), CoordinateSpace.DATA, offset_px=np.zeros((1, 2)))
