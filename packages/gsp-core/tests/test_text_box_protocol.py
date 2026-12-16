"""TextVisual box and arrow validation and shared pixel geometry."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, TextAnchorY, TextMarkup, TextVisual
from gsp.protocol.text_box import TextArrow, TextBox, decoration_strokes

WHITE, BLACK = (255, 255, 255, 255), (0, 0, 0, 255)


def _text(texts: tuple[str, ...] = ("peak",), **kwargs: Any) -> TextVisual:
    kwargs.setdefault("font_size_px", 10.0)
    return TextVisual("t", texts, np.zeros((len(texts), 2)), CoordinateSpace.DATA, **kwargs)


def _paint(visual: TextVisual, widths: list[float], points: np.ndarray) -> np.ndarray:
    """Number of strokes covering each point."""
    strokes = decoration_strokes(visual, widths)
    count = np.zeros(len(points), dtype=int)
    for (start, end), width in zip(strokes.offsets_px, strokes.widths_px, strict=True):
        length = math.dist(start, end)
        unit = (end - start) / length
        local = points - start
        along, across = local @ unit, local @ np.array([-unit[1], unit[0]])
        count += (along > 0) & (along < length) & (abs(across) < 0.5 * width)
    return count


def test_square_box_surrounds_every_line() -> None:
    visual = _text(
        ("a", "b"), box=TextBox(WHITE, pad_px=2.0), offset_px=np.array([[5.0, 12.0], [5.0, 0.0]])
    )
    strokes = decoration_strokes(visual, [30.0, 40.0])
    assert len(strokes.widths_px) == 1
    # x: 5..45 and y: -2.4..19.6, grown by the padding.
    np.testing.assert_allclose(strokes.widths_px, [26.0], atol=1e-5)
    np.testing.assert_allclose(strokes.offsets_px[0], [[3.0, 8.6], [47.0, 8.6]], atol=1e-5)


def test_box_rotates_with_the_text() -> None:
    visual = _text(box=TextBox(WHITE), rotation_rad=math.pi / 2)
    strokes = decoration_strokes(visual, [40.0])
    np.testing.assert_allclose(strokes.offsets_px[0], [[-2.6, 0.0], [-2.6, 40.0]], atol=1e-5)


@pytest.mark.parametrize("alpha", [128, 255])
def test_rounded_box_matches_the_rounded_rectangle(alpha: int) -> None:
    visual = _text(box=TextBox((245, 222, 179, alpha), pad_px=6.0, radius_px=6.0))
    grid = np.stack(np.meshgrid(np.arange(-8, 49, 0.37), np.arange(-11, 17, 0.37)), -1)
    points = grid.reshape(-1, 2)
    count = _paint(visual, [40.0], points)
    q = np.abs(points - [20.0, 2.6]) - [20.0, 5.0]  # Half size minus radius.
    distance = np.hypot(*np.maximum(q, 0).T) + np.minimum(q.max(axis=1), 0) - 6.0
    assert np.all(count[distance < -0.8] > 0)
    assert np.all(count[distance > 0.8] == 0)
    if alpha < 255:
        assert count.max() == 1  # Translucent paint never overlaps itself.


def test_translucent_edge_is_a_disjoint_ring() -> None:
    visual = _text(box=TextBox(None, (0, 0, 0, 128), edge_width_px=2.0, pad_px=4.0, radius_px=4.0))
    points = np.array([[20.0, 2.6], [-4.0, 2.6], [20.0, -6.1], [43.9, 2.6]])
    assert _paint(visual, [40.0], points).tolist() == [0, 1, 1, 1]


def test_arrow_leaves_the_box_and_ends_at_the_anchor() -> None:
    arrow = TextArrow(BLACK, 1.0, 5.0, 2.5, start_gap_px=2.0, tip_gap_px=3.0)
    visual = _text(arrow=arrow, box=TextBox(WHITE, pad_px=4.0), offset_px=np.array([[-20.0, 47.4]]))
    strokes = decoration_strokes(visual, [40.0])
    shaft, left, right, _box = strokes.offsets_px
    np.testing.assert_allclose(shaft[0], [0.0, 50.0 - 9.0 - 2.0], atol=1e-4)
    mitre = 0.5 * math.hypot(5.0, 2.5) / 2.5
    np.testing.assert_allclose(shaft[1], [0.0, 3.0 + mitre], atol=1e-4)
    np.testing.assert_allclose(left[0] + right[0], [0.0, 2 * (3.0 + mitre + 5.0)], atol=1e-4)
    assert abs(left[0, 0]) == pytest.approx(2.5, abs=1e-4)


def test_no_arrow_when_the_gaps_leave_no_room() -> None:
    visual = _text(arrow=TextArrow(BLACK, tip_gap_px=500.0))
    assert len(decoration_strokes(visual, [40.0]).widths_px) == 0


@pytest.mark.parametrize(
    "build",
    [
        lambda: TextBox(None),
        lambda: TextBox(WHITE, pad_px=-1.0),
        lambda: TextBox(None, BLACK, radius_px=3.0),
        lambda: TextArrow((0, 0, 0, 10)),
        lambda: TextArrow(BLACK, head_length_px=3.0),
        lambda: _text(box=TextBox(WHITE), anchor_y=TextAnchorY.TOP),
        lambda: _text(("$x$",), box=TextBox(WHITE), markup=TextMarkup.MATHTEXT),
        lambda: TextVisual("t", ("a",), np.zeros((1, 2)), CoordinateSpace.NDC, box=TextBox(WHITE)),
        lambda: TextVisual("t", ("a", "b"), np.eye(2), CoordinateSpace.DATA, box=TextBox(WHITE)),
    ],
)
def test_unrepresented_decorations_are_refused(build: Any) -> None:
    with pytest.raises(ValueError):
        build()
