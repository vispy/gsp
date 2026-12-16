"""Screen-space box and arrow decorations of a 2D ``TextVisual``.

Both follow the text anchor and keep their pixel size under navigation. The box surrounds
the union of all item line boxes in the rotated text frame. A backend supplies only the
advance widths of its own font; :func:`decoration_strokes` then gives the butt-capped
pixel strokes, in paint order, that every adapter draws relative to the anchor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .visuals import TextVisual

TEXT_VISUAL_BOX_CAPABILITY = "textvisual.box.v1"
TEXT_VISUAL_ARROW_CAPABILITY = "textvisual.arrow.v1"

# Line box about the baseline, in font sizes. Fixed so that backends agree on box heights.
LINE_ASCENT_EM = 0.76
LINE_DESCENT_EM = 0.24

Rgba8 = tuple[int, int, int, int]
FloatArray64 = npt.NDArray[np.float64]


def _check_rgba(name: str, value: object) -> None:
    if (
        not isinstance(value, tuple)
        or len(value) != 4
        or any(type(v) is not int or not 0 <= v <= 255 for v in value)
    ):
        raise ValueError(f"{name} must be four integers in [0, 255]")


def _check_lengths(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class TextBox:
    """Background box: pixel padding, corner radius, optional fill and centred edge."""

    face_rgba: Rgba8 | None
    edge_rgba: Rgba8 | None = None
    edge_width_px: float = 1.0
    pad_px: float = 0.0
    radius_px: float = 0.0

    def __post_init__(self) -> None:
        for name in ("face_rgba", "edge_rgba"):
            if getattr(self, name) is not None:
                _check_rgba(name, getattr(self, name))
        if self.face_rgba is None and self.edge_rgba is None:
            raise ValueError("a text box needs a face or an edge")
        _check_lengths(
            edge_width_px=self.edge_width_px, pad_px=self.pad_px, radius_px=self.radius_px
        )
        if self.edge_rgba is not None and self.edge_width_px == 0:
            raise ValueError("a text box edge needs a positive width")
        if (
            self.radius_px > 0
            and self.edge_rgba is not None
            and self.edge_rgba[3] == 255
            and (self.face_rgba is None or self.face_rgba[3] < 255)
        ):
            # Its abutting antialiased pieces would show seams.
            raise ValueError("an opaque rounded edge needs an opaque face")


@dataclass(frozen=True, slots=True)
class TextArrow:
    """Straight opaque line from the text box to the anchor, with an optional open head.

    The line leaves the box centre and starts ``start_gap_px`` outside the box (or outside
    the line boxes grown by ``clearance_px`` when the text has no box).
    """

    rgba: Rgba8
    width_px: float = 1.0
    head_length_px: float = 0.0
    head_width_px: float = 0.0
    start_gap_px: float = 0.0
    tip_gap_px: float = 0.0
    clearance_px: float = 0.0

    def __post_init__(self) -> None:
        _check_rgba("rgba", self.rgba)
        if self.rgba[3] != 255:
            raise ValueError("text arrows must be opaque")
        _check_lengths(
            width_px=self.width_px,
            head_length_px=self.head_length_px,
            head_width_px=self.head_width_px,
            start_gap_px=self.start_gap_px,
            tip_gap_px=self.tip_gap_px,
            clearance_px=self.clearance_px,
        )
        if self.width_px == 0:
            raise ValueError("text arrow width_px must be positive")
        if (self.head_length_px > 0) != (self.head_width_px > 0):
            raise ValueError("an arrow head needs both a length and a width")


@dataclass(frozen=True, slots=True)
class DecorationStrokes:
    """Butt-capped strokes in paint order; pixel offsets from the anchor, +y up."""

    offsets_px: FloatArray64  # (N, 2, 2) start/end
    widths_px: FloatArray64  # (N,)
    rgba: npt.NDArray[np.uint8]  # (N, 4)


def validate_text_decoration(visual: TextVisual) -> None:
    """Refuse decorations whose geometry the text cannot define exactly."""
    from .text_markup import is_formula
    from .visuals import CoordinateSpace, TextAnchorY

    if visual.box is None and visual.arrow is None:
        return
    if visual.box is not None and type(visual.box) is not TextBox:
        raise TypeError("box must be a TextBox")
    if visual.arrow is not None and type(visual.arrow) is not TextArrow:
        raise TypeError("arrow must be a TextArrow")
    if visual.positions.shape[1] != 2 or visual.coordinate_space is CoordinateSpace.NDC:
        raise ValueError("text decorations require 2D DATA or AXES positions")
    if visual.transform is not None:
        raise ValueError("text decorations do not support a visual transform")
    if np.any(visual.positions != visual.positions[0]):
        raise ValueError("decorated text items must share one anchor position")
    if np.any(visual.rotation_values() != visual.rotation_values()[0]):
        raise ValueError("decorated text items must share one rotation")
    if any(anchor is not TextAnchorY.BASELINE for anchor in visual.anchor_y_values()):
        raise ValueError("decorated text requires baseline anchors")
    if any(is_formula(text, visual.markup) for text in visual.texts):
        raise ValueError("decorated formulas are unsupported")


# Bars are (centre x, centre y, width, height) rows in the rotated text frame.
_Bar = tuple[float, float, float, float]


def _half_width(y: float, half: tuple[float, float], radius: float) -> float:
    """Half width of a rounded rectangle at height ``y`` from its centre."""
    inset = abs(y) - (half[1] - radius)
    if radius <= 0 or inset <= 0:
        return half[0]
    return half[0] - radius + math.sqrt(max(radius * radius - inset * inset, 0.0))


def _nested_bars(
    center: tuple[float, float], half: tuple[float, float], radius: float
) -> list[_Bar]:
    """Overlapping bars whose union is the rounded rectangle; for opaque paint only."""
    if radius <= 0:
        return [(*center, 2 * half[0], 2 * half[1])]
    count = max(1, math.ceil(2 * radius))
    angles = [0.5 * math.pi * k / count for k in range(count + 1)]
    return [
        (
            *center,
            2 * (half[0] - radius * (1 - math.cos(a))),
            2 * (half[1] - radius * (1 - math.sin(a))),
        )
        for a in angles
    ]


def _band_bars(
    center: tuple[float, float],
    outer: tuple[float, float],
    radius: float,
    hole: tuple[float, float] | None = None,
    hole_radius: float = 0.0,
) -> list[_Bar]:
    """Disjoint bars covering the rounded rectangle, less an optional rounded hole."""
    cuts = {outer[1]}
    if radius > 0:
        steps = max(1, math.ceil(radius))
        cuts |= {outer[1] - radius * k / steps for k in range(steps + 1)}
    if hole is not None:
        cuts.add(hole[1])
    edges = sorted({round(sign * cut, 9) for cut in cuts for sign in (-1, 1)})
    bars: list[_Bar] = []
    for low, high in zip(edges, edges[1:]):
        y, height = 0.5 * (low + high), high - low
        right = _half_width(y, outer, radius)
        if hole is None or abs(y) >= hole[1]:
            bars.append((center[0], center[1] + y, 2 * right, height))
            continue
        left = _half_width(y, hole, hole_radius)
        middle = 0.5 * (left + right)
        for sign in (-1, 1):
            bars.append((center[0] + sign * middle, center[1] + y, right - left, height))
    return bars


def _box_bars(
    box: TextBox, center: tuple[float, float], half: tuple[float, float]
) -> list[tuple[_Bar, Rgba8]]:
    face, edge = box.face_rgba, box.edge_rgba
    radius = min(box.radius_px, *half)
    grow = 0.5 * box.edge_width_px if edge is not None else 0.0
    outer = (half[0] + grow, half[1] + grow)
    inner = (max(half[0] - grow, 0.0), max(half[1] - grow, 0.0))
    outer_radius = radius + grow if radius > 0 else 0.0
    inner_radius = min(max(radius - grow, 0.0), *inner)
    result: list[tuple[_Bar, Rgba8]] = []
    if face is not None and face[3] == 255 and edge is not None and edge[3] == 255:
        result += [(bar, edge) for bar in _nested_bars(center, outer, outer_radius)]
        return result + [(bar, face) for bar in _nested_bars(center, inner, inner_radius)]
    if face is not None:
        bars = (
            _nested_bars(center, half, radius)
            if face[3] == 255
            else _band_bars(center, half, radius)
        )
        result += [(bar, face) for bar in bars]
    if edge is not None:
        ring = _band_bars(center, outer, outer_radius, inner, inner_radius)
        result += [(bar, edge) for bar in ring]
    return result


def _arrow_lines(
    arrow: TextArrow, center: tuple[float, float], half: tuple[float, float]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Shaft and head lines in the text frame, where the anchor is the origin."""
    distance = math.hypot(*center)
    if distance == 0:
        return []
    ux, uy = -center[0] / distance, -center[1] / distance
    # Distance from the centre to the box boundary along the line.
    leave = min(h / abs(u) if u else math.inf for h, u in zip(half, (ux, uy)))
    start = (leave if leave < distance else 0.0) + arrow.start_gap_px
    end = distance - arrow.tip_gap_px
    if end <= start:
        return []
    reach = math.hypot(arrow.head_length_px, arrow.head_width_px)
    if reach > 0:
        # As in Matplotlib: pull the corner back so that its mitre ends on the target.
        end -= 0.5 * arrow.width_px * reach / arrow.head_width_px
    tip = (center[0] + end * ux, center[1] + end * uy)
    lines = [((center[0] + start * ux, center[1] + start * uy), tip)] if end > start else []
    if reach > 0:
        for sign in (-1, 1):
            dx = (-arrow.head_length_px * ux - sign * arrow.head_width_px * uy) / reach
            dy = (-arrow.head_length_px * uy + sign * arrow.head_width_px * ux) / reach
            cap = 0.5 * arrow.width_px  # Square the corner end.
            lines.append(
                (
                    (tip[0] + reach * dx, tip[1] + reach * dy),
                    (tip[0] - cap * dx, tip[1] - cap * dy),
                )
            )
    return lines


def decoration_strokes(visual: TextVisual, widths_px: Sequence[float]) -> DecorationStrokes:
    """Return the arrow, then the box, for measured item advance ``widths_px``."""
    from .visuals import TextAnchorX

    if len(widths_px) != len(visual.texts):
        raise ValueError("decoration_strokes requires one measured width per text item")
    if any(not math.isfinite(width) or width < 0 for width in widths_px):
        raise ValueError("measured text widths must be finite and non-negative")
    theta = float(visual.rotation_values()[0])
    cos, sin = math.cos(theta), math.sin(theta)
    to_frame = np.array([[cos, -sin], [sin, cos]])  # Row vectors: screen to text frame.
    anchors = visual.offset_values().astype(np.float64) @ to_frame
    share = {TextAnchorX.LEFT: 0.0, TextAnchorX.CENTER: 0.5, TextAnchorX.RIGHT: 1.0}
    left = anchors[:, 0] - np.array([share[a] for a in visual.anchor_x_values()]) * widths_px
    sizes = visual.font_size_values().astype(np.float64)
    x0, x1 = float(np.min(left)), float(np.max(left + np.asarray(widths_px)))
    y0 = float(np.min(anchors[:, 1] - LINE_DESCENT_EM * sizes))
    y1 = float(np.max(anchors[:, 1] + LINE_ASCENT_EM * sizes))
    center = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    pad = visual.box.pad_px if visual.box else visual.arrow.clearance_px if visual.arrow else 0.0
    half = (0.5 * (x1 - x0) + pad, 0.5 * (y1 - y0) + pad)

    ends: list[tuple[tuple[float, float], tuple[float, float]]] = []
    widths: list[float] = []
    colors: list[Rgba8] = []
    if visual.arrow is not None:
        for line in _arrow_lines(visual.arrow, center, half):
            ends.append(line)
            widths.append(visual.arrow.width_px)
            colors.append(visual.arrow.rgba)
    if visual.box is not None:
        for (x, y, width, height), color in _box_bars(visual.box, center, half):
            if width > 0 and height > 0:
                ends.append(((x - 0.5 * width, y), (x + 0.5 * width, y)))
                widths.append(height)
                colors.append(color)
    return DecorationStrokes(
        np.asarray(ends, dtype=np.float64).reshape(-1, 2, 2) @ to_frame.T,
        np.asarray(widths, dtype=np.float64),
        np.asarray(colors, dtype=np.uint8).reshape(-1, 4),
    )
