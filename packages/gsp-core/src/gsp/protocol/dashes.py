"""Screen-space stroke dash patterns shared by paths and axis guides (GSP-VIS-022)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

STROKE_DASH_MAX_ENTRIES = 16
"""Largest accepted pattern length after odd-length normalization (8 on/off pairs)."""

PATH_VISUAL_DASH_CAPABILITY = "pathvisual.dash.logical_px.v1"
"""A backend realizes ``PathVisual.dash`` (GSP-VIS-022)."""


@dataclass(frozen=True, slots=True)
class StrokeDash:
    """A dash pattern measured along a stroke in logical screen pixels.

    ``pattern`` alternates on and off lengths, starting with on. ``offset`` advances
    the pattern at the start of every subpath: at arc length ``s`` from the first
    vertex, measured on screen for the current view, the stroke is painted when
    ``(s + offset) % period`` falls in an on interval. Lengths are logical pixels, so
    navigation never changes them. An odd-length pattern is repeated once (the
    SVG/PDF/Agg rule) and the offset is reduced to ``[0, period)``; the stored values
    are always normalized. A zero on length paints only the dash caps.
    """

    pattern: tuple[float, ...]
    offset: float = 0.0

    def __post_init__(self) -> None:
        pattern = self.pattern
        if isinstance(pattern, np.ndarray) and pattern.ndim == 1:
            pattern = tuple(pattern.tolist())
        if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
            raise TypeError("StrokeDash pattern must be a sequence of lengths")
        values = tuple(_length("StrokeDash pattern entries", value) for value in pattern)
        if not values:
            raise ValueError("StrokeDash pattern must not be empty")
        if any(value < 0.0 for value in values):
            raise ValueError("StrokeDash pattern entries must be non-negative")
        if len(values) % 2:
            values = values + values
        if len(values) > STROKE_DASH_MAX_ENTRIES:
            raise ValueError(
                f"StrokeDash pattern has more than {STROKE_DASH_MAX_ENTRIES} entries "
                "after odd-length repetition"
            )
        try:
            period = math.fsum(values)
        except OverflowError:
            period = math.inf
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError(
                "StrokeDash pattern needs a positive finite period; use None for solid"
            )
        offset = _length("StrokeDash offset", self.offset) % period
        # A remainder can round up to the period itself for tiny negative offsets.
        object.__setattr__(self, "pattern", values)
        object.__setattr__(self, "offset", 0.0 if offset >= period else offset)

    @property
    def period(self) -> float:
        """Sum of the normalized on and off lengths, in logical pixels."""
        return math.fsum(self.pattern)

    def scaled(self, factor: float) -> StrokeDash:
        """Return the same pattern with every length multiplied by a positive ``factor``."""
        factor = _length("StrokeDash scale factor", factor)
        if factor <= 0.0:
            raise ValueError("StrokeDash scale factor must be positive")
        return StrokeDash(tuple(value * factor for value in self.pattern), self.offset * factor)


def validate_optional_stroke_dash(field_name: str, value: object) -> None:
    """Raise unless ``value`` is ``None`` or a ``StrokeDash``."""
    if value is not None and not isinstance(value, StrokeDash):
        raise TypeError(f"{field_name} must be a StrokeDash or None")


def _length(field_name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{field_name} must be real numbers")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result
