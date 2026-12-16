"""ARCH-AXES-2 secondary-axis converters (GSP-SCENE-054, SHARED_FOUNDATIONS F3 tier 1D).

A converter is a chain of 1 to 4 registry steps applied in order. Its inverse runs the
inverse steps in reverse order. A secondary axis shows ``converter(parent value)``: a tick
``t`` sits where the parent value ``inverse(t)`` sits.

| Step | Forward | Inverse | Undefined at |
|---|---|---|---|
| ``affine(a, b)`` | ``a * x + b`` (``a != 0``) | ``(y - b) / a`` | never |
| ``reciprocal(k)`` | ``k / x`` (``k != 0``) | ``k / y`` | ``x == 0`` |
| ``log10()`` | ``log10(x)`` | ``10 ** y`` | ``x <= 0`` |
| ``exp10()`` | ``10 ** x`` | ``log10(y)`` | ``y <= 0`` (inverse) |

Evaluation is float64. A value outside a step's domain gives NaN, as in the native
``dvz_axis_convert_forward``. Arbitrary producer functions are not converters. They stay
refused until the transform plan's static fallback exists (ARCH-XFORM-1 X5).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import numpy as np

AXIS_CONVERTER_SCHEMA = "gsp.axis_converter.v1"
AXIS_CONVERTER_MAX_STEPS = 4


class AxisConverterError(ValueError):
    """Invalid converter (``GSP_GUIDE_CONVERTER_INVALID``)."""

    code = "GSP_GUIDE_CONVERTER_INVALID"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")


class ConverterStepKind(str, Enum):
    """Registry steps; values match the native ``DvzAxisConvertKind`` names."""

    AFFINE = "affine"
    RECIPROCAL = "reciprocal"
    LOG10 = "log10"
    EXP10 = "exp10"


_ARITY = {
    ConverterStepKind.AFFINE: 2,
    ConverterStepKind.RECIPROCAL: 1,
    ConverterStepKind.LOG10: 0,
    ConverterStepKind.EXP10: 0,
}


def _real(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise AxisConverterError(f"{what} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise AxisConverterError(f"{what} must be finite")
    return out


@dataclass(frozen=True, slots=True)
class ConverterStep:
    """One registry step: ``kind`` and its parameters (affine ``(a, b)``, reciprocal ``(k,)``)."""

    kind: ConverterStepKind
    params: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ConverterStepKind):
            try:
                object.__setattr__(self, "kind", ConverterStepKind(self.kind))
            except ValueError:
                raise AxisConverterError(f"unknown converter step {self.kind!r}") from None
        if isinstance(self.params, (str, bytes)) or not hasattr(self.params, "__iter__"):
            raise AxisConverterError("converter step params must be a sequence")
        params = tuple(_real(v, f"{self.kind.value} parameter") for v in self.params)
        if len(params) != _ARITY[self.kind]:
            raise AxisConverterError(
                f"a {self.kind.value} step takes {_ARITY[self.kind]} parameters, got {len(params)}"
            )
        if self.kind in (ConverterStepKind.AFFINE, ConverterStepKind.RECIPROCAL) and (
            params[0] == 0.0
        ):
            raise AxisConverterError(f"a {self.kind.value} step needs a nonzero factor")
        object.__setattr__(self, "params", params)

    @classmethod
    def affine(cls, scale: float, offset: float = 0.0) -> ConverterStep:
        return cls(ConverterStepKind.AFFINE, (scale, offset))

    @classmethod
    def reciprocal(cls, factor: float = 1.0) -> ConverterStep:
        return cls(ConverterStepKind.RECIPROCAL, (factor,))

    @classmethod
    def log10(cls) -> ConverterStep:
        return cls(ConverterStepKind.LOG10)

    @classmethod
    def exp10(cls) -> ConverterStep:
        return cls(ConverterStepKind.EXP10)

    def forward(self, a: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.kind is ConverterStepKind.AFFINE:
                return np.asarray(self.params[0] * a + self.params[1])
            if self.kind is ConverterStepKind.RECIPROCAL:
                return np.where(a == 0.0, np.nan, self.params[0] / np.where(a == 0.0, 1.0, a))
            if self.kind is ConverterStepKind.LOG10:
                return np.where(a > 0.0, np.log10(np.where(a > 0.0, a, 1.0)), np.nan)
            return np.asarray(np.power(10.0, a), dtype=np.float64)

    def inverse(self, a: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.kind is ConverterStepKind.AFFINE:
                return np.asarray((a - self.params[1]) / self.params[0])
            if self.kind is ConverterStepKind.RECIPROCAL:
                return np.where(a == 0.0, np.nan, self.params[0] / np.where(a == 0.0, 1.0, a))
            if self.kind is ConverterStepKind.LOG10:
                return np.asarray(np.power(10.0, a), dtype=np.float64)
            return np.where(a > 0.0, np.log10(np.where(a > 0.0, a, 1.0)), np.nan)

    def map_interval(self, lo: float, hi: float) -> tuple[float, float] | None:
        """Image of the closed interval ``[lo, hi]`` (``lo <= hi``), or None where undefined."""
        if self.kind is ConverterStepKind.RECIPROCAL and lo <= 0.0 <= hi:
            return None
        if self.kind is ConverterStepKind.LOG10 and lo <= 0.0:
            return None
        ends = self.forward(np.array([lo, hi], dtype=np.float64))
        if not np.all(np.isfinite(ends)):
            return None
        return (float(min(ends)), float(max(ends)))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "params": list(self.params)}

    @classmethod
    def from_dict(cls, data: Any) -> ConverterStep:
        if not isinstance(data, dict) or set(data) != {"kind", "params"}:
            raise AxisConverterError("a converter step needs exactly 'kind' and 'params'")
        if not isinstance(data["params"], list):
            raise AxisConverterError("converter step params must be a list")
        return cls(data["kind"], tuple(data["params"]))


@dataclass(frozen=True, slots=True)
class AxisConverter:
    """A chain of 1 to 4 registry steps with an exact inverse."""

    steps: tuple[ConverterStep, ...]

    def __post_init__(self) -> None:
        if isinstance(self.steps, (str, bytes)) or not hasattr(self.steps, "__iter__"):
            raise AxisConverterError("converter steps must be a sequence")
        steps = tuple(self.steps)
        if not 1 <= len(steps) <= AXIS_CONVERTER_MAX_STEPS:
            raise AxisConverterError(
                f"a converter has 1 to {AXIS_CONVERTER_MAX_STEPS} steps, got {len(steps)}"
            )
        if any(not isinstance(step, ConverterStep) for step in steps):
            raise AxisConverterError("converter steps must be ConverterStep values")
        object.__setattr__(self, "steps", steps)

    def forward(self, values: Any) -> Any:
        """Parent values to secondary values (float64; scalars stay scalars)."""
        return _apply(values, self.steps, inverse=False)

    def inverse(self, values: Any) -> Any:
        """Secondary values to parent values (float64; scalars stay scalars)."""
        return _apply(values, self.steps, inverse=True)

    def map_interval(self, limits: tuple[float, float]) -> tuple[float, float] | None:
        """Secondary range shown over parent ``limits``, in the parent's orientation.

        Returns None when a step is undefined anywhere on the closed interval (the guide is
        then hidden, as natively). Every registry step is strictly monotone on its domain,
        so the image of an interval is the interval of its converted endpoints.
        """
        lo, hi = float(min(limits)), float(max(limits))
        for step in self.steps:
            image = step.map_interval(lo, hi)
            if image is None:
                return None
            lo, hi = image
        ends = self.forward(np.array([float(limits[0]), float(limits[1])], dtype=np.float64))
        return (float(ends[0]), float(ends[1]))

    def valid_intervals(self, limits: tuple[float, float]) -> tuple[tuple[float, float], ...]:
        """Ascending parent sub-intervals of ``limits`` on which every step is defined.

        ARCH-AXES-2 "reciprocal across zero" (native audit AX2-04): a step's singular set
        (``0`` for reciprocal, ``(-inf, 0]`` for log10) is mapped back through the preceding
        steps, which are monotone and invertible on what remains, and cut out. A cut end is
        the singular parent value itself; renderers keep ticks a few pixels away from it.
        """
        lo, hi = float(min(limits)), float(max(limits))
        intervals = [(lo, hi)] if hi > lo else []
        for index, step in enumerate(self.steps):
            prefix = AxisConverter(self.steps[:index]) if index else None
            cut: list[tuple[float, float]] = []
            for a, b in intervals:
                ends = (
                    prefix.forward(np.array([a, b], dtype=np.float64))
                    if prefix is not None
                    else np.array([a, b], dtype=np.float64)
                )
                c_lo, c_hi = float(np.min(ends)), float(np.max(ends))
                singular = step.kind in (ConverterStepKind.RECIPROCAL, ConverterStepKind.LOG10)
                if (
                    not singular
                    or c_lo > 0.0
                    or (step.kind is ConverterStepKind.RECIPROCAL and c_hi < 0.0)
                ):
                    cut.append((a, b))
                    continue
                zero = (
                    float(prefix.inverse(np.array([0.0], dtype=np.float64))[0])
                    if prefix is not None
                    else 0.0
                )
                zero = min(max(zero, a), b)
                # Which parent end maps to the positive side of the current space.
                positive_at_b = float(ends[1]) > float(ends[0])
                if step.kind is ConverterStepKind.LOG10:
                    if c_hi <= 0.0:
                        continue
                    cut.append((zero, b) if positive_at_b else (a, zero))
                else:
                    cut.extend(((a, zero), (zero, b)))
            intervals = [(a, b) for a, b in cut if b > a]
        return tuple(intervals)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": AXIS_CONVERTER_SCHEMA, "steps": [step.to_dict() for step in self.steps]}

    @classmethod
    def from_dict(cls, data: Any) -> AxisConverter:
        if not isinstance(data, dict) or set(data) != {"schema", "steps"}:
            raise AxisConverterError("a converter record needs exactly 'schema' and 'steps'")
        if data["schema"] != AXIS_CONVERTER_SCHEMA:
            raise AxisConverterError(f"unknown converter schema {data['schema']!r}")
        if not isinstance(data["steps"], list):
            raise AxisConverterError("converter steps must be a list")
        return cls(tuple(ConverterStep.from_dict(step) for step in data["steps"]))


def _apply(values: Any, steps: tuple[ConverterStep, ...], *, inverse: bool) -> Any:
    array = np.asarray(values, dtype=np.float64)
    out = np.atleast_1d(array).copy()
    for step in reversed(steps) if inverse else steps:
        out = step.inverse(out) if inverse else step.forward(out)
    return float(out[0]) if array.ndim == 0 else out.reshape(array.shape)
