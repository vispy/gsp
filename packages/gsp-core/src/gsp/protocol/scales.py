"""GSP-SCENE-029 per-axis View2D scales (contract C-SCALE).

A scale is a separable, strictly monotone function ``f`` applied per axis to DATA
coordinates before the View2D affine mapping:

    data -(f per axis)-> scaled -(affine from the scaled view range)-> plot pixels

View ranges, tick values and visual positions stay in DATA units; producers never send
pre-transformed data. Navigation pans and zooms in scaled space, so zooming a log axis
is multiplicative in data, as in Matplotlib.

The reference functions below are Matplotlib 3.11 ``LogTransform`` and
``SymmetricalLogTransform`` exactly (log base ``base``; nonpositive ``clip`` maps
``x <= 0`` to -1000). Adapters may evaluate ``f`` in another log base when their affine
stage absorbs the constant factor; the clip sentinel then scales too (for log10,
``-1000 * log10(base)``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

VIEW2D_SCALE_LOG_CAPABILITY = "view2d.scale.log.v1"
VIEW2D_SCALE_SYMLOG_CAPABILITY = "view2d.scale.symlog.v1"

LOG_CLIP_SENTINEL = -1000.0
"""Scaled value of ``x <= 0`` on a clipping log axis, in log-``base`` units."""


class AxisScaleKind(str, Enum):
    """Per-axis scale function."""

    LINEAR = "linear"
    LOG = "log"
    SYMLOG = "symlog"


class LogNonpositive(str, Enum):
    """How a log axis treats ``x <= 0`` (Matplotlib ``nonpositive``)."""

    CLIP = "clip"
    MASK = "mask"


_DEFAULT_BASE = 10.0
_DEFAULT_LINTHRESH = 2.0
_DEFAULT_LINSCALE = 1.0


@dataclass(frozen=True, slots=True)
class AxisScale:
    """One axis scale; fields that do not apply to ``kind`` keep their defaults.

    Keeping unused fields at their defaults makes equality semantic, which view links
    rely on (linked dimensions must share one scale).
    """

    kind: AxisScaleKind = AxisScaleKind.LINEAR
    base: float = _DEFAULT_BASE
    linthresh: float = _DEFAULT_LINTHRESH
    linscale: float = _DEFAULT_LINSCALE
    nonpositive: LogNonpositive = LogNonpositive.CLIP

    def __post_init__(self) -> None:
        for name, enum in (("kind", AxisScaleKind), ("nonpositive", LogNonpositive)):
            value = getattr(self, name)
            if not isinstance(value, enum):
                try:
                    object.__setattr__(self, name, enum(value))
                except ValueError as exc:
                    raise ValueError(f"AxisScale {name} {value!r} is unknown") from exc
        for name in ("base", "linthresh", "linscale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"AxisScale {name} must be a real number")
            if not math.isfinite(value):
                raise ValueError(f"AxisScale {name} must be finite")
            object.__setattr__(self, name, float(value))
        if self.base <= 1.0:
            raise ValueError("AxisScale base must be greater than 1")
        if self.linthresh <= 0.0 or self.linscale <= 0.0:
            raise ValueError("AxisScale linthresh and linscale must be positive")
        unused = {
            AxisScaleKind.LINEAR: ("base", "linthresh", "linscale", "nonpositive"),
            AxisScaleKind.LOG: ("linthresh", "linscale"),
            AxisScaleKind.SYMLOG: ("nonpositive",),
        }[self.kind]
        defaults = {
            "base": _DEFAULT_BASE,
            "linthresh": _DEFAULT_LINTHRESH,
            "linscale": _DEFAULT_LINSCALE,
            "nonpositive": LogNonpositive.CLIP,
        }
        for name in unused:
            if getattr(self, name) != defaults[name]:
                raise ValueError(f"AxisScale {name} does not apply to {self.kind.value} scales")

    @classmethod
    def log(
        cls, base: float = _DEFAULT_BASE, nonpositive: LogNonpositive | str = "clip"
    ) -> AxisScale:
        """A log scale (Matplotlib ``LogScale``)."""
        return cls(AxisScaleKind.LOG, base=base, nonpositive=LogNonpositive(nonpositive))

    @classmethod
    def symlog(
        cls,
        base: float = _DEFAULT_BASE,
        linthresh: float = _DEFAULT_LINTHRESH,
        linscale: float = _DEFAULT_LINSCALE,
    ) -> AxisScale:
        """A symmetric log scale (Matplotlib ``SymmetricalLogScale``)."""
        return cls(AxisScaleKind.SYMLOG, base=base, linthresh=linthresh, linscale=linscale)

    @property
    def is_linear(self) -> bool:
        return self.kind is AxisScaleKind.LINEAR

    @property
    def capability(self) -> str | None:
        """Capability id an adapter must advertise to realize this scale."""
        return {
            AxisScaleKind.LINEAR: None,
            AxisScaleKind.LOG: VIEW2D_SCALE_LOG_CAPABILITY,
            AxisScaleKind.SYMLOG: VIEW2D_SCALE_SYMLOG_CAPABILITY,
        }[self.kind]

    def forward(self, values: Any) -> Any:
        """Map DATA values to scaled values (float64; scalars stay scalars)."""
        return _apply(values, self._forward)

    def inverse(self, values: Any) -> Any:
        """Map scaled values back to DATA values (float64; scalars stay scalars)."""
        return _apply(values, self._inverse)

    def _forward(self, a: np.ndarray) -> np.ndarray:
        if self.kind is AxisScaleKind.LINEAR:
            return a.copy()
        if self.kind is AxisScaleKind.LOG:
            with np.errstate(divide="ignore", invalid="ignore"):
                out = _log(a, self.base)
            out[a <= 0] = LOG_CLIP_SENTINEL if self.nonpositive is LogNonpositive.CLIP else np.nan
            return out
        adj, log_base, thresh = self._symlog_constants()
        abs_a = np.abs(a)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.sign(a) * thresh * (adj + np.log(abs_a / thresh) / log_base)
        inside = abs_a <= thresh
        out[inside] = a[inside] * adj
        return out

    def _inverse(self, a: np.ndarray) -> np.ndarray:
        if self.kind is AxisScaleKind.LINEAR:
            return a.copy()
        if self.kind is AxisScaleKind.LOG:
            return np.asarray(np.power(self.base, a))
        adj, _, thresh = self._symlog_constants()
        abs_a = np.abs(a)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = np.sign(a) * thresh * np.power(self.base, abs_a / thresh - adj)
        inside = abs_a <= thresh * adj
        out[inside] = a[inside] / adj
        return out

    def _symlog_constants(self) -> tuple[float, float, float]:
        return self.linscale / (1.0 - 1.0 / self.base), math.log(self.base), self.linthresh

    def accepts_limit(self, value: float) -> bool:
        """Whether a View2D range endpoint is in this scale's domain."""
        return self.kind is not AxisScaleKind.LOG or value > 0.0


LINEAR_SCALE = AxisScale()


def _log(a: np.ndarray, base: float) -> np.ndarray:
    exact = {math.e: np.log, 2.0: np.log2, 10.0: np.log10}.get(base)
    return exact(a) if exact is not None else np.log(a) / math.log(base)


def _apply(values: Any, function: Any) -> Any:
    array = np.asarray(values, dtype=np.float64)
    out = function(np.atleast_1d(array))
    return float(out[0]) if array.ndim == 0 else out.reshape(array.shape)
