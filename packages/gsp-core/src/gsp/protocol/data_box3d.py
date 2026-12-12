"""ARCH-3D-1 (GSP-VIEW-020): the DATA box of a View3D.

A ``DataBox3D`` maps DATA coordinates of a View3D into box-world coordinates::

    world_i = (x_i - lo_i) / (hi_i - lo_i) * box_aspect_i

so the box spans ``[0, box_aspect_i]`` on each axis. When a View3D carries a data box, its
camera, orthographic bounds, near/far planes and pan deltas are in box-world units, while
visual positions, guide limits, tick values and query results stay in DATA units. Limits and
aspects are float64; adapters with float32 position storage must keep that precision honest
(see ``data_box3d_float32_offset_ratio``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
import math
from numbers import Real
from typing import Any

Float2 = tuple[float, float]
Float3 = tuple[float, float, float]
Limits3 = tuple[Float2, Float2, Float2]

DATA_BOX3D_CAPABILITY = "view3d.data_box.v1"
DATA_BOX3D_SCHEMA = "gsp.data_box3d.v1"

# Native C1 rule of thumb: keep |offset| / (hi - lo) below about 1e3 for sub-pixel float32
# placement on a 1000 px box. Adapters shift DATA by a per-axis offset above this ratio.
DATA_BOX3D_FLOAT32_MAX_OFFSET_RATIO = 1.0e3


class DataBox3DDiagnosticCode(str, Enum):
    """Structured DataBox3D diagnostic vocabulary."""

    DATA_BOX_INVALID = "view3d_data_box_invalid"
    DATA_BOX_NOT_SUPPORTED = "view3d_data_box_not_supported"
    # DATA positions stored in float32 cannot express this box's offset/span precisely.
    DATA_BOX_PRECISION_INSUFFICIENT = "view3d_data_box_precision_insufficient"
    # A query the adapter cannot answer in DATA units for a data-box view.
    DATA_BOX_QUERY_UNSUPPORTED = "view3d_data_box_query_unsupported"
    # A visual family whose geometry the box cannot map (for example DATA sphere radii under a
    # non-uniform box scale).
    DATA_BOX_VISUAL_UNSUPPORTED = "view3d_data_box_visual_unsupported"


class DataBox3DError(ValueError):
    """A DataBox3D validation failure carrying its diagnostic code."""

    def __init__(self, code: DataBox3DDiagnosticCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class DataBox3D:
    """DATA limits and box-world aspect of a View3D (ARCH-3D-1 section E)."""

    limits: Limits3
    box_aspect: Float3 = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "limits", coerce_limits3("limits", self.limits, _invalid))
        aspect = _coerce_float_tuple("box_aspect", self.box_aspect, 3, _invalid)
        if not all(math.isfinite(value) and value > 0.0 for value in aspect):
            raise _invalid("box_aspect values must be finite and positive")
        object.__setattr__(self, "box_aspect", aspect)
        for (lo, hi), aspect_i in zip(self.limits, aspect):
            span = hi - lo
            if not math.isfinite(span) or not math.isfinite(aspect_i / span):
                raise _invalid("limits span and scale must be finite")
            if aspect_i / span == 0.0:
                raise _invalid("limits span is too large for the box aspect")

    @property
    def spans(self) -> Float3:
        """``hi - lo`` per axis, in DATA units."""
        return (
            self.limits[0][1] - self.limits[0][0],
            self.limits[1][1] - self.limits[1][0],
            self.limits[2][1] - self.limits[2][0],
        )

    @property
    def centre(self) -> Float3:
        """Box centre in DATA units."""
        return (
            0.5 * (self.limits[0][0] + self.limits[0][1]),
            0.5 * (self.limits[1][0] + self.limits[1][1]),
            0.5 * (self.limits[2][0] + self.limits[2][1]),
        )

    def scale(self, axis: int) -> float:
        """d world / d DATA on one axis."""
        lo, hi = self.limits[axis]
        return self.box_aspect[axis] / (hi - lo)

    def data_to_world(self, point: Float3) -> Float3:
        """Map one DATA point into box-world coordinates (float64)."""
        return (
            (point[0] - self.limits[0][0]) * self.scale(0),
            (point[1] - self.limits[1][0]) * self.scale(1),
            (point[2] - self.limits[2][0]) * self.scale(2),
        )

    def world_to_data(self, point: Float3) -> Float3:
        """Map one box-world point back into DATA coordinates (float64)."""
        return (
            self.limits[0][0] + point[0] / self.scale(0),
            self.limits[1][0] + point[1] / self.scale(1),
            self.limits[2][0] + point[2] / self.scale(2),
        )

    def data_vector_to_world(self, vector: Float3) -> Float3:
        """Map a DATA displacement into box-world (linear part only)."""
        return (
            vector[0] * self.scale(0),
            vector[1] * self.scale(1),
            vector[2] * self.scale(2),
        )

    def world_covector_to_data(self, covector: Float3) -> Float3:
        """Pull back a box-world covector (for example the camera forward) into DATA.

        ``dot(world(p) - world(q), f) == dot(p - q, world_covector_to_data(f))``.
        """
        return (
            covector[0] * self.scale(0),
            covector[1] * self.scale(1),
            covector[2] * self.scale(2),
        )

    def to_dict(self) -> dict[str, Any]:
        """Strict JSON-ready form; floats round-trip exactly through ``json``."""
        return {
            "schema": DATA_BOX3D_SCHEMA,
            "limits": [[lo, hi] for lo, hi in self.limits],
            "box_aspect": list(self.box_aspect),
        }

    @classmethod
    def from_dict(cls, payload: object) -> DataBox3D:
        """Parse the strict JSON form, refusing unknown keys and non-numeric values."""
        if not isinstance(payload, dict):
            raise _invalid("DataBox3D payload must be an object")
        expected = {"schema", "limits", "box_aspect"}
        if set(payload) != expected:
            raise _invalid(f"DataBox3D payload keys must be {sorted(expected)}")
        if payload["schema"] != DATA_BOX3D_SCHEMA:
            raise _invalid(f"DataBox3D schema must be {DATA_BOX3D_SCHEMA!r}")
        return cls(limits=payload["limits"], box_aspect=payload["box_aspect"])


def data_box3d_offset_ratio(box: DataBox3D, axis: int) -> float:
    """``max(|lo|, |hi|) / (hi - lo)`` on one axis: how far the range sits from the origin."""
    lo, hi = box.limits[axis]
    return max(abs(lo), abs(hi)) / (hi - lo)


def data_box3d_float32_offset_ratio(box: DataBox3D) -> float:
    """Largest per-axis offset ratio, compared with DATA_BOX3D_FLOAT32_MAX_OFFSET_RATIO."""
    return max(data_box3d_offset_ratio(box, axis) for axis in range(3))


def coerce_limits3(name: str, value: object, error: Any) -> Limits3:
    """Coerce three finite ``(lo, hi)`` pairs with ``lo < hi`` into float64 tuples."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise error(f"{name} must contain three (lo, hi) pairs")
    items = list(value)
    if len(items) != 3:
        raise error(f"{name} must contain three (lo, hi) pairs")
    pairs: list[Float2] = []
    for index, pair in enumerate(items):
        lo, hi = _coerce_float_tuple(f"{name}[{index}]", pair, 2, error)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise error(f"{name}[{index}] values must be finite")
        if not lo < hi:
            raise error(f"{name}[{index}] must satisfy lo < hi (reversed limits are refused)")
        pairs.append((lo, hi))
    return (pairs[0], pairs[1], pairs[2])


def _coerce_float_tuple(name: str, value: object, size: int, error: Any) -> Any:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise error(f"{name} must contain {size} numbers")
    items = list(value)
    if len(items) != size:
        raise error(f"{name} must contain {size} numbers")
    if any(isinstance(item, bool) or not isinstance(item, Real) for item in items):
        raise error(f"{name} values must be real numbers")
    return tuple(float(item) for item in items)


def _invalid(message: str) -> DataBox3DError:
    return DataBox3DError(DataBox3DDiagnosticCode.DATA_BOX_INVALID, message)
