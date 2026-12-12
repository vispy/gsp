"""ARCH-XFORM-1 stage X4: the named coordinate transform registry and projected 2D views.

A ``View2D`` of kind ``VIEW2D_PROJECTED`` carries one ``CoordinateTransform``, a registry
entry applied to DATA after the per-axis scales and before the view's affine fit:

    DATA -(per-axis scale f)-> scaled -(projection, float64)-> projected plane
         -(affine fit: rotation, mirror, tight box)-> plot pixels

Rules (SHARED_FOUNDATIONS F1-F4 and F7; ARCH-POLAR-1 sections A and B; the native contract of
the Datoviz X1-X3 API):

- The registry is closed. Each entry names its kind, its capability id
  (``transform.<kind>.v1``), its parameters with their defaults and validity, an exact
  float64 forward and inverse, its singular points and its seams. There are no
  producer-registered or generated functions. The first and only v1 entry is ``POLAR``.
  Geographic projections, logit and asinh are not entries; a producer that needs them
  sends a static scene (X5, a declared adaptation owned by VisPy2), never a live one.
- Ranges and positions stay in DATA units: the angle range is the view's ``x_range`` in
  radians and the radius range its ``y_range``. Producer arrays are never modified.
- A projected view has a fixed plot box: equal aspect over the tight bounding box of the
  projected region (sector and hole), placed by ``aspect_anchor``. This is the native fit,
  not Matplotlib's square sector padding.
- An attachment's ``interpolation`` says how edges between consecutive vertices follow the
  projection: ``CHORD`` joins projected vertices with straight segments (Matplotlib's
  default); ``DATA`` follows the transform between vertices. On a Cartesian view ``DATA`` is
  accepted and has no effect, because separable monotone scales keep straight edges
  straight, and Matplotlib draws other segments as chords there too.
- A projected view takes no Cartesian axis guide, twin domain, secondary axis or view link
  in v1, and an adapter that lacks ``transform.<kind>.v1`` refuses the scene by name. Its
  guides are a ``PolarAxisGuide`` (ARCH-POLAR-1 P6, ``polar_guides``); without one a projected
  view draws no guide at all, and adapters must not add automatic polar decorations.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .transforms import TransformDiagnosticCode, TransformKind, ViewKind

if TYPE_CHECKING:
    from gsp.scene import Scene

    from .layout import LogicalPixelRect
    from .panels import View2D

TRANSFORM_POLAR_CAPABILITY = "transform.polar.v1"
COORDINATE_TRANSFORM_SCHEMA = "gsp.coordinate_transform.v1"
POLAR_THETA_MAX = 1.0e6
"""Largest accepted ``|theta|`` and ``|theta_offset|``, in radians (native contract)."""
POLE_RELATIVE_RADIUS = 1.0e-12
"""A projected point closer to the pole than this fraction of the drawn radius reads as the pole."""
_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi
_FULL_TURN = _TWO_PI * (1.0 - 1.0e-12)


class Interpolation(str, Enum):
    """How one attachment's edges follow a projection between consecutive vertices."""

    CHORD = "chord"
    DATA = "data"


class CoordTransformDiagnosticCode(str, Enum):
    """Stable ARCH-XFORM-1 codes (validation, then adapter refusals and attachment states)."""

    PARAMS_INVALID = "GSP_TRANSFORM_PARAMS_INVALID"
    RECORD_INVALID = "GSP_TRANSFORM_RECORD_INVALID"
    PROJECTION_INVALID = "GSP_VIEW2D_PROJECTION_INVALID"
    PROJECTED_ASPECT = "GSP_VIEW2D_PROJECTED_ASPECT"
    PROJECTED_GUIDE = "GSP_VIEW2D_PROJECTED_GUIDE"
    POLAR_THETA_SCALE = "GSP_POLAR_THETA_SCALE"
    POLAR_THETA_DOMAIN = "GSP_POLAR_THETA_DOMAIN"
    POLAR_R_REVERSED = "GSP_POLAR_R_REVERSED"
    POLAR_R_ORIGIN = "GSP_POLAR_R_ORIGIN"
    INTERPOLATION_INVALID = "GSP_ATTACH_INTERPOLATION_INVALID"
    # Adapter refusals: the session lacks the entry's capability, or the adapter cannot
    # realize one projected-view field (the message names it).
    TRANSFORM_NOT_SUPPORTED = "GSP_VIEW2D_TRANSFORM_UNSUPPORTED"
    INTERPOLATION_NOT_SUPPORTED = "GSP_ATTACH_INTERPOLATION_UNSUPPORTED"
    PROJECTED_FIELD_UNSUPPORTED = "GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED"
    # Adapter diagnostics for one attachment after a frame: never a whole-frame failure.
    ATTACH_UNSUPPORTED = "GSP_ATTACH_PROJECTED_UNSUPPORTED"
    ATTACH_BUDGET_EXCEEDED = "GSP_ATTACH_TESSELLATION_BUDGET_EXCEEDED"
    ATTACH_DEPTH_LIMITED = "GSP_ATTACH_TESSELLATION_DEPTH_LIMITED"
    ATTACH_ITEMS_HIDDEN = "GSP_ATTACH_PROJECTED_ITEMS_HIDDEN"


class CoordTransformError(ValueError):
    """An ARCH-XFORM-1 validation error; ``code`` is the stable diagnostic code."""

    def __init__(self, code: CoordTransformDiagnosticCode | TransformDiagnosticCode, message: str):
        self.code = code
        super().__init__(f"{code.value}: {message}")


# ---------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TransformParam:
    """One named parameter of a registry entry.

    ``default`` is filled in when the producer omits the parameter. ``None`` marks an optional
    parameter without a constant default (polar ``r_origin`` defaults to the radius-range
    minimum, which depends on the view). ``native_index`` is the slot in the native
    ``DvzCoordTransformDesc.params`` array.
    """

    name: str
    native_index: int
    default: float | None
    meaning: str


@dataclass(frozen=True, slots=True)
class TransformEntry:
    """One closed registry entry (ARCH-XFORM-1 appendix A)."""

    kind: TransformKind
    capability: str
    params: tuple[TransformParam, ...]
    validity: str
    singular_points: str
    seams: str
    constant_curves: str
    gpu_inverse: str

    def param(self, name: str) -> TransformParam:
        for item in self.params:
            if item.name == name:
                return item
        raise KeyError(name)


POLAR_ENTRY = TransformEntry(
    kind=TransformKind.POLAR,
    capability=TRANSFORM_POLAR_CAPABILITY,
    params=(
        TransformParam("theta_offset", 0, 0.0, "radians, counter-clockwise from +x"),
        TransformParam("theta_direction", 1, 1.0, "+1 counter-clockwise, -1 clockwise"),
        TransformParam("r_origin", 2, None, "DATA radius at the pole; default: range minimum"),
    ),
    validity="|theta| <= 1e6 rad; rho = f_r(r) - f_r(r_origin) >= 0, else the point is hidden",
    singular_points="the pole (rho < 1e-12 rho_max) reads as (theta_min, r_origin)",
    seams="none on input (theta is never wrapped); read-out reports theta in "
    "[theta_min, theta_min + 2 pi)",
    constant_curves="rays (constant theta) are straight; rings (constant r) are circles",
    gpu_inverse="float32 image inverse, within 0.5 texel for rho >= 1e-3 rho_max (native)",
)

TRANSFORM_REGISTRY: Mapping[TransformKind, TransformEntry] = MappingProxyType(
    {TransformKind.POLAR: POLAR_ENTRY}
)
"""The closed v1 registry. Affine kinds are visual-local transforms, not projections."""


def transform_entry(kind: TransformKind | str) -> TransformEntry:
    """The registry entry of a projection kind, or a ``GSP_TRANSFORM_UNSUPPORTED_KIND`` error."""
    try:
        resolved = kind if isinstance(kind, TransformKind) else TransformKind(kind)
    except ValueError:
        raise CoordTransformError(
            TransformDiagnosticCode.TRANSFORM_UNSUPPORTED_KIND,
            f"unknown coordinate transform kind {kind!r}",
        ) from None
    entry = TRANSFORM_REGISTRY.get(resolved)
    if entry is None:
        raise CoordTransformError(
            TransformDiagnosticCode.TRANSFORM_UNSUPPORTED_KIND,
            f"{resolved.value} is not a projection registry entry",
        )
    return entry


def _real_param(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PARAMS_INVALID, f"parameter {name!r} must be a real number"
        )
    out = float(value)
    if not math.isfinite(out):
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PARAMS_INVALID, f"parameter {name!r} must be finite"
        )
    return out


def _validate_polar_params(params: dict[str, float]) -> None:
    if abs(params["theta_offset"]) > POLAR_THETA_MAX:
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PARAMS_INVALID, "polar theta_offset must stay within 1e6"
        )
    if params["theta_direction"] not in (1.0, -1.0):
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PARAMS_INVALID, "polar theta_direction must be +1 or -1"
        )


_PARAM_VALIDATORS = {TransformKind.POLAR: _validate_polar_params}


@dataclass(frozen=True, slots=True, eq=False)
class CoordinateTransform:
    """A projection of one View2D: a registry ``kind`` and its validated parameters.

    ``params`` is strict: unknown names, booleans, non-numbers and non-finite values are
    refused, and the entry's own rules apply (polar ``theta_direction`` is +1 or -1). The
    stored mapping is canonical and read-only: defaults are filled in, so two records that
    mean the same transform are equal.
    """

    kind: TransformKind
    params: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        entry = transform_entry(self.kind)
        object.__setattr__(self, "kind", entry.kind)
        if not isinstance(self.params, Mapping):
            raise CoordTransformError(
                CoordTransformDiagnosticCode.PARAMS_INVALID, "params must be a mapping"
            )
        known = {item.name for item in entry.params}
        for name in self.params:
            if not isinstance(name, str) or name not in known:
                raise CoordTransformError(
                    CoordTransformDiagnosticCode.PARAMS_INVALID,
                    f"{entry.kind.value} has no parameter {name!r} (known: {sorted(known)})",
                )
        canonical: dict[str, float] = {}
        for item in entry.params:
            if item.name in self.params:
                canonical[item.name] = _real_param(item.name, self.params[item.name])
            elif item.default is not None:
                canonical[item.name] = item.default
        _PARAM_VALIDATORS[entry.kind](canonical)
        object.__setattr__(self, "params", MappingProxyType(canonical))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoordinateTransform):
            return NotImplemented
        return self.kind is other.kind and dict(self.params) == dict(other.params)

    def __hash__(self) -> int:
        return hash((self.kind, tuple(sorted(self.params.items()))))

    def __repr__(self) -> str:
        return f"CoordinateTransform({self.kind.value}, {dict(self.params)!r})"

    @classmethod
    def polar(
        cls,
        *,
        theta_offset: float = 0.0,
        theta_direction: float = 1.0,
        r_origin: float | None = None,
    ) -> CoordinateTransform:
        params: dict[str, float] = {
            "theta_offset": theta_offset,
            "theta_direction": theta_direction,
        }
        if r_origin is not None:
            params["r_origin"] = r_origin
        return cls(TransformKind.POLAR, params)

    @property
    def entry(self) -> TransformEntry:
        return TRANSFORM_REGISTRY[self.kind]

    @property
    def capability(self) -> str:
        """Capability id an adapter must advertise to realize this projection."""
        return self.entry.capability

    def param(self, name: str) -> float | None:
        """A parameter value, or None for an omitted optional parameter."""
        self.entry.param(name)
        return self.params.get(name)

    def native_params(self) -> tuple[float, ...]:
        """The eight native ``DvzCoordTransformDesc.params`` slots (NaN: derived ``r_origin``)."""
        slots = [0.0] * 8
        for item in self.entry.params:
            value = self.params.get(item.name)
            slots[item.native_index] = math.nan if value is None else value
        return tuple(slots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": COORDINATE_TRANSFORM_SCHEMA,
            "kind": self.kind.value,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Any) -> CoordinateTransform:
        keys = {"schema", "kind", "params"}
        if not isinstance(data, dict) or set(data) != keys:
            raise CoordTransformError(
                CoordTransformDiagnosticCode.RECORD_INVALID,
                f"a coordinate transform record needs exactly {sorted(keys)}",
            )
        if data["schema"] != COORDINATE_TRANSFORM_SCHEMA:
            raise CoordTransformError(
                CoordTransformDiagnosticCode.RECORD_INVALID, f"unknown schema {data['schema']!r}"
            )
        if not isinstance(data["kind"], str):
            raise CoordTransformError(
                CoordTransformDiagnosticCode.RECORD_INVALID, "kind must be a string"
            )
        if not isinstance(data["params"], dict):
            raise CoordTransformError(
                CoordTransformDiagnosticCode.RECORD_INVALID, "params must be an object"
            )
        return cls(transform_entry(data["kind"]).kind, dict(data["params"]))


def interpolation_value(value: Interpolation | str) -> Interpolation:
    """Coerce an interpolation policy, or raise ``GSP_ATTACH_INTERPOLATION_INVALID``."""
    if isinstance(value, Interpolation):
        return value
    if isinstance(value, str):
        try:
            return Interpolation(value)
        except ValueError:
            pass
    raise CoordTransformError(
        CoordTransformDiagnosticCode.INTERPOLATION_INVALID,
        f"interpolation must be one of {[item.value for item in Interpolation]}, not {value!r}",
    )


# ---------------------------------------------------------------------------------------------
# Registry math (float64): the projection alone, on scaled values
# ---------------------------------------------------------------------------------------------


def polar_forward(theta: Any, rho: Any) -> np.ndarray:
    """POLAR entry: ``(theta, rho) -> (rho cos theta, rho sin theta)``; ``rho < 0`` maps to NaN.

    ``rho`` is the scaled radius minus the scaled ``r_origin``. ``|theta| > 1e6`` and
    non-finite input map to NaN. Returns an ``(N, 2)`` float64 array.
    """
    t = np.atleast_1d(np.asarray(theta, dtype=np.float64))
    p = np.atleast_1d(np.asarray(rho, dtype=np.float64))
    t, p = np.broadcast_arrays(t, p)
    out = np.full((t.shape[0], 2), np.nan, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(p) & (np.abs(t) <= POLAR_THETA_MAX) & (p >= 0.0)
    out[ok, 0] = p[ok] * np.cos(t[ok])
    out[ok, 1] = p[ok] * np.sin(t[ok])
    return out


def polar_inverse(u: Any, v: Any, *, theta_min: float, pole_rho: float = 0.0) -> np.ndarray:
    """Inverse of ``polar_forward``: ``(theta, rho)`` with theta in ``[theta_min, theta_min + 2pi)``.

    Points with ``rho <= pole_rho`` read as the pole ``(theta_min, 0)``. Returns ``(N, 2)``.
    """
    a = np.atleast_1d(np.asarray(u, dtype=np.float64))
    b = np.atleast_1d(np.asarray(v, dtype=np.float64))
    a, b = np.broadcast_arrays(a, b)
    rho = np.hypot(a, b)
    theta = np.arctan2(b, a)
    d = np.mod(theta - theta_min, _TWO_PI)
    d = np.where(d >= _TWO_PI, d - _TWO_PI, d)
    theta = theta_min + d
    pole = rho <= pole_rho
    theta = np.where(pole, theta_min, theta)
    rho = np.where(pole, 0.0, rho)
    out = np.stack([theta, rho], axis=1)
    out[~np.isfinite(rho)] = np.nan
    return out


# ---------------------------------------------------------------------------------------------
# View math (float64): the full chain of a projected View2D
# ---------------------------------------------------------------------------------------------


def _require_projected(view: View2D) -> CoordinateTransform:
    projection = getattr(view, "projection", None)
    if view.kind is not ViewKind.VIEW2D_PROJECTED or not isinstance(
        projection, CoordinateTransform
    ):
        raise ValueError("a VIEW2D_PROJECTED View2D with a projection is required")
    return projection


def projected_r_origin(view: View2D) -> float:
    """The DATA radius at the pole: ``r_origin`` when given, else the radius-range minimum."""
    projection = _require_projected(view)
    origin = projection.params.get("r_origin")
    return float(min(view.y_range)) if origin is None else float(origin)


def _rho0(view: View2D) -> float:
    return float(view.y_scale.forward(projected_r_origin(view)))


def _rho_range(view: View2D) -> tuple[float, float]:
    """Drawn radii ``(rho_inner, rho_outer)``: the hole radius and the spine radius."""
    scaled = view.y_scale.forward(np.array(view.y_range, dtype=np.float64))
    rho0 = _rho0(view)
    return max(0.0, float(np.min(scaled)) - rho0), float(np.max(scaled)) - rho0


def _rotation(view: View2D) -> tuple[float, float, float]:
    projection = _require_projected(view)
    offset = projection.params["theta_offset"]
    return math.cos(offset), math.sin(offset), projection.params["theta_direction"]


def view_project(view: View2D, positions: Any) -> np.ndarray:
    """DATA ``(theta, r)`` positions to the rotated projected plane of a view, in float64.

    The plane is where the plot box is fitted: ``theta_offset`` and ``theta_direction`` are
    applied (Matplotlib ``transShift`` and ``transProjection``). Hidden points are NaN. The
    input array is not modified.
    """
    array = np.asarray(positions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("positions must have shape (N, 2) or (N, 3)")
    rho = np.asarray(view.y_scale.forward(array[:, 1]), dtype=np.float64) - _rho0(view)
    plane = polar_forward(array[:, 0], rho)
    c, s, direction = _rotation(view)
    u, v = plane[:, 0], direction * plane[:, 1]
    return np.stack([c * u - s * v, s * u + c * v], axis=1)


def view_unproject(view: View2D, plane: Any) -> np.ndarray:
    """Exact inverse of ``view_project``: rotated-plane points to DATA ``(theta, r)``.

    Theta is reported in ``[theta_min, theta_min + 2 pi)`` of the angle range; the pole
    (``rho < 1e-12 rho_max``) reads as ``(theta_min, r_origin)``.
    """
    array = np.asarray(plane, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("plane points must have shape (N, 2)")
    c, s, direction = _rotation(view)
    x, y = array[:, 0], array[:, 1]
    u, v = c * x + s * y, direction * (-s * x + c * y)
    theta_min = float(min(view.x_range))
    _, rho_max = _rho_range(view)
    polar = polar_inverse(u, v, theta_min=theta_min, pole_rho=POLE_RELATIVE_RADIUS * rho_max)
    r = view.y_scale.inverse(polar[:, 1] + _rho0(view))
    return np.stack([polar[:, 0], np.asarray(r, dtype=np.float64)], axis=1)


def projected_box(view: View2D) -> tuple[float, float, float, float]:
    """Tight bounding box ``(xmin, xmax, ymin, ymax)`` of the drawn region in the rotated plane.

    The region is the angle range between the hole radius and the spine radius. Extremes
    are the sector corners and the outer-arc points where the rotated angle crosses an axis
    (the native ``_coord_projection_extreme_points`` rule).
    """
    _require_projected(view)
    ta, tb = float(min(view.x_range)), float(max(view.x_range))
    rho_a, rho_b = _rho_range(view)
    c, s, direction = _rotation(view)
    full = tb - ta >= _FULL_TURN
    points: list[tuple[float, float]] = []
    if not full:
        for theta in (ta, tb):
            for rho in (rho_a, rho_b):
                points.append((rho * math.cos(theta), rho * math.sin(theta)))
    offset = _require_projected(view).params["theta_offset"]
    phi_a, phi_b = sorted((offset + direction * ta, offset + direction * tb))
    if full:
        phi_b = phi_a + _TWO_PI
    k = math.ceil(phi_a / _HALF_PI)
    while k * _HALF_PI <= phi_b:
        theta = (k * _HALF_PI - offset) * direction
        points.append((rho_b * math.cos(theta), rho_b * math.sin(theta)))
        k += 1
    xs, ys = [], []
    for u, v in points:
        v *= direction
        xs.append(c * u - s * v)
        ys.append(s * u + c * v)
    return min(xs), max(xs), min(ys), max(ys)


def projected_box_ratio(view: View2D) -> float:
    """Height/width ratio of a projected view's plot box (equal aspect, tight box)."""
    x0, x1, y0, y1 = projected_box(view)
    return (y1 - y0) / (x1 - x0)


def projected_region_contains(view: View2D, positions: Any) -> np.ndarray:
    """Whether DATA ``(theta, r)`` points lie in the drawn region (angle range, hole, spine)."""
    array = np.asarray(positions, dtype=np.float64)
    theta = array[:, 0]
    rho = np.asarray(view.y_scale.forward(array[:, 1]), dtype=np.float64) - _rho0(view)
    rho_a, rho_b = _rho_range(view)
    ta, tb = float(min(view.x_range)), float(max(view.x_range))
    in_angle = (
        np.ones(theta.shape, dtype=bool)
        if tb - ta >= _FULL_TURN
        else ((theta >= ta) & (theta <= tb))
    )
    return np.isfinite(rho) & (rho >= rho_a) & (rho <= rho_b) & in_angle


def plane_to_plot_px(view: View2D, plot: LogicalPixelRect, plane: Any) -> np.ndarray:
    """Rotated-plane points to logical pixels (top-left origin) of a fitted plot rectangle."""
    x0, x1, y0, y1 = projected_box(view)
    array = np.asarray(plane, dtype=np.float64)
    px = plot.x + (array[:, 0] - x0) / (x1 - x0) * plot.width
    py = plot.y + (y1 - array[:, 1]) / (y1 - y0) * plot.height
    return np.stack([px, py], axis=1)


def plot_px_to_plane(view: View2D, plot: LogicalPixelRect, pixels: Any) -> np.ndarray:
    """Inverse of ``plane_to_plot_px``."""
    x0, x1, y0, y1 = projected_box(view)
    array = np.asarray(pixels, dtype=np.float64)
    x = x0 + (array[:, 0] - plot.x) / plot.width * (x1 - x0)
    y = y1 - (array[:, 1] - plot.y) / plot.height * (y1 - y0)
    return np.stack([x, y], axis=1)


def projected_readout(view: View2D, plot: LogicalPixelRect, panel_xy: Any) -> np.ndarray:
    """Exact float64 read-out (SHARED_FOUNDATIONS F2): plot pixels to DATA ``(theta, r)``.

    No tessellation is involved: a pixel on a CHORD segment reads as its own exact
    ``(theta, r)``, as in Matplotlib.
    """
    return view_unproject(view, plot_px_to_plane(view, plot, panel_xy))


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------


def validate_view2d_projection(view: View2D) -> None:
    """Validate a View2D's ``kind`` and ``projection`` pair and the projected-view rules."""
    projection = getattr(view, "projection", None)
    if view.kind is ViewKind.VIEW2D_LINEAR:
        if projection is not None:
            raise CoordTransformError(
                CoordTransformDiagnosticCode.PROJECTION_INVALID,
                "a VIEW2D_LINEAR view takes no projection; use VIEW2D_PROJECTED",
            )
        return
    if view.kind is not ViewKind.VIEW2D_PROJECTED:
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PROJECTION_INVALID,
            f"a View2D is VIEW2D_LINEAR or VIEW2D_PROJECTED, not {view.kind.value}",
        )
    if not isinstance(projection, CoordinateTransform):
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PROJECTION_INVALID,
            "a VIEW2D_PROJECTED view needs a CoordinateTransform projection",
        )
    from .panels import AspectAdjustable, AspectPolicy

    if (
        view.aspect_policy is not AspectPolicy.EQUAL
        or view.aspect_adjustable is not AspectAdjustable.BOX
        or view.data_aspect != 1.0
        or view.box_aspect is not None
    ):
        raise CoordTransformError(
            CoordTransformDiagnosticCode.PROJECTED_ASPECT,
            "a projected view has equal aspect over its projected box: aspect_policy=EQUAL, "
            "aspect_adjustable=BOX, data_aspect=1 and no box_aspect",
        )
    if projection.kind is TransformKind.POLAR:
        _validate_polar_view(view, projection)


def _validate_polar_view(view: View2D, projection: CoordinateTransform) -> None:
    if not view.x_scale.is_linear:
        raise CoordTransformError(
            CoordTransformDiagnosticCode.POLAR_THETA_SCALE, "a polar angle scale must be linear"
        )
    t0, t1 = view.x_range
    if not t1 > t0:
        raise CoordTransformError(
            CoordTransformDiagnosticCode.POLAR_THETA_DOMAIN,
            "a polar angle range must be increasing (reversed angles are not accepted in v1)",
        )
    if max(abs(t0), abs(t1)) > POLAR_THETA_MAX:
        raise CoordTransformError(
            CoordTransformDiagnosticCode.POLAR_THETA_DOMAIN,
            "a polar angle range must stay within 1e6 radians",
        )
    r0, r1 = view.y_range
    if not r1 > r0:
        raise CoordTransformError(
            CoordTransformDiagnosticCode.POLAR_R_REVERSED,
            "a polar radius range must be increasing (reversed radii are not accepted in v1)",
        )
    origin = projection.params.get("r_origin")
    if origin is not None:
        if not view.y_scale.accepts_limit(origin):
            raise CoordTransformError(
                CoordTransformDiagnosticCode.POLAR_R_ORIGIN,
                f"r_origin {origin!r} is outside the {view.y_scale.kind.value} radius scale",
            )
        rho0 = float(view.y_scale.forward(origin))
        top = float(view.y_scale.forward(r1))
        if not (math.isfinite(rho0) and math.isfinite(top) and top > rho0):
            raise CoordTransformError(
                CoordTransformDiagnosticCode.POLAR_R_ORIGIN,
                f"r_origin {origin!r} must lie below the radius-range maximum {r1!r}",
            )


def validate_scene_xform(scene: Scene) -> None:
    """Scene rules of projected views and attachment interpolation (atomic: nothing is built)."""
    from .panels import View2D

    views2d = {view.id: view for view in scene.views2d}
    projected = {view.id for view in scene.views2d if view.kind is ViewKind.VIEW2D_PROJECTED}
    for guide in scene.axis_guides:
        if guide.view_id in projected:
            kind = "secondary axis" if getattr(guide, "converter", None) is not None else "axis"
            raise CoordTransformError(
                CoordTransformDiagnosticCode.PROJECTED_GUIDE,
                f"{kind} guide {guide.id!r} targets projected view {guide.view_id!r}; a projected "
                "view takes no Cartesian axis guide; its guides are a PolarAxisGuide",
            )
    visuals = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if attachment.interpolation is Interpolation.CHORD:
            continue
        owner = f"attachment of visual {attachment.visual_id!r}"
        view = views2d.get(attachment.view_id) if attachment.view_id is not None else None
        if not isinstance(view, View2D):
            raise CoordTransformError(
                CoordTransformDiagnosticCode.INTERPOLATION_INVALID,
                f"{owner}: DATA interpolation needs a View2D attachment",
            )
        space = getattr(visuals.get(attachment.visual_id), "coordinate_space", None)
        if getattr(space, "value", space) != "data":
            raise CoordTransformError(
                CoordTransformDiagnosticCode.INTERPOLATION_INVALID,
                f"{owner}: DATA interpolation needs a DATA visual",
            )


def scene_uses_projection(scene: Scene) -> bool:
    return any(view.kind is ViewKind.VIEW2D_PROJECTED for view in scene.views2d)


def xform_required_capabilities(scene: Scene) -> tuple[str, ...]:
    """Capability ids a scene needs (F7): one ``transform.<kind>.v1`` per projection kind used."""
    needed = {
        view.projection.capability
        for view in scene.views2d
        if view.kind is ViewKind.VIEW2D_PROJECTED and view.projection is not None
    }
    return tuple(sorted(needed))


def negotiate_xform_capabilities(scene: Scene, advertised: Iterable[str]) -> tuple[str, ...]:
    """Named refusals for every projection capability the scene needs and the adapter lacks."""
    have = set(advertised)
    code = CoordTransformDiagnosticCode.TRANSFORM_NOT_SUPPORTED.value
    return tuple(
        f"{code}: backend lacks {cap}"
        for cap in xform_required_capabilities(scene)
        if cap not in have
    )


def attachment_interpolation(scene: Scene, visual_id: str) -> Interpolation:
    """The interpolation policy of one visual's attachment (CHORD when absent)."""
    for attachment in scene.attachments:
        if attachment.visual_id == visual_id:
            return attachment.interpolation
    return Interpolation.CHORD
