"""ARCH-POLAR-1 stage P6: polar axis guides on projected polar views (ADR-0045, GSP-SCENE-059).

A ``PolarAxisGuide`` draws the guides of one polar ``VIEW2D_PROJECTED`` view: the spine (outer
circle, sector edges and arc, inner circle when ``r_origin`` is below the radius minimum), angle
labels outside the spine, radius labels along one ray, and the grid (rays at the angle ticks,
rings at the radius ticks). It replaces the Cartesian axis guides, which a projected view never
takes. A projected view without a ``PolarAxisGuide`` draws no guide at all: adapters must not add
automatic polar decorations.

Rules (ARCH-POLAR-1 sections C, G and K; the native ``DvzPolarAxes`` contract):

- Ticks and ranges stay in DATA units: angle ticks in radians of the angle range, radius ticks
  in radius units. Angle ticks are ``auto-linear-nice-v0`` (Matplotlib ``ThetaLocator``: every
  45 degrees from the angle minimum on a full circle, the 2D nice-step generator in degrees on a
  sector, thinned until the labels fit), ``explicit`` (with optional labels) or ``none``.
  Radius ticks follow the radius scale: ``auto-linear-nice-v0`` on a linear radius,
  ``auto-log-v1`` on a log radius, ``auto-symlog-v1`` on a symlog radius, or ``explicit`` /
  ``none`` on any. Angle labels are formatted in degrees (Matplotlib ``ThetaFormatter``).
  Minor ticks and tick marks are not part of v1 (Matplotlib draws no polar tick marks).
- ``rlabel_position_rad`` is the angle, in the angle range's units, of the ray carrying the
  radius labels (Matplotlib default 22.5 degrees). On a sector the radius labels sit outside the
  start edge instead, as in Matplotlib and the native guide.
- The style is an ``AxisGuideStyle`` restricted to the fields a polar guide draws: tick label
  size and padding, grid width, colour and dash (GPU dash, logical pixels), spine width and
  colour. Any other field is refused by name rather than ignored.
- Labels are measured with the drawing font and reserve bands on the four sides of the plot box,
  which keeps an equal aspect over the tight box of the projected sector (the native fit, not
  Matplotlib's square sector padding). ``resolve_polar_guide_layout`` is the reference solver.
- The guide needs ``guide.polar.v1`` and its view needs ``transform.polar.v1``; an adapter that
  lacks either refuses the scene by name. Guides are non-queryable; a query on a projected view
  reports the exact float64 ``(theta, r)`` of the queried pixel with inverse status ``EXACT``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from .coord_transforms import (
    POLAR_THETA_MAX,
    _rho0,
    _rho_range,
    plane_to_plot_px,
    projected_box,
    view_project,
)
from .dashes import StrokeDash
from .guides import AxisDimension, AxisGuideStyle, TickSpec, TickSpecKind
from .ids import validate_id
from .scales import AxisScaleKind
from .ticks import log_tick_space, resolve_ticks
from .transforms import TransformKind, ViewKind

if TYPE_CHECKING:
    from gsp.scene import Scene

    from .layout import LogicalPixelRect
    from .panels import View2D

GUIDE_POLAR_CAPABILITY = "guide.polar.v1"
POLAR_AXIS_GUIDE_SCHEMA = "gsp.polar_axis_guide.v1"
DEFAULT_RLABEL_POSITION_RAD = math.radians(22.5)
# Native DvzPolarAxes limits: at most 64 ticks per dimension, target counts in [2, 64].
POLAR_MAX_TICKS = 64
POLAR_TARGET_COUNT_RANGE = (2, POLAR_MAX_TICKS)
# Native reserve solver: at most six layouts, converged within half a logical pixel.
POLAR_RESERVE_ITERATIONS = 6
POLAR_RESERVE_TOL_PX = 0.5
POLAR_THETA_TICK_KINDS = (
    TickSpecKind.AUTO_LINEAR_NICE_V0,
    TickSpecKind.EXPLICIT,
    TickSpecKind.NONE,
)
POLAR_R_TICK_KINDS = (
    TickSpecKind.AUTO_LINEAR_NICE_V0,
    TickSpecKind.AUTO_LOG_V1,
    TickSpecKind.AUTO_SYMLOG_V1,
    TickSpecKind.EXPLICIT,
    TickSpecKind.NONE,
)
# AxisGuideStyle fields a polar guide draws; every other field must keep its default.
POLAR_STYLE_FIELDS = (
    "tick_label_font_size_px",
    "tick_label_padding_px",
    "grid_width_px",
    "grid_dash",
    "grid_rgba",
    "spine_width_px",
    "spine_rgba",
)

_TWO_PI = 2.0 * math.pi
_FULL_TURN = _TWO_PI * (1.0 - 1.0e-12)
_DEG = 180.0 / math.pi


class PolarGuideDiagnosticCode(str, Enum):
    """Stable diagnostics of polar axis guides (ADR-0045)."""

    GUIDE_VIEW = "GSP_POLAR_GUIDE_VIEW"
    RECORD_INVALID = "GSP_POLAR_GUIDE_RECORD_INVALID"
    TICKS_INVALID = "GSP_POLAR_GUIDE_TICKS_INVALID"
    STYLE_UNSUPPORTED = "GSP_POLAR_GUIDE_STYLE_UNSUPPORTED"
    DUPLICATE = "GSP_POLAR_GUIDE_DUPLICATE"
    # Adapter-side codes.
    NOT_SUPPORTED = "GSP_POLAR_GUIDE_UNSUPPORTED"
    TEXT_ESTIMATED = "GSP_POLAR_GUIDE_TEXT_ESTIMATED"
    QUERY_UNSUPPORTED = "GSP_POLAR_QUERY_UNSUPPORTED"


class PolarGuideError(ValueError):
    """A polar guide record or scene rule violation, with its stable code."""

    def __init__(self, code: PolarGuideDiagnosticCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code


def _record(message: str) -> PolarGuideError:
    return PolarGuideError(PolarGuideDiagnosticCode.RECORD_INVALID, message)


def _ticks(message: str) -> PolarGuideError:
    return PolarGuideError(PolarGuideDiagnosticCode.TICKS_INVALID, message)


# ---------------------------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolarAxisGuide:
    """The guides of one polar projected view: spine, angle/radius labels and grid."""

    id: str
    view_id: str
    theta_ticks: TickSpec = field(default_factory=TickSpec)
    r_ticks: TickSpec = field(default_factory=TickSpec)
    rlabel_position_rad: float = DEFAULT_RLABEL_POSITION_RAD
    theta_grid_visible: bool = True
    r_grid_visible: bool = True
    style: AxisGuideStyle = field(default_factory=AxisGuideStyle)

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.view_id)
        for name, allowed in (
            ("theta_ticks", POLAR_THETA_TICK_KINDS),
            ("r_ticks", POLAR_R_TICK_KINDS),
        ):
            _validate_polar_ticks(name, getattr(self, name), allowed)
        rlabel = self.rlabel_position_rad
        if isinstance(rlabel, bool) or not isinstance(rlabel, (int, float)):
            raise _record("rlabel_position_rad must be a real number")
        if not math.isfinite(rlabel) or abs(rlabel) > POLAR_THETA_MAX:
            raise _record("rlabel_position_rad must be finite and within 1e6 radians")
        object.__setattr__(self, "rlabel_position_rad", float(rlabel))
        for name in ("theta_grid_visible", "r_grid_visible"):
            if not isinstance(getattr(self, name), bool):
                raise _record(f"{name} must be a bool")
        if not isinstance(self.style, AxisGuideStyle):
            raise _record("style must be an AxisGuideStyle")
        _validate_polar_style(self.style)

    def to_dict(self) -> dict[str, Any]:
        """Strict JSON-ready form; floats round-trip exactly through ``json``."""
        return {
            "schema": POLAR_AXIS_GUIDE_SCHEMA,
            "id": self.id,
            "view_id": self.view_id,
            "theta_ticks": _ticks_to_dict(self.theta_ticks),
            "r_ticks": _ticks_to_dict(self.r_ticks),
            "rlabel_position_rad": self.rlabel_position_rad,
            "theta_grid_visible": self.theta_grid_visible,
            "r_grid_visible": self.r_grid_visible,
            "style": _style_to_dict(self.style),
        }

    @classmethod
    def from_dict(cls, payload: object) -> PolarAxisGuide:
        """Parse the strict JSON form, refusing unknown keys and mistyped values."""
        data = _expect_object("PolarAxisGuide", payload, _GUIDE_KEYS)
        if data["schema"] != POLAR_AXIS_GUIDE_SCHEMA:
            raise _record(f"PolarAxisGuide schema must be {POLAR_AXIS_GUIDE_SCHEMA!r}")
        return cls(
            id=_expect_str("id", data["id"]),
            view_id=_expect_str("view_id", data["view_id"]),
            theta_ticks=_ticks_from_dict("theta_ticks", data["theta_ticks"]),
            r_ticks=_ticks_from_dict("r_ticks", data["r_ticks"]),
            rlabel_position_rad=data["rlabel_position_rad"],
            theta_grid_visible=data["theta_grid_visible"],
            r_grid_visible=data["r_grid_visible"],
            style=_style_from_dict(data["style"]),
        )


def _validate_polar_ticks(name: str, spec: Any, allowed: tuple[TickSpecKind, ...]) -> None:
    if not isinstance(spec, TickSpec):
        raise _record(f"{name} must be a TickSpec")
    if spec.kind not in allowed:
        raise _ticks(
            f"{name} kind {spec.kind.value} is not accepted; v1 takes "
            + ", ".join(kind.value for kind in allowed)
        )
    if spec.label_format is not None:
        raise _ticks(f"{name} label_format is not accepted on polar guides")
    if spec.minor is not None or spec.minor_visible:
        raise _ticks(f"{name}: minor ticks are not part of polar guides v1")
    count = spec.target_count
    low, high = POLAR_TARGET_COUNT_RANGE
    if count is not None and not low <= count <= high:
        raise _ticks(f"{name} target_count must be None or {low}..{high}")
    values = spec.explicit_values
    if len(values) > POLAR_MAX_TICKS:
        raise _ticks(f"{name} takes at most {POLAR_MAX_TICKS} explicit values")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise _ticks(f"{name} explicit values must be real numbers")
    if not all(math.isfinite(v) for v in values):
        raise _ticks(f"{name} explicit values must be finite")
    if name == "theta_ticks" and any(abs(v) > POLAR_THETA_MAX for v in values):
        raise _ticks("theta_ticks explicit values must stay within 1e6 radians")
    labels = spec.explicit_labels
    if labels is not None and not all(isinstance(label, str) for label in labels):
        raise _ticks(f"{name} explicit labels must be strings")
    if spec.kind is not TickSpecKind.EXPLICIT and (values or labels is not None):
        raise _ticks(f"{name}: {spec.kind.value} ticks take no explicit values or labels")


def _validate_polar_style(style: AxisGuideStyle) -> None:
    defaults = AxisGuideStyle()
    for item in fields(AxisGuideStyle):
        if item.name in POLAR_STYLE_FIELDS:
            continue
        if getattr(style, item.name) != getattr(defaults, item.name):
            raise PolarGuideError(
                PolarGuideDiagnosticCode.STYLE_UNSUPPORTED,
                f"AxisGuideStyle.{item.name} has no meaning on a polar guide in v1 "
                f"(accepted: {', '.join(POLAR_STYLE_FIELDS)})",
            )


# ---------------------------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------------------------

_GUIDE_KEYS = frozenset(
    {
        "schema",
        "id",
        "view_id",
        "theta_ticks",
        "r_ticks",
        "rlabel_position_rad",
        "theta_grid_visible",
        "r_grid_visible",
        "style",
    }
)
_TICK_KEYS = frozenset({"kind", "explicit_values", "explicit_labels", "target_count"})
_STYLE_KEYS = frozenset(POLAR_STYLE_FIELDS)
_DASH_KEYS = frozenset({"pattern", "offset"})


def _expect_object(name: str, payload: object, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise _record(f"{name} must be a JSON object")
    present = set(payload)
    if present != keys:
        missing, unknown = sorted(keys - present), sorted(present - keys)
        raise _record(f"{name} keys mismatch (missing {missing}, unknown {unknown})")
    return payload


def _expect_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise _record(f"{name} must be a string")
    return value


def _expect_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _record(f"{name} must be a number")
    return float(value)


def _ticks_to_dict(spec: TickSpec) -> dict[str, Any]:
    return {
        "kind": spec.kind.value,
        "explicit_values": [float(v) for v in spec.explicit_values],
        "explicit_labels": None if spec.explicit_labels is None else list(spec.explicit_labels),
        "target_count": spec.target_count,
    }


def _ticks_from_dict(name: str, payload: object) -> TickSpec:
    data = _expect_object(name, payload, _TICK_KEYS)
    try:
        kind = TickSpecKind(data["kind"])
    except ValueError:
        raise _ticks(f"{name} kind {data['kind']!r} is unknown") from None
    values = data["explicit_values"]
    if not isinstance(values, list):
        raise _record(f"{name}.explicit_values must be a list")
    labels = data["explicit_labels"]
    if labels is not None and (
        not isinstance(labels, list) or not all(isinstance(item, str) for item in labels)
    ):
        raise _record(f"{name}.explicit_labels must be null or a list of strings")
    count = data["target_count"]
    if count is not None and (isinstance(count, bool) or not isinstance(count, int)):
        raise _record(f"{name}.target_count must be null or an integer")
    try:
        return TickSpec(
            kind=kind,
            explicit_values=tuple(_expect_real(f"{name}.explicit_values", v) for v in values),
            explicit_labels=None if labels is None else tuple(labels),
            target_count=count,
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, PolarGuideError):
            raise
        raise _ticks(f"{name}: {exc}") from None


def _style_to_dict(style: AxisGuideStyle) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in POLAR_STYLE_FIELDS:
        value = getattr(style, name)
        if isinstance(value, StrokeDash):
            out[name] = {"pattern": list(value.pattern), "offset": value.offset}
        elif isinstance(value, tuple):
            out[name] = list(value)
        else:
            out[name] = value
    return out


def _style_from_dict(payload: object) -> AxisGuideStyle:
    data = _expect_object("style", payload, _STYLE_KEYS)
    try:
        return AxisGuideStyle(**_style_kwargs(data))
    except PolarGuideError:
        raise
    except (TypeError, ValueError) as exc:
        raise _record(f"style: {exc}") from None


def _style_kwargs(data: Mapping[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for name in POLAR_STYLE_FIELDS:
        value = data[name]
        if value is None:
            continue
        if name == "grid_dash":
            dash = _expect_object("style.grid_dash", value, _DASH_KEYS)
            pattern = dash["pattern"]
            if not isinstance(pattern, list):
                raise _record("style.grid_dash.pattern must be a list")
            kwargs[name] = StrokeDash(
                tuple(_expect_real("style.grid_dash.pattern", v) for v in pattern),
                _expect_real("style.grid_dash.offset", dash["offset"]),
            )
        elif name.endswith("_rgba"):
            if not isinstance(value, list) or len(value) != 4:
                raise _record(f"style.{name} must be null or four numbers")
            kwargs[name] = tuple(_expect_real(f"style.{name}", v) for v in value)
        else:
            kwargs[name] = _expect_real(f"style.{name}", value)
    return kwargs


# ---------------------------------------------------------------------------------------------
# Scene rules and negotiation
# ---------------------------------------------------------------------------------------------


def is_polar_view(view: object) -> bool:
    """Whether ``view`` is a View2D projected by the polar registry entry."""
    projection = getattr(view, "projection", None)
    return (
        getattr(view, "kind", None) is ViewKind.VIEW2D_PROJECTED
        and projection is not None
        and projection.kind is TransformKind.POLAR
    )


def validate_scene_polar_guides(
    guides: Iterable[PolarAxisGuide],
    *,
    views2d: Iterable[View2D],
    other_view_ids: Iterable[str],
    entity_ids: Iterable[str],
) -> tuple[PolarAxisGuide, ...]:
    """Scene checks: a polar projected target, one guide per view, scale-aware radius ticks."""
    items = tuple(guides)
    if any(not isinstance(guide, PolarAxisGuide) for guide in items):
        raise TypeError("Scene.polar_axis_guides must contain only PolarAxisGuide values")
    by_view = {view.id: view for view in views2d}
    taken = set(entity_ids) | set(by_view) | set(other_view_ids)
    ids = [guide.id for guide in items]
    if len(set(ids)) != len(ids):
        raise _record("PolarAxisGuide ids must be unique")
    seen: set[str] = set()
    for guide in items:
        if guide.id in taken:
            raise _record(f"PolarAxisGuide id {guide.id!r} collides with a scene entity")
        view = by_view.get(guide.view_id)
        if not is_polar_view(view):
            raise PolarGuideError(
                PolarGuideDiagnosticCode.GUIDE_VIEW,
                f"PolarAxisGuide {guide.id!r} view_id {guide.view_id!r} is not a polar "
                "VIEW2D_PROJECTED view",
            )
        assert view is not None
        if guide.view_id in seen:
            raise PolarGuideError(
                PolarGuideDiagnosticCode.DUPLICATE,
                f"a second PolarAxisGuide targets view {guide.view_id!r}",
            )
        seen.add(guide.view_id)
        _validate_radius_ticks(guide, view)
    return items


def _validate_radius_ticks(guide: PolarAxisGuide, view: View2D) -> None:
    kind = view.y_scale.kind
    spec = guide.r_ticks
    expected = {
        TickSpecKind.AUTO_LINEAR_NICE_V0: AxisScaleKind.LINEAR,
        TickSpecKind.AUTO_LOG_V1: AxisScaleKind.LOG,
        TickSpecKind.AUTO_SYMLOG_V1: AxisScaleKind.SYMLOG,
    }.get(spec.kind)
    if expected is not None and kind is not expected:
        raise _ticks(
            f"PolarAxisGuide {guide.id!r} uses {spec.kind.value} radius ticks on a "
            f"{kind.value} radius"
        )
    if spec.kind is TickSpecKind.EXPLICIT and not all(
        view.y_scale.accepts_limit(value) for value in spec.explicit_values
    ):
        raise _ticks(
            f"PolarAxisGuide {guide.id!r} explicit radius ticks lie outside the "
            f"{kind.value} radius scale"
        )


def polar_guide_required_capabilities(scene: Scene) -> tuple[str, ...]:
    """Capability ids the scene's polar guides need (F7); the views need transform.polar.v1."""
    return (GUIDE_POLAR_CAPABILITY,) if scene.polar_axis_guides else ()


def negotiate_polar_guide_capabilities(scene: Scene, advertised: Iterable[str]) -> tuple[str, ...]:
    """Named refusals for a polar guide capability the adapter lacks."""
    have = set(advertised)
    code = PolarGuideDiagnosticCode.NOT_SUPPORTED.value
    return tuple(
        f"{code}: backend lacks {cap}"
        for cap in polar_guide_required_capabilities(scene)
        if cap not in have
    )


def polar_guide_for_view(scene: Scene, view_id: str) -> PolarAxisGuide | None:
    for guide in scene.polar_axis_guides:
        if guide.view_id == view_id:
            return guide
    return None


# ---------------------------------------------------------------------------------------------
# Reference layout (float64; the native DvzPolarAxes rules)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolarFrame:
    """The drawn region of a polar view fitted in a plot rectangle (logical px, y down)."""

    theta: tuple[float, float]
    full: bool
    r_in: float
    r_view: float
    hole: bool
    theta_direction: float
    plot: LogicalPixelRect
    pole_px: tuple[float, float]
    px_per_unit: float
    rho_in: float
    rho_view: float
    r_origin: float


def polar_frame(view: View2D, plot: LogicalPixelRect) -> PolarFrame:
    """The frame of a polar view in a plot rectangle: angle range, drawn radii, pole pixel."""
    if not is_polar_view(view):
        raise PolarGuideError(PolarGuideDiagnosticCode.GUIDE_VIEW, f"view {view.id!r} is not polar")
    projection = view.projection
    assert projection is not None
    t0, t1 = float(view.x_range[0]), float(view.x_range[1])
    rho_in, rho_view = _rho_range(view)
    rho0 = _rho0(view)
    r_in = float(view.y_scale.inverse(rho_in + rho0))
    r_view = float(view.y_scale.inverse(rho_view + rho0))
    x0, x1, _, _ = projected_box(view)
    pole = plane_to_plot_px(view, plot, np.zeros((1, 2)))[0]
    return PolarFrame(
        theta=(t0, t1),
        full=t1 - t0 >= _FULL_TURN,
        r_in=r_in,
        r_view=r_view,
        hole=rho_in > 0.0,
        theta_direction=float(projection.params["theta_direction"]),
        plot=plot,
        pole_px=(float(pole[0]), float(pole[1])),
        px_per_unit=float(plot.width / (x1 - x0)),
        rho_in=rho_in,
        rho_view=rho_view,
        r_origin=float(view.y_scale.inverse(rho0)),
    )


def format_theta(theta: float, span_deg: float) -> str:
    """Matplotlib ``ThetaFormatter``: degrees with ``max(-int(log10(span) - 1.5), 0)`` digits."""
    digits = 0
    if span_deg > 0.0 and math.isfinite(span_deg):
        digits = min(max(-int(math.log10(span_deg) - 1.5), 0), 9)
    degrees = theta * _DEG
    if abs(degrees) < 0.5 * 10.0**-digits:
        degrees = 0.0  # no "-0°"
    return f"{degrees:.{digits}f}°"


def _data_px(view: View2D, plot: LogicalPixelRect, theta: float, r: float) -> np.ndarray | None:
    plane = view_project(view, np.array([[theta, r]], dtype=np.float64))
    px = plane_to_plot_px(view, plot, plane)[0]
    return px if bool(np.all(np.isfinite(px))) else None


def _box_beyond(anchor: np.ndarray, n: np.ndarray, w: float, h: float) -> tuple[float, float]:
    """Center of a w x h box touching ``anchor`` along the unit outward direction ``n``."""
    ax, ay = abs(float(n[0])), abs(float(n[1]))
    t = math.inf
    if ax > 1e-12:
        t = min(t, 0.5 * w / ax)
    if ay > 1e-12:
        t = min(t, 0.5 * h / ay)
    if not math.isfinite(t):
        t = 0.0
    return float(anchor[0] + n[0] * t), float(anchor[1] + n[1] * t)


@dataclass(frozen=True, slots=True)
class PolarTicks:
    """Resolved ticks of one polar dimension (DATA units) and their labels."""

    values: tuple[float, ...] = ()
    labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PolarLabel:
    """One measured guide label: text, box center and size in logical pixels (y down)."""

    dimension: AxisDimension
    text: str
    center: tuple[float, float]
    size: tuple[float, float]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        (cx, cy), (w, h) = self.center, self.size
        return cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h


@dataclass(frozen=True, slots=True)
class PolarGuideMetrics:
    """Logical-pixel metrics of the labels: font size, gap beyond the spine, spine width."""

    font_size_px: float
    tick_gap_px: float
    spine_width_px: float


@dataclass(frozen=True, slots=True)
class PolarGuideLayout:
    """Ticks, labels and DATA polylines of one polar guide in one plot rectangle."""

    frame: PolarFrame
    theta_ticks: PolarTicks
    r_ticks: PolarTicks
    labels: tuple[PolarLabel, ...]
    rays: tuple[np.ndarray, ...]
    rings: tuple[np.ndarray, ...]
    spine: tuple[np.ndarray, ...]

    @property
    def bounds(self) -> tuple[float, float, float, float] | None:
        if not self.labels:
            return None
        boxes = np.array([label.bounds for label in self.labels], dtype=np.float64)
        return (
            float(boxes[:, 0].min()),
            float(boxes[:, 1].min()),
            float(boxes[:, 2].max()),
            float(boxes[:, 3].max()),
        )


Measure = Callable[[str], tuple[float, float]]


def polar_theta_candidates(
    view: View2D, guide: PolarAxisGuide, frame: PolarFrame, *, target: int, stride: int = 1
) -> PolarTicks:
    """Angle ticks for one target (auto sector ticks) or stride (auto full circle)."""
    spec = guide.theta_ticks
    t0, t1 = frame.theta
    span = _TWO_PI if frame.full else t1 - t0
    tol = 1e-9 * span
    span_deg = (t1 - t0) * _DEG
    if spec.kind is TickSpecKind.NONE:
        return PolarTicks()
    if spec.kind is TickSpecKind.EXPLICIT:
        values, labels = [], []
        for index, value in enumerate(spec.explicit_values):
            if not t0 - tol <= value <= t1 + tol:
                continue
            if frame.full and value - t0 >= _TWO_PI - tol:
                continue  # a full turn draws theta_max on theta_min: one label
            values.append(float(value))
            labels.append(
                spec.explicit_labels[index]
                if spec.explicit_labels is not None
                else format_theta(value, span_deg)
            )
        return PolarTicks(tuple(values), tuple(labels))
    if frame.full:
        # Matplotlib ThetaLocator: min + arange(8) * 2 pi / 8, thinned by stride when crowded.
        values_full = tuple(t0 + k * _TWO_PI / 8.0 for k in range(0, 8, stride))
        return PolarTicks(values_full, tuple(format_theta(v, span_deg) for v in values_full))
    resolved = resolve_ticks(TickSpec(target_count=target), (t0 * _DEG, t1 * _DEG))
    values_sector = tuple(
        v / _DEG for v in resolved.values if t0 * _DEG - 1e-9 <= v <= t1 * _DEG + 1e-9
    )
    return PolarTicks(values_sector, tuple(format_theta(v, span_deg) for v in values_sector))


def polar_radius_ticks(
    view: View2D, guide: PolarAxisGuide, frame: PolarFrame, *, font_size_px: float
) -> PolarTicks:
    """Radius ticks over the drawn radius ``[r_in, r_view]`` (RadialLocator origin rule)."""
    spec = guide.r_ticks
    if spec.kind is TickSpecKind.NONE:
        return PolarTicks()
    lo, hi = sorted((frame.r_in, frame.r_view))
    tick_space = None
    if spec.kind is TickSpecKind.AUTO_LOG_V1:
        length = (frame.rho_view - frame.rho_in) * frame.px_per_unit
        tick_space = log_tick_space(max(length, 0.0), font_size_px, AxisDimension.Y)
    resolved = resolve_ticks(spec, (lo, hi), scale=view.y_scale, tick_space=tick_space)
    tol = 1e-9 * max(abs(hi - lo), np.finfo(np.float64).tiny)
    # Matplotlib RadialLocator: a full circle without a hole drops the ticks at or below the
    # origin (no label at the pole).
    drop_origin = frame.full and not frame.hole
    values, labels = [], []
    for value, label in zip(resolved.values, resolved.labels, strict=True):
        if not lo - tol <= value <= hi + tol:
            continue
        if drop_origin and value <= frame.r_origin + tol:
            continue
        values.append(float(value))
        labels.append(label)
    return PolarTicks(tuple(values), tuple(labels))


def _theta_label_offset(metrics: PolarGuideMetrics) -> float:
    return metrics.tick_gap_px + 0.5 * metrics.spine_width_px


def _theta_labels(
    view: View2D,
    frame: PolarFrame,
    ticks: PolarTicks,
    metrics: PolarGuideMetrics,
    measure: Measure,
) -> tuple[list[PolarLabel | None], bool]:
    """Angle labels outside the spine on the outward normal; whether two of them overlap."""
    offset = _theta_label_offset(metrics)
    out: list[PolarLabel | None] = []
    pole = np.array(frame.pole_px)
    for value, text in zip(ticks.values, ticks.labels, strict=True):
        p = _data_px(view, frame.plot, value, frame.r_view)
        if p is None or not text:
            out.append(None)
            continue
        n = p - pole
        length = float(np.hypot(n[0], n[1]))
        if not length > 0.0:
            out.append(None)
            continue
        n = n / length
        w, h = measure(text)
        center = _box_beyond(p + n * offset, n, w, h)
        out.append(PolarLabel(AxisDimension.X, text, center, (float(w), float(h))))
    count = len(out)
    pairs = count + (1 if frame.full and count > 2 else 0) - 1
    for i in range(max(pairs, 0)):
        a, b = out[i], out[(i + 1) % count]
        if a is None or b is None:
            continue
        if abs(a.center[0] - b.center[0]) < 0.5 * (a.size[0] + b.size[0]) and abs(
            a.center[1] - b.center[1]
        ) < 0.5 * (a.size[1] + b.size[1]):
            return out, True
    return out, False


def _radius_labels(
    view: View2D,
    guide: PolarAxisGuide,
    frame: PolarFrame,
    ticks: PolarTicks,
    metrics: PolarGuideMetrics,
    measure: Measure,
) -> list[PolarLabel]:
    """Radius labels: bottom-left at their point on the label ray (full circle), else outside
    the start edge on its outward normal beyond the tick gap."""
    t0, t1 = frame.theta
    span = _TWO_PI if frame.full else t1 - t0
    edge = t0 if frame.theta_direction > 0.0 else t1
    inner = t0 + 1e-3 * span if frame.theta_direction > 0.0 else t1 - 1e-3 * span
    pole = np.array(frame.pole_px)
    out: list[PolarLabel] = []
    for value, text in zip(ticks.values, ticks.labels, strict=True):
        if not text:
            continue
        w, h = measure(text)
        if frame.full:
            p = _data_px(view, frame.plot, guide.rlabel_position_rad, value)
            if p is None:
                continue
            center = (float(p[0] + 0.5 * w), float(p[1] - 0.5 * h))
        else:
            p = _data_px(view, frame.plot, edge, value)
            q = _data_px(view, frame.plot, inner, value)
            if p is None or q is None:
                continue
            e = p - pole
            if not float(np.hypot(e[0], e[1])) > 0.0:
                e = p - q  # a tick at the pole points away from the interior
            n = np.array([-e[1], e[0]])
            norm = float(np.hypot(n[0], n[1]))
            if not norm > 0.0:
                continue
            n = n / norm
            if float(np.dot(n, q - p)) > 0.0:
                n = -n
            center = _box_beyond(p + n * metrics.tick_gap_px, n, w, h)
        out.append(PolarLabel(AxisDimension.Y, text, center, (float(w), float(h))))
    return out


def _arc(a: float, b: float, r: float) -> np.ndarray:
    """DATA vertices of an arc at radius r, at most a quarter turn apart (native authoring)."""
    steps = max(1, min(4, math.ceil(abs(b - a) / (0.5 * math.pi) - 1e-9)))
    thetas = a + (b - a) * np.arange(steps + 1) / steps
    return np.stack([thetas, np.full(steps + 1, r)], axis=1)


def polar_guide_geometry(
    guide: PolarAxisGuide,
    frame: PolarFrame,
    theta_ticks: PolarTicks,
    r_ticks: PolarTicks,
    *,
    spine_visible: bool = True,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """DATA polylines ``(rays, rings, spine)``, drawn with DATA interpolation.

    Rays run from the inner radius to the spine at each angle tick; rings follow each radius
    tick over the angle range; the spine is the outer ring (full circle, plus the inner ring
    with a hole) or the closed sector outline (edges, outer arc, and inner arc with a hole).
    """
    t0 = frame.theta[0]
    t1 = t0 + _TWO_PI if frame.full else frame.theta[1]
    r_in, r_out = frame.r_in, frame.r_view
    rays = tuple(
        np.array([[theta, r_in], [theta, r_out]], dtype=np.float64)
        for theta in (theta_ticks.values if guide.theta_grid_visible else ())
    )
    rings = tuple(_arc(t0, t1, r) for r in (r_ticks.values if guide.r_grid_visible else ()))
    spine: list[np.ndarray] = []
    if spine_visible:
        if frame.full:
            spine.append(_arc(t0, t1, r_out))
            if frame.hole:
                spine.append(_arc(t0, t1, r_in))
        else:
            parts = [np.array([[t0, r_in], [t0, r_out]]), _arc(t0, t1, r_out)[1:]]
            parts.append(np.array([[t1, r_in]]))
            if frame.hole:
                parts.append(_arc(t1, t0, r_in)[1:])
            spine.append(np.concatenate(parts, axis=0))
    return rays, rings, tuple(spine)


def polar_guide_layout(
    view: View2D,
    guide: PolarAxisGuide,
    plot: LogicalPixelRect,
    measure: Measure,
    metrics: PolarGuideMetrics,
) -> PolarGuideLayout:
    """Resolve ticks (angle labels thinned until they fit) and lay out labels and polylines."""
    frame = polar_frame(view, plot)
    r_ticks = polar_radius_ticks(view, guide, frame, font_size_px=metrics.font_size_px)
    spec = guide.theta_ticks
    target = spec.target_count or 7
    stride = 1
    while True:
        theta_ticks = polar_theta_candidates(view, guide, frame, target=target, stride=stride)
        placed, overlap = _theta_labels(view, frame, theta_ticks, metrics, measure)
        if not overlap or spec.kind is TickSpecKind.EXPLICIT:
            break
        # Thin: fewer nice steps on a sector, every other 45 degrees on a full circle.
        if frame.full:
            if stride >= 4:
                break
            stride *= 2
        else:
            count = len(theta_ticks.values)
            if target <= 2 or count <= 2:
                break
            target = min(count - 1, target - 1)
    labels = [label for label in placed if label is not None]
    labels.extend(_radius_labels(view, guide, frame, r_ticks, metrics, measure))
    spine_visible = guide.style.spine_width_px is None or guide.style.spine_width_px > 0.0
    rays, rings, spine = polar_guide_geometry(
        guide, frame, theta_ticks, r_ticks, spine_visible=spine_visible
    )
    return PolarGuideLayout(frame, theta_ticks, r_ticks, tuple(labels), rays, rings, spine)


def polar_overflow_reserve(layout: PolarGuideLayout) -> tuple[float, float, float, float]:
    """Bands ``(left, top, right, bottom)`` that keep the labels around the plot box."""
    bounds = layout.bounds
    if bounds is None:
        return (0.0, 0.0, 0.0, 0.0)
    plot = layout.frame.plot
    return (
        max(0.0, plot.x - bounds[0]),
        max(0.0, plot.y - bounds[1]),
        max(0.0, bounds[2] - (plot.x + plot.width)),
        max(0.0, bounds[3] - (plot.y + plot.height)),
    )


def resolve_polar_guide_layout(
    view: View2D,
    guide: PolarAxisGuide,
    available: LogicalPixelRect,
    measure: Measure,
    metrics: PolarGuideMetrics,
) -> tuple[LogicalPixelRect, PolarGuideLayout, tuple[float, float, float, float]]:
    """Grow the reserve until the measured labels fit around the plot box (native solver).

    ``available`` is the plot area without the polar reserve. Each layout reads the plot box
    the previous reserve left; after half the iterations the larger band is kept so an
    oscillating layout converges from above. Returns the plot box, its layout and the reserve.
    """
    from .layout import LogicalPixelRect
    from .panels import fixed_aspect_plot_rect

    def fit(reserve: tuple[float, float, float, float]) -> LogicalPixelRect:
        left, top, right, bottom = reserve
        inner = LogicalPixelRect(
            available.x + left,
            available.y + top,
            max(available.width - left - right, 1.0),
            max(available.height - top - bottom, 1.0),
        )
        return fixed_aspect_plot_rect(view, inner)

    reserve: tuple[float, float, float, float] | None = None
    plot = fit((0.0, 0.0, 0.0, 0.0))
    layout = polar_guide_layout(view, guide, plot, measure, metrics)
    for iteration in range(POLAR_RESERVE_ITERATIONS):
        nxt = polar_overflow_reserve(layout)
        if reserve is not None and all(
            abs(a - b) <= POLAR_RESERVE_TOL_PX for a, b in zip(nxt, reserve, strict=True)
        ):
            return plot, layout, reserve
        if iteration + 1 >= POLAR_RESERVE_ITERATIONS // 2 and reserve is not None:
            nxt = tuple(max(a, b) for a, b in zip(nxt, reserve, strict=True))  # type: ignore[assignment]
        reserve = nxt
        plot = fit(reserve)
        layout = polar_guide_layout(view, guide, plot, measure, metrics)
    assert reserve is not None
    return plot, layout, reserve


__all__ = [
    "DEFAULT_RLABEL_POSITION_RAD",
    "GUIDE_POLAR_CAPABILITY",
    "POLAR_AXIS_GUIDE_SCHEMA",
    "POLAR_MAX_TICKS",
    "POLAR_RESERVE_ITERATIONS",
    "POLAR_RESERVE_TOL_PX",
    "POLAR_R_TICK_KINDS",
    "POLAR_STYLE_FIELDS",
    "POLAR_THETA_TICK_KINDS",
    "PolarAxisGuide",
    "PolarFrame",
    "PolarGuideDiagnosticCode",
    "PolarGuideError",
    "PolarGuideLayout",
    "PolarGuideMetrics",
    "PolarLabel",
    "PolarTicks",
    "format_theta",
    "is_polar_view",
    "negotiate_polar_guide_capabilities",
    "polar_frame",
    "polar_guide_for_view",
    "polar_guide_geometry",
    "polar_guide_layout",
    "polar_guide_required_capabilities",
    "polar_overflow_reserve",
    "polar_radius_ticks",
    "polar_theta_candidates",
    "resolve_polar_guide_layout",
    "validate_scene_polar_guides",
]
