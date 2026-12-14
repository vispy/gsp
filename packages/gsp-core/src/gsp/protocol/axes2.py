"""ARCH-AXES-2 stage 5: twin data domains, axis sides and secondary-axis guides.

One plot area can hold two data ranges per dimension: the view's primary range and one
twin ``AxisDomain``. A visual binds to a twin through ``VisualAttachment.x_domain_id`` /
``y_domain_id``. A twin has its own scale, range, ticks and guide side. A secondary axis is
an ``AxisGuide`` with a ``converter``: a guide with no data, whose ticks are
``converter(parent value)``.

Rules (SHARED_FOUNDATIONS F1, F6 and F7; the native contract at Datoviz ``b103249f2``):

- Every domain is fitted to the same plot box. Navigation acts on that box, so a pan moves
  every domain by the same pixels and a zoom about the cursor zooms all of them about the
  same pixel. In GSP terms (``navigate_axis_domains``), a navigation that maps the
  primary's scaled range ``[a, b]`` to ``[a', b']`` maps each domain of the same view by
  the same affine map in normalized coordinates, in float64.
- v1 allows one extra axis per dimension: a twin domain or a secondary guide, not both.
  It also allows one axis per side. X guides take the bottom or the top, Y guides the left
  or the right. By default the primary axis sits at the bottom or left and the extra axis
  on the opposite side.
- A twin needs a dimension without equal data aspect. A visual bound to a twin must be a
  DATA visual of the same view.
- Twin domains cannot be linked across views in v1. A ``View2DLink`` acts on primary
  ranges, and the twin follows its panel. No record can name a twin in a link, so
  ``GSP_VIEW2D_DOMAIN_LINK_UNSUPPORTED`` is the stable code producers use when a source
  links a twin.
- Positions, ranges, ticks and query values stay in the DATA units of the bound domain.
  Producer arrays are never modified.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from .guides import AxisDimension, AxisGuide, AxisSide, MinorTickKind, TickSpecKind
from .ids import validate_id
from .scales import LINEAR_SCALE, AxisScale, AxisScaleKind, LogNonpositive
from .transforms import TransformDiagnosticCode, ViewKind, validate_view2d_limits

if TYPE_CHECKING:
    from gsp.scene import Scene

    from .panels import View2D

VIEW2D_MULTI_AXIS_CAPABILITY = "view2d.multi_axis.v1"
VIEW2D_SECONDARY_AXIS_CAPABILITY = "view2d.secondary_axis.v1"
GUIDE_AXIS_SIDES_CAPABILITY = "guide.axis.sides.v1"
AXES2_CAPABILITIES = (
    VIEW2D_MULTI_AXIS_CAPABILITY,
    VIEW2D_SECONDARY_AXIS_CAPABILITY,
    GUIDE_AXIS_SIDES_CAPABILITY,
)
AXIS_DOMAIN_SCHEMA = "gsp.axis_domain.v1"
# ARCH-AXES-2 "reciprocal across zero" (native AX2-04 policy, Datoviz 73bf9347a): a secondary
# guide ticks only the widest valid piece of its parent range, kept this many logical px of the
# plot away from each singular parent value, measured in the parent's scaled coordinate.
CONVERTER_SINGULAR_EXCLUSION_PX = 12.0


class Axes2DiagnosticCode(str, Enum):
    """Stable ARCH-AXES-2 codes (validation, then adapter refusals)."""

    DOMAIN_UNKNOWN = "GSP_VIEW2D_DOMAIN_UNKNOWN"
    DOMAIN_LIMIT = "GSP_VIEW2D_DOMAIN_LIMIT"
    DOMAIN_ASPECT = "GSP_VIEW2D_DOMAIN_ASPECT"
    DOMAIN_INVALID = "GSP_VIEW2D_DOMAIN_INVALID"
    DOMAIN_LINK_UNSUPPORTED = "GSP_VIEW2D_DOMAIN_LINK_UNSUPPORTED"
    SIDE_DUPLICATE = "GSP_GUIDE_SIDE_DUPLICATE"
    SIDE_INVALID = "GSP_GUIDE_SIDE_INVALID"
    CONVERTER_INVALID = "GSP_GUIDE_CONVERTER_INVALID"
    # Adapter refusals: the session lacks the capability, or the adapter cannot realize
    # one AXES-2 field (the message names it).
    MULTI_AXIS_NOT_SUPPORTED = "GSP_VIEW2D_MULTI_AXIS_NOT_SUPPORTED"
    SECONDARY_AXIS_NOT_SUPPORTED = "GSP_GUIDE_SECONDARY_AXIS_NOT_SUPPORTED"
    AXIS_SIDE_NOT_SUPPORTED = "GSP_GUIDE_AXIS_SIDE_NOT_SUPPORTED"
    AXES2_FIELD_UNSUPPORTED = "GSP_AXES2_FIELD_UNSUPPORTED"
    # Adapter diagnostic: a secondary guide is hidden while its converter is undefined
    # anywhere on the parent's visible range (native ``axis.secondary_invalid_range``).
    CONVERTER_UNDEFINED_RANGE = "GSP_GUIDE_CONVERTER_UNDEFINED_RANGE"


class Axes2Error(ValueError):
    """An ARCH-AXES-2 validation error; ``code`` is the stable diagnostic code."""

    def __init__(self, code: Axes2DiagnosticCode, message: str) -> None:
        self.code = code
        super().__init__(f"{code.value}: {message}")


def _scale_to_dict(scale: AxisScale) -> dict[str, Any]:
    return {
        "kind": scale.kind.value,
        "base": scale.base,
        "linthresh": scale.linthresh,
        "linscale": scale.linscale,
        "nonpositive": scale.nonpositive.value,
    }


def _scale_from_dict(data: Any) -> AxisScale:
    keys = {"kind", "base", "linthresh", "linscale", "nonpositive"}
    if not isinstance(data, dict) or set(data) != keys:
        raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, f"a scale record needs {sorted(keys)}")
    try:
        return AxisScale(
            AxisScaleKind(data["kind"]),
            base=data["base"],
            linthresh=data["linthresh"],
            linscale=data["linscale"],
            nonpositive=LogNonpositive(data["nonpositive"]),
        )
    except (TypeError, ValueError) as error:
        raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, str(error)) from None


def _real(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, f"{what} must be a real number")
    return float(value)


@dataclass(frozen=True, slots=True)
class AxisDomain:
    """A twin data range of one dimension of a View2D (GSP-VIEW-021).

    ``range`` holds float64 DATA endpoints in display orientation; a reversed range is
    allowed, as for ``View2D``. ``scale`` is the twin's own scale.
    """

    id: str
    view_id: str
    dimension: AxisDimension
    range: tuple[float, float]
    scale: AxisScale = LINEAR_SCALE

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.view_id)
        if not isinstance(self.dimension, AxisDimension):
            try:
                object.__setattr__(self, "dimension", AxisDimension(self.dimension))
            except ValueError:
                raise Axes2Error(
                    Axes2DiagnosticCode.DOMAIN_INVALID, f"unknown dimension {self.dimension!r}"
                ) from None
        if isinstance(self.range, (str, bytes)) or not hasattr(self.range, "__iter__"):
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, "range must be two values")
        limits = tuple(_real(v, "range endpoint") for v in self.range)
        try:
            validate_view2d_limits("range", limits)  # type: ignore[arg-type]
        except ValueError as error:
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, str(error)) from None
        if not isinstance(self.scale, AxisScale):
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, "scale must be an AxisScale")
        if not all(self.scale.accepts_limit(v) for v in limits):
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID,
                f"{TransformDiagnosticCode.VIEW2D_SCALE_DOMAIN.value}: a "
                f"{self.scale.kind.value} twin domain needs positive range endpoints",
            )
        scaled = self.scale.forward(np.array(limits, dtype=np.float64))
        if not np.all(np.isfinite(scaled)) or scaled[0] == scaled[1]:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID, "range is degenerate in scaled space"
            )
        object.__setattr__(self, "range", (limits[0], limits[1]))

    @property
    def scaled_range(self) -> tuple[float, float]:
        out = self.scale.forward(np.array(self.range, dtype=np.float64))
        return (float(out[0]), float(out[1]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": AXIS_DOMAIN_SCHEMA,
            "id": self.id,
            "view_id": self.view_id,
            "dimension": self.dimension.value,
            "range": [self.range[0], self.range[1]],
            "scale": _scale_to_dict(self.scale),
        }

    @classmethod
    def from_dict(cls, data: Any) -> AxisDomain:
        keys = {"schema", "id", "view_id", "dimension", "range", "scale"}
        if not isinstance(data, dict) or set(data) != keys:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID, f"an axis domain record needs {sorted(keys)}"
            )
        if data["schema"] != AXIS_DOMAIN_SCHEMA:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID, f"unknown schema {data['schema']!r}"
            )
        if not isinstance(data["range"], list):
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_INVALID, "range must be a list")
        return cls(
            id=data["id"],
            view_id=data["view_id"],
            dimension=data["dimension"],
            range=tuple(data["range"]),
            scale=_scale_from_dict(data["scale"]),
        )


# ---------------------------------------------------------------------------------------------
# Sides
# ---------------------------------------------------------------------------------------------

SIDES_BY_DIMENSION = {
    AxisDimension.X: (AxisSide.BOTTOM, AxisSide.TOP),
    AxisDimension.Y: (AxisSide.LEFT, AxisSide.RIGHT),
}


def default_side(dimension: AxisDimension, *, extra: bool) -> AxisSide:
    """Bottom/left for a primary axis; the opposite side for the extra axis."""
    first, second = SIDES_BY_DIMENSION[dimension]
    return second if extra else first


def opposite_side(side: AxisSide) -> AxisSide:
    for first, second in SIDES_BY_DIMENSION.values():
        if side is first:
            return second
        if side is second:
            return first
    raise ValueError(f"unknown side {side!r}")


def is_extra_guide(guide: AxisGuide) -> bool:
    """Whether a guide belongs to a twin domain or is a secondary (converter) guide."""
    return guide.domain_id is not None or guide.converter is not None


def guide_uses_axes2(guide: AxisGuide) -> bool:
    """Whether a guide needs any ARCH-AXES-2 capability."""
    return is_extra_guide(guide) or guide.side in (AxisSide.TOP, AxisSide.RIGHT)


# ---------------------------------------------------------------------------------------------
# Value maps (float64)
# ---------------------------------------------------------------------------------------------


def _dimension_scale_and_range(
    view: View2D, dimension: AxisDimension
) -> tuple[AxisScale, tuple[float, float]]:
    if dimension is AxisDimension.X:
        return view.x_scale, (float(view.x_range[0]), float(view.x_range[1]))
    return view.y_scale, (float(view.y_range[0]), float(view.y_range[1]))


def _scaled_pair(scale: AxisScale, limits: tuple[float, float]) -> tuple[float, float]:
    out = scale.forward(np.array(limits, dtype=np.float64))
    return (float(out[0]), float(out[1]))


def domain_to_primary(view: View2D, domain: AxisDomain, values: Any) -> Any:
    """Map twin-domain DATA values to the primary DATA value drawn at the same pixel.

    Both ranges are fitted to the same plot box: ``t = (f_twin(v) - c) / (d - c)`` in the
    twin's scaled range ``[c, d]``, then ``f_primary^-1(a + t (b - a))``. A value outside a
    scale's domain (masked log) gives NaN; a clipping log axis gives its clip sentinel.
    """
    scale, limits = _dimension_scale_and_range(view, domain.dimension)
    a, b = _scaled_pair(scale, limits)
    c, d = domain.scaled_range
    scaled = domain.scale.forward(np.asarray(values, dtype=np.float64))
    t = (np.asarray(scaled, dtype=np.float64) - c) / (d - c)
    return scale.inverse(a + t * (b - a))


def primary_to_domain(view: View2D, domain: AxisDomain, values: Any) -> Any:
    """Inverse of ``domain_to_primary``: primary DATA values to twin-domain values."""
    scale, limits = _dimension_scale_and_range(view, domain.dimension)
    a, b = _scaled_pair(scale, limits)
    c, d = domain.scaled_range
    scaled = scale.forward(np.asarray(values, dtype=np.float64))
    t = (np.asarray(scaled, dtype=np.float64) - a) / (b - a)
    return domain.scale.inverse(c + t * (d - c))


def navigate_axis_domains(
    before: View2D, after: View2D, domains: Iterable[AxisDomain]
) -> tuple[AxisDomain, ...]:
    """Apply one View2D navigation to the view's twin domains (F6).

    ``before`` and ``after`` are the same view before and after a pan, zoom, set or reset.
    Each domain of that view maps by the same normalized affine map, in scaled space and
    float64. Domains of other views are returned unchanged.
    """
    if before.id != after.id:
        raise ValueError("navigate_axis_domains needs the same view before and after")
    out = []
    for domain in domains:
        if domain.view_id != before.id:
            out.append(domain)
            continue
        scale_before, limits_before = _dimension_scale_and_range(before, domain.dimension)
        scale_after, limits_after = _dimension_scale_and_range(after, domain.dimension)
        if scale_before != scale_after:
            raise ValueError("navigation cannot change a View2D scale")
        a, b = _scaled_pair(scale_before, limits_before)
        a2, b2 = _scaled_pair(scale_after, limits_after)
        s0, s1 = (a2 - a) / (b - a), (b2 - a) / (b - a)
        c, d = domain.scaled_range
        scaled = np.array([c + s0 * (d - c), c + s1 * (d - c)], dtype=np.float64)
        new = domain.scale.inverse(scaled)
        out.append(replace(domain, range=(float(new[0]), float(new[1]))))
    return tuple(out)


def secondary_guide_range(
    view: View2D, guide: AxisGuide, domains: Iterable[AxisDomain] = ()
) -> tuple[float, float] | None:
    """Range a secondary guide shows: ``converter(parent visible range)``, or None.

    None means the converter is undefined somewhere on the parent's range. The guide then
    keeps its spine and label and shows ticks only on ``secondary_guide_intervals``
    (``GSP_GUIDE_CONVERTER_UNDEFINED_RANGE``, ARCH-AXES-2 "reciprocal across zero").
    """
    if guide.converter is None:
        raise ValueError("secondary_guide_range needs a converter guide")
    limits = _dimension_scale_and_range(view, guide.dimension)[1]
    if guide.domain_id is not None:
        domain = next((d for d in domains if d.id == guide.domain_id), None)
        if domain is None:
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_UNKNOWN, repr(guide.domain_id))
        limits = domain.range
    return guide.converter.map_interval(limits)


def secondary_guide_intervals(
    view: View2D, guide: AxisGuide, domains: Iterable[AxisDomain] = ()
) -> tuple[tuple[float, float], ...]:
    """Ascending parent sub-intervals (parent DATA units) where a secondary guide has ticks."""
    if guide.converter is None:
        raise ValueError("secondary_guide_intervals needs a converter guide")
    limits = _dimension_scale_and_range(view, guide.dimension)[1]
    if guide.domain_id is not None:
        domain = next((d for d in domains if d.id == guide.domain_id), None)
        if domain is None:
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_UNKNOWN, repr(guide.domain_id))
        limits = domain.range
    return guide.converter.valid_intervals(limits)


def secondary_guide_tick_piece(
    view: View2D,
    guide: AxisGuide,
    domains: Iterable[AxisDomain] = (),
    *,
    plot_extent_px: float,
    gap_px: float = CONVERTER_SINGULAR_EXCLUSION_PX,
) -> tuple[float, float] | None:
    """Ascending parent range (parent DATA units) a partially undefined secondary guide ticks.

    The matching policy of ARCH-AXES-2 "reciprocal across zero" (native audit AX2-04, Datoviz
    73bf9347a): the valid sub-intervals are measured in the parent's scaled coordinate, where
    the plot mapping is linear; an end at a singular parent value moves inward by ``gap_px``
    of the ``plot_extent_px``-long plot side; the widest piece wins (the lowest one on a tie).
    None means no valid piece: the guide keeps its spine and draws no ticks.
    """
    if guide.converter is None:
        raise ValueError("secondary_guide_tick_piece needs a converter guide")
    scale, limits = _dimension_scale_and_range(view, guide.dimension)
    if guide.domain_id is not None:
        domain = next((d for d in domains if d.id == guide.domain_id), None)
        if domain is None:
            raise Axes2Error(Axes2DiagnosticCode.DOMAIN_UNKNOWN, repr(guide.domain_id))
        scale, limits = domain.scale, domain.range
    fa, fb = _scaled_pair(scale, limits)
    if not (np.isfinite(fa) and np.isfinite(fb)) or fa == fb or not plot_extent_px > 0.0:
        return None
    gap = float(gap_px) * abs(fb - fa) / float(plot_extent_px)
    lo_limit, hi_limit = min(limits), max(limits)
    converter = guide.converter
    best: tuple[float, float] | None = None
    best_width = 0.0
    for a, b in converter.valid_intervals(limits):
        u, v = sorted(_scaled_pair(scale, (a, b)))
        # Interior cuts are singular values; an outer end is trimmed only where the converter
        # is undefined at that end (log10 starting at 0).
        ends = np.array([a, b], dtype=np.float64)
        undefined = ~np.isfinite(np.asarray(converter.forward(ends), dtype=np.float64))
        if a > lo_limit or undefined[0]:
            u += gap
        if b < hi_limit or undefined[1]:
            v -= gap
        if v - u > best_width:
            best_width, best = v - u, (u, v)
    if best is None:
        return None
    pa, pb = scale.inverse(np.array(best, dtype=np.float64))
    return (float(min(pa, pb)), float(max(pa, pb)))


# ---------------------------------------------------------------------------------------------
# Scene validation
# ---------------------------------------------------------------------------------------------

_SECONDARY_TICK_KINDS = (
    TickSpecKind.AUTO_LINEAR_NICE_V0,
    TickSpecKind.EXPLICIT,
    TickSpecKind.NONE,
)


def validate_guide_ticks_for_scale(guide: AxisGuide, scale: AxisScale) -> None:
    """The scale/tick-kind rules of GSP-SCENE-029/030/034 for a guide on ``scale``."""
    code = TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value
    kind = guide.tick_spec.kind
    if kind is TickSpecKind.CALENDAR_V1 and not scale.is_linear:
        raise ValueError(f"{code}: calendar-v1 ticks require a linear axis scale")
    if not scale.is_linear and kind is TickSpecKind.AUTO_LINEAR_NICE_V0:
        raise ValueError(
            f"{code}: axis guide {guide.id!r} uses linear automatic ticks on a "
            f"{scale.kind.value} axis"
        )
    if kind is TickSpecKind.AUTO_LOG_V1 and scale.kind is not AxisScaleKind.LOG:
        raise ValueError(
            f"{code}: axis guide {guide.id!r} uses auto-log-v1 ticks on a {scale.kind.value} axis"
        )
    if kind is TickSpecKind.AUTO_SYMLOG_V1 and scale.kind is not AxisScaleKind.SYMLOG:
        raise ValueError(
            f"{code}: axis guide {guide.id!r} uses auto-symlog-v1 ticks on a "
            f"{scale.kind.value} axis"
        )
    minor = guide.tick_spec.minor
    if minor is not None and minor.kind is MinorTickKind.AUTO_LINEAR_V1 and not scale.is_linear:
        raise ValueError(
            f"{code}: axis guide {guide.id!r} uses auto-linear-v1 minor ticks on a "
            f"{scale.kind.value} axis"
        )


def validate_scene_axes2(scene: Scene) -> None:
    """Validate twin domains, domain bindings, sides and secondary guides of a scene."""
    from .panels import View2D

    domains: dict[str, AxisDomain] = {}
    views = {view.id: view for view in scene.views2d}
    other_ids = {
        *(view.id for view in scene.views2d),
        *(view3d.id for view3d in scene.views3d),
        *(guide.id for guide in scene.axis_guides),
        *(panel.id for panel in scene.panels),
    }
    for item in scene.axis_domains:
        domain: Any = item
        if not isinstance(domain, AxisDomain):
            raise TypeError("Scene.axis_domains must contain only AxisDomain values")
        if domain.id in domains or domain.id in other_ids:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID, f"axis domain id {domain.id!r} is not unique"
            )
        view = views.get(domain.view_id)
        if view is None:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_UNKNOWN,
                f"axis domain {domain.id!r} references unknown View2D {domain.view_id!r}",
            )
        if view.kind is not ViewKind.VIEW2D_LINEAR:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID,
                f"axis domain {domain.id!r} needs a Cartesian View2D (projected views refuse it)",
            )
        if view.fixed_aspect:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_ASPECT,
                f"axis domain {domain.id!r}: a twin is refused on a view with equal data aspect",
            )
        domains[domain.id] = domain
    twin_count: dict[tuple[str, AxisDimension], int] = {}
    for domain in domains.values():
        key = (domain.view_id, domain.dimension)
        twin_count[key] = twin_count.get(key, 0) + 1
        if twin_count[key] > 1:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_LIMIT,
                f"view {domain.view_id!r} has more than one twin {domain.dimension.value} domain",
            )

    def lookup(domain_id: str, view_id: str, dimension: AxisDimension, owner: str) -> AxisDomain:
        domain = domains.get(domain_id)
        if domain is None or domain.view_id != view_id or domain.dimension is not dimension:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_UNKNOWN,
                f"{owner} references {domain_id!r}, which is not a {dimension.value} domain "
                f"of view {view_id!r}",
            )
        return domain

    # Attachments.
    visuals = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        bound = (attachment.x_domain_id, attachment.y_domain_id)
        if bound == (None, None):
            continue
        owner = f"attachment of visual {attachment.visual_id!r}"
        view_id = attachment.view_id
        if view_id is None or not isinstance(views.get(view_id), View2D):
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_UNKNOWN, f"{owner} binds a domain without a View2D"
            )
        for dimension, domain_id in zip((AxisDimension.X, AxisDimension.Y), bound):
            if domain_id is not None:
                lookup(domain_id, view_id, dimension, owner)
        visual = visuals.get(attachment.visual_id)
        space = getattr(visual, "coordinate_space", None)
        if space is None or getattr(space, "value", space) != "data":
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_INVALID,
                f"{owner}: only DATA visuals bind to a twin domain",
            )

    # Guides.
    extras: dict[tuple[str, AxisDimension], list[str]] = {}
    for domain in domains.values():
        extras.setdefault((domain.view_id, domain.dimension), []).append(f"twin {domain.id!r}")
    twin_guides: dict[str, str] = {}
    sides: dict[tuple[str, AxisSide], str] = {}
    axes2_views = {domain.view_id for domain in domains.values()} | {
        guide.view_id for guide in scene.axis_guides if guide_uses_axes2(guide)
    }
    checked: list[AxisGuide] = []
    for guide in scene.axis_guides:
        view = views.get(guide.view_id)
        if view is None:
            continue  # the scene's own guide validation names the unknown view
        allowed = SIDES_BY_DIMENSION[guide.dimension]
        if guide.side not in allowed:
            raise Axes2Error(
                Axes2DiagnosticCode.SIDE_INVALID,
                f"axis guide {guide.id!r}: a {guide.dimension.value} guide sits on "
                f"{' or '.join(s.value for s in allowed)}, not {guide.side.value}",
            )
        guide_domain = (
            lookup(guide.domain_id, view.id, guide.dimension, f"axis guide {guide.id!r}")
            if guide.domain_id is not None
            else None
        )
        if guide.converter is not None:
            extras.setdefault((view.id, guide.dimension), []).append(f"secondary {guide.id!r}")
            if (
                guide.tick_spec.kind not in _SECONDARY_TICK_KINDS
                or guide.tick_spec.minor
                or guide.tick_spec.label_format is not None
            ):
                raise Axes2Error(
                    Axes2DiagnosticCode.CONVERTER_INVALID,
                    f"axis guide {guide.id!r}: a secondary axis takes auto-linear, explicit "
                    "or no ticks, without minor ticks",
                )
        elif guide_domain is not None:
            if guide_domain.id in twin_guides:
                raise Axes2Error(
                    Axes2DiagnosticCode.DOMAIN_LIMIT,
                    f"twin domain {guide_domain.id!r} has more than one guide "
                    f"({twin_guides[guide_domain.id]!r}, {guide.id!r})",
                )
            twin_guides[guide_domain.id] = guide.id
            validate_guide_ticks_for_scale(guide, guide_domain.scale)
        checked.append(guide)
    for (view_id, dimension), names in extras.items():
        if len(names) > 1:
            raise Axes2Error(
                Axes2DiagnosticCode.DOMAIN_LIMIT,
                f"view {view_id!r} has {len(names)} extra {dimension.value} axes "
                f"({', '.join(names)}); v1 allows one: a twin or a secondary",
            )
    for guide in checked:
        side_key = (guide.view_id, guide.side)
        # One axis per side on every view that uses AXES-2; other views keep their rules.
        if side_key in sides and guide.view_id in axes2_views:
            raise Axes2Error(
                Axes2DiagnosticCode.SIDE_DUPLICATE,
                f"axis guides {sides[side_key]!r} and {guide.id!r} both use the "
                f"{guide.side.value} side of view {guide.view_id!r}",
            )
        sides.setdefault(side_key, guide.id)
    # A twin without a guide still owns the side its native axis takes.
    for domain in domains.values():
        if domain.id in twin_guides:
            continue
        primary = next(
            (
                g
                for g in scene.axis_guides
                if g.view_id == domain.view_id
                and g.dimension is domain.dimension
                and not is_extra_guide(g)
            ),
            None,
        )
        side = (
            opposite_side(primary.side)
            if primary is not None
            else default_side(domain.dimension, extra=True)
        )
        if (domain.view_id, side) in sides:
            raise Axes2Error(
                Axes2DiagnosticCode.SIDE_DUPLICATE,
                f"twin domain {domain.id!r} needs the {side.value} side of view "
                f"{domain.view_id!r}, which {sides[(domain.view_id, side)]!r} uses",
            )


def scene_uses_axes2(scene: Scene) -> bool:
    return bool(scene.axis_domains) or any(guide_uses_axes2(g) for g in scene.axis_guides)


def axes2_required_capabilities(scene: Scene) -> tuple[str, ...]:
    """Capability ids a scene needs (F7), in a stable order."""
    needed = []
    if scene.axis_domains or any(
        a.x_domain_id is not None or a.y_domain_id is not None for a in scene.attachments
    ):
        needed.append(VIEW2D_MULTI_AXIS_CAPABILITY)
    if any(g.converter is not None for g in scene.axis_guides):
        needed.append(VIEW2D_SECONDARY_AXIS_CAPABILITY)
    if (
        any(
            g.side in (AxisSide.TOP, AxisSide.RIGHT) or is_extra_guide(g) for g in scene.axis_guides
        )
        or scene.axis_domains
    ):
        needed.append(GUIDE_AXIS_SIDES_CAPABILITY)
    return tuple(needed)


_MISSING_CODE = {
    VIEW2D_MULTI_AXIS_CAPABILITY: Axes2DiagnosticCode.MULTI_AXIS_NOT_SUPPORTED,
    VIEW2D_SECONDARY_AXIS_CAPABILITY: Axes2DiagnosticCode.SECONDARY_AXIS_NOT_SUPPORTED,
    GUIDE_AXIS_SIDES_CAPABILITY: Axes2DiagnosticCode.AXIS_SIDE_NOT_SUPPORTED,
}


def negotiate_axes2_capabilities(scene: Scene, advertised: Iterable[str]) -> tuple[str, ...]:
    """Named refusals for every capability the scene needs and the adapter lacks."""
    have = set(advertised)
    return tuple(
        f"{_MISSING_CODE[cap].value}: backend lacks {cap}"
        for cap in axes2_required_capabilities(scene)
        if cap not in have
    )


def converter_guide_hidden_diagnostic(guide: AxisGuide) -> str:
    """The approved partial-range diagnostic: no ticks where the converter is undefined."""
    return (
        f"{Axes2DiagnosticCode.CONVERTER_UNDEFINED_RANGE.value}: secondary guide {guide.id!r} "
        "ticks only the widest piece of the parent's visible range on which its converter is "
        "defined (spine and label stay)"
    )
