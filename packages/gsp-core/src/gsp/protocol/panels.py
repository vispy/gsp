"""Panel and View2D protocol models."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

from .coord_transforms import (
    CoordinateTransform,
    Interpolation,
    interpolation_value,
    projected_box_ratio,
    validate_view2d_projection,
)
from .guides import AxisDimension
from .ids import validate_id
from .layout import LogicalPixelRect, ResolvedLayoutSnapshot
from .scales import LINEAR_SCALE, AxisScale
from .transforms import TransformDiagnosticCode, ViewKind, validate_view2d_limits


class AspectPolicy(str, Enum):
    """2D view aspect policy.

    ``AUTO`` stretches the data limits over the whole resolved plot rectangle.
    ``EQUAL`` fixes the data aspect (GSP-SCENE-019): one y data unit spans
    ``View2D.data_aspect`` times the screen length of one x data unit.
    """

    AUTO = "auto"
    EQUAL = "equal"


class AspectAdjustable(str, Enum):
    """What a fixed-aspect View2D adjusts to honour its data aspect."""

    BOX = "box"
    DATALIM = "datalim"


class ClipScope(str, Enum):
    """Rectangular raster-clipping boundary for one visual attachment."""

    PLOT = "plot"
    PANEL = "panel"
    RENDER_TARGET = "render_target"


# GSP-SCENE-060: optional per-panel multisample render hint (contract C-ALPHA).
PANEL_MSAA_CAPABILITY = "panel.msaa.v1"
PANEL_MSAA_SAMPLE_COUNTS = (1, 4)
# Diagnostic prefix of the declared quality adaptation for an unhonoured hint.
PANEL_MSAA_ADAPTATION = "panel_msaa_single_sample"


@dataclass(frozen=True, slots=True)
class Panel:
    """Scene-scoped semantic panel identity.

    ``msaa_samples`` (GSP-SCENE-060) is an optional quality hint: 1 (the default, also
    what an absent field means) or 4 samples per pixel for 2D painter-order or opaque
    View3D content. It never changes which visuals draw, their order or their colours.
    """

    id: str
    msaa_samples: int = 1

    def __post_init__(self) -> None:
        validate_id(self.id)
        if isinstance(self.msaa_samples, bool) or not isinstance(self.msaa_samples, int):
            raise TypeError("msaa_samples must be an integer")
        if self.msaa_samples not in PANEL_MSAA_SAMPLE_COUNTS:
            raise ValueError(
                f"msaa_samples must be one of {PANEL_MSAA_SAMPLE_COUNTS}, got {self.msaa_samples}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to ``panel.schema.json``; the default sample count is left out."""
        data: dict[str, object] = {"id": self.id}
        if self.msaa_samples != 1:
            data["msaa_samples"] = self.msaa_samples
        return data

    @classmethod
    def from_dict(cls, data: object) -> Panel:
        """Deserialize a ``panel.schema.json`` object; an absent hint means 1 sample."""
        if not isinstance(data, dict):
            raise TypeError("Panel data must be a mapping")
        unknown = set(data) - {"id", "msaa_samples"}
        if unknown:
            raise ValueError(f"unknown Panel fields: {sorted(unknown)}")
        if "id" not in data:
            raise ValueError("Panel data requires an id")
        return cls(id=data["id"], msaa_samples=data.get("msaa_samples", 1))


@dataclass(frozen=True, slots=True)
class View2D:
    """Semantic 2D view attached to a panel: Cartesian, or projected (ARCH-XFORM-1)."""

    id: str
    panel_id: str
    x_range: tuple[float, float] = (-1.0, 1.0)
    y_range: tuple[float, float] = (-1.0, 1.0)
    aspect_policy: AspectPolicy = AspectPolicy.AUTO
    kind: ViewKind = ViewKind.VIEW2D_LINEAR
    data_aspect: float = 1.0
    aspect_adjustable: AspectAdjustable = AspectAdjustable.BOX
    aspect_anchor: tuple[float, float] = (0.5, 0.5)
    # GSP-SCENE-024: fixed plot-box height/width ratio, independent of the data
    # limits (Matplotlib set_box_aspect); placed by aspect_anchor.
    box_aspect: float | None = None
    # GSP-SCENE-029: per-axis scale applied to DATA before the affine view mapping.
    # Ranges stay in DATA units.
    x_scale: AxisScale = LINEAR_SCALE
    y_scale: AxisScale = LINEAR_SCALE
    # GSP-VIEW-013: straight RGBA fill of the plot area (Matplotlib's axes face),
    # painted below the grid and every attached visual; None leaves it unfilled.
    plot_background_rgba: tuple[float, float, float, float] | None = None
    # GSP-VIEW-022 (ARCH-XFORM-1): registry projection applied after the scales; required
    # iff kind is VIEW2D_PROJECTED, where x is the polar angle (radians) and y the radius.
    projection: CoordinateTransform | None = None

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.panel_id)
        if self.plot_background_rgba is not None:
            face = tuple(self.plot_background_rgba)
            if len(face) != 4 or not all(
                not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(v)
                and 0.0 <= v <= 1.0
                for v in face
            ):
                raise ValueError("View2D plot_background_rgba must be four values in [0, 1]")
            object.__setattr__(self, "plot_background_rgba", tuple(float(v) for v in face))
        if not isinstance(self.kind, ViewKind):
            try:
                object.__setattr__(self, "kind", ViewKind(self.kind))
            except ValueError as exc:
                raise ValueError(f"unknown View2D kind {self.kind!r}") from exc
        if self.projection is not None and not isinstance(self.projection, CoordinateTransform):
            raise TypeError("projection must be a CoordinateTransform or None")
        code = TransformDiagnosticCode.VIEW2D_ASPECT_UNSUPPORTED.value
        for name, enum in (
            ("aspect_policy", AspectPolicy),
            ("aspect_adjustable", AspectAdjustable),
        ):
            value = getattr(self, name)
            if not isinstance(value, enum):
                try:
                    object.__setattr__(self, name, enum(value))
                except ValueError as exc:
                    raise ValueError(f"{code}: unknown {name} {value!r}") from exc
        if isinstance(self.data_aspect, bool) or not isinstance(self.data_aspect, (int, float)):
            raise TypeError("data_aspect must be a real number")
        if not math.isfinite(self.data_aspect) or self.data_aspect <= 0.0:
            raise ValueError(f"{code}: data_aspect must be finite and positive")
        object.__setattr__(self, "data_aspect", float(self.data_aspect))
        anchor = tuple(self.aspect_anchor)
        if len(anchor) != 2 or not all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and 0.0 <= v <= 1.0
            for v in anchor
        ):
            raise ValueError(f"{code}: aspect_anchor must be two fractions in [0, 1]")
        object.__setattr__(self, "aspect_anchor", (float(anchor[0]), float(anchor[1])))
        if self.box_aspect is not None:
            if isinstance(self.box_aspect, bool) or not isinstance(self.box_aspect, (int, float)):
                raise TypeError("box_aspect must be a real number or None")
            if not math.isfinite(self.box_aspect) or self.box_aspect <= 0.0:
                raise ValueError(f"{code}: box_aspect must be finite and positive")
            object.__setattr__(self, "box_aspect", float(self.box_aspect))
            if (
                self.aspect_policy is AspectPolicy.EQUAL
                and self.aspect_adjustable is AspectAdjustable.BOX
            ):
                raise ValueError(
                    f"{code}: box_aspect with a fixed data aspect requires "
                    "aspect_adjustable=DATALIM"
                )
        if self.aspect_policy is AspectPolicy.AUTO and (
            self.data_aspect != 1.0
            or self.aspect_adjustable is not AspectAdjustable.BOX
            or (self.aspect_anchor != (0.5, 0.5) and self.box_aspect is None)
        ):
            raise ValueError(
                f"{code}: data_aspect, aspect_adjustable and aspect_anchor require "
                "aspect_policy=EQUAL (aspect_anchor also applies with box_aspect)"
            )
        validate_view2d_limits("x_range", self.x_range)
        validate_view2d_limits("y_range", self.y_range)
        for name in ("x_scale", "y_scale"):
            scale = getattr(self, name)
            if not isinstance(scale, AxisScale):
                raise TypeError(f"{name} must be an AxisScale")
            limits = self.x_range if name == "x_scale" else self.y_range
            if not all(scale.accepts_limit(value) for value in limits):
                raise ValueError(
                    f"{TransformDiagnosticCode.VIEW2D_SCALE_DOMAIN.value}: a {scale.kind.value} "
                    f"{name} needs positive range endpoints"
                )
        validate_view2d_projection(self)

    @property
    def fixed_aspect(self) -> bool:
        """Whether the view constrains its data aspect (GSP-SCENE-019)."""
        return self.aspect_policy is AspectPolicy.EQUAL

    @property
    def constrains_plot_box(self) -> bool:
        """Whether the plot rectangle or limits are resolved against the plot box."""
        return self.fixed_aspect or self.box_aspect is not None

    @property
    def projected(self) -> bool:
        """Whether a registry projection maps the scaled values (ARCH-XFORM-1)."""
        return self.kind is ViewKind.VIEW2D_PROJECTED

    @property
    def scaled_x_range(self) -> tuple[float, float]:
        """GSP-SCENE-029: x range in scaled space, where the view mapping is affine."""
        return _scaled(self.x_scale, self.x_range)

    @property
    def scaled_y_range(self) -> tuple[float, float]:
        """GSP-SCENE-029: y range in scaled space, where the view mapping is affine."""
        return _scaled(self.y_scale, self.y_range)

    def with_scaled_ranges(
        self, x_range: tuple[float, float] | None = None, y_range: tuple[float, float] | None = None
    ) -> View2D:
        """Return this view with ranges given in scaled space (converted back to DATA)."""
        changes = {}
        if x_range is not None:
            changes["x_range"] = _unscaled(self.x_scale, x_range)
        if y_range is not None:
            changes["y_range"] = _unscaled(self.y_scale, y_range)
        return replace(self, **changes)

    @property
    def xlim(self) -> tuple[float, float]:
        """S027 alias for the x data limits."""
        return self.x_range

    @property
    def ylim(self) -> tuple[float, float]:
        """S027 alias for the y data limits."""
        return self.y_range


def _scaled(scale: AxisScale, limits: tuple[float, float]) -> tuple[float, float]:
    if scale.is_linear:
        return limits
    return (scale.forward(limits[0]), scale.forward(limits[1]))


def _unscaled(scale: AxisScale, limits: tuple[float, float]) -> tuple[float, float]:
    if scale.is_linear:
        return (float(limits[0]), float(limits[1]))
    return (scale.inverse(limits[0]), scale.inverse(limits[1]))


@dataclass(frozen=True, slots=True)
class View2DLink:
    """GSP-SCENE-021: View2Ds that always show the same range in one dimension.

    ``view_ids`` names at least two distinct View2Ds. Navigation that changes the
    linked range of one view applies the same range to every other linked view;
    the other dimension of each view is unchanged.
    """

    id: str
    view_ids: tuple[str, ...]
    dimension: AxisDimension

    def __post_init__(self) -> None:
        validate_id(self.id)
        object.__setattr__(self, "view_ids", tuple(self.view_ids))
        for view_id in self.view_ids:
            validate_id(view_id)
        if len(self.view_ids) < 2 or len(set(self.view_ids)) != len(self.view_ids):
            raise ValueError("View2DLink requires at least two distinct view ids")
        if not isinstance(self.dimension, AxisDimension):
            object.__setattr__(self, "dimension", AxisDimension(self.dimension))

    @property
    def range_field(self) -> str:
        """The View2D range field this link shares."""
        return "x_range" if self.dimension is AxisDimension.X else "y_range"


def linked_view2d_updates(
    links: tuple[View2DLink, ...], views: dict[str, View2D], source: View2D
) -> tuple[View2D, ...]:
    """Views that must change so every link containing ``source`` shares its range."""
    updated: dict[str, View2D] = {}
    for link in links:
        if source.id not in link.view_ids:
            continue
        value = getattr(source, link.range_field)
        for view_id in link.view_ids:
            if view_id == source.id:
                continue
            current = updated.get(view_id, views[view_id])
            if getattr(current, link.range_field) != value:
                updated[view_id] = replace(current, **{link.range_field: value})
    return tuple(updated.values())


# GSP-SCENE-031: every visual of a 2D panel composites source-over in attachment
# order (z_order, then position in Scene.attachments), opaque and translucent alike.
SCENE_PAINT_ORDER_2D_CAPABILITY = "scene.paint_order_2d.v1"


def view2d_scale_capabilities(views: tuple[View2D, ...] | list[View2D]) -> tuple[str, ...]:
    """GSP-SCENE-029 capability ids an adapter must advertise to realize these views.

    Adapters compare them with ``LayoutCapability.view2d_scales`` and refuse a scene
    naming the missing id (``GSP_VIEW2D_UNSUPPORTED_SCALE``); they never draw linear.
    """
    needed = {
        scale.capability
        for view in views
        for scale in (view.x_scale, view.y_scale)
        if scale.capability is not None
    }
    return tuple(sorted(needed))


def fixed_aspect_box_ratio(view: View2D) -> float:
    """Height/width ratio of a plot rectangle that honours the view's data aspect."""
    if not view.fixed_aspect:
        raise ValueError("fixed_aspect_box_ratio requires aspect_policy=EQUAL")
    if view.projected:
        # GSP-VIEW-022: equal aspect over the tight projected box, not the (theta, r) ranges.
        return projected_box_ratio(view)
    x0, x1 = view.scaled_x_range
    y0, y1 = view.scaled_y_range
    return view.data_aspect * abs(y1 - y0) / abs(x1 - x0)


def plot_box_ratio(view: View2D) -> float | None:
    """Height/width ratio the plot rectangle must have, or None when unconstrained.

    ``box_aspect`` (GSP-SCENE-024) fixes the ratio directly; otherwise a BOX
    fixed-aspect view (GSP-SCENE-019) derives it from its data aspect and limits.
    """
    if view.box_aspect is not None:
        return view.box_aspect
    if view.fixed_aspect and view.aspect_adjustable is AspectAdjustable.BOX:
        return fixed_aspect_box_ratio(view)
    return None


def fixed_aspect_plot_rect(view: View2D, available: LogicalPixelRect) -> LogicalPixelRect:
    """Return the plot rectangle a View2D uses inside an available plot rectangle.

    ``available`` is the plot rectangle the adapter resolves without the aspect
    constraint (panel allocation minus guide reserves, top-left origin). Views
    without a ``plot_box_ratio`` use it unchanged. Others (BOX fixed aspect or
    ``box_aspect``) shrink exactly one dimension to that ratio and place the result by ``aspect_anchor``
    (fractions of the slack from the left and from the top).
    """
    if not isinstance(available, LogicalPixelRect):
        raise TypeError("available must be a LogicalPixelRect")
    ratio = plot_box_ratio(view)
    if ratio is None:
        return available
    if available.width <= 0.0 or available.height <= 0.0:
        raise ValueError("fixed aspect requires a non-empty available plot rectangle")
    width, height = available.width, available.height
    if height / width > ratio:
        height = width * ratio
    else:
        width = height / ratio
    fx, fy = view.aspect_anchor
    return LogicalPixelRect(
        available.x + fx * (available.width - width),
        available.y + fy * (available.height - height),
        width,
        height,
    )


def fixed_aspect_view_limits(view: View2D, plot: LogicalPixelRect) -> View2D:
    """Return the effective View2D shown in a resolved plot rectangle.

    DATALIM views expand exactly one axis about its centre, never shrinking either
    requested range, so that the data aspect holds for ``plot``; orientation
    (reversed limits) is preserved. Other views are returned unchanged.
    """
    if not isinstance(plot, LogicalPixelRect):
        raise TypeError("plot must be a LogicalPixelRect")
    if not view.fixed_aspect or view.aspect_adjustable is not AspectAdjustable.DATALIM:
        return view
    if plot.width <= 0.0 or plot.height <= 0.0:
        raise ValueError("fixed aspect requires a non-empty plot rectangle")
    # In scaled space (GSP-SCENE-029), like Matplotlib's apply_aspect on log axes.
    (x0, x1), (y0, y1) = view.scaled_x_range, view.scaled_y_range
    # Scaled units per pixel along each axis; the aspect needs y = x / data_aspect.
    x_per_px = abs(x1 - x0) / plot.width
    y_per_px = abs(y1 - y0) / plot.height
    target_y = x_per_px / view.data_aspect
    if math.isclose(target_y, y_per_px, rel_tol=1e-12):
        return view
    if target_y > y_per_px:
        half = 0.5 * target_y * plot.height * math.copysign(1.0, y1 - y0)
        centre = 0.5 * (y0 + y1)
        return view.with_scaled_ranges(y_range=(centre - half, centre + half))
    half = 0.5 * y_per_px * view.data_aspect * plot.width * math.copysign(1.0, x1 - x0)
    centre = 0.5 * (x0 + x1)
    return view.with_scaled_ranges(x_range=(centre - half, centre + half))


@dataclass(frozen=True, slots=True)
class VisualAttachment:
    """Place one visual in one panel and optional data view."""

    visual_id: str
    panel_id: str
    view_id: str | None = None
    z_order: int = 0
    visible: bool = True
    clip_scope: ClipScope = ClipScope.PLOT
    # ARCH-AXES-2 (GSP-VIEW-021): twin AxisDomain ids this DATA visual binds to; None keeps
    # the view's primary range for that dimension.
    x_domain_id: str | None = None
    y_domain_id: str | None = None
    # GSP-VIEW-023 (ARCH-XFORM-1): how edges follow a projection between consecutive
    # vertices; DATA needs a DATA visual on a View2D and has no effect on Cartesian views.
    interpolation: Interpolation = Interpolation.CHORD

    def __post_init__(self) -> None:
        validate_id(self.visual_id)
        object.__setattr__(self, "interpolation", interpolation_value(self.interpolation))
        validate_id(self.panel_id)
        if self.view_id is not None:
            validate_id(self.view_id)
        for domain_id in (self.x_domain_id, self.y_domain_id):
            if domain_id is not None:
                validate_id(domain_id)
        if isinstance(self.z_order, bool) or not isinstance(self.z_order, int):
            raise TypeError("z_order must be an integer")
        if not isinstance(self.visible, bool):
            raise TypeError("visible must be a bool")
        if isinstance(self.clip_scope, str):
            try:
                object.__setattr__(self, "clip_scope", ClipScope(self.clip_scope))
            except ValueError as exc:
                raise ValueError(
                    f"clip_scope must be one of {[scope.value for scope in ClipScope]}"
                ) from exc
        elif not isinstance(self.clip_scope, ClipScope):
            raise TypeError("clip_scope must be a ClipScope or its string value")


def resolved_attachment_clip_rect(
    attachment: VisualAttachment, snapshot: ResolvedLayoutSnapshot
) -> LogicalPixelRect:
    """Return the exact logical-pixel scissor selected by one attachment."""
    if not isinstance(attachment, VisualAttachment):
        raise TypeError("attachment must be a VisualAttachment")
    if not isinstance(snapshot, ResolvedLayoutSnapshot):
        raise TypeError("snapshot must be a ResolvedLayoutSnapshot")
    panel = snapshot.panel(attachment.panel_id)
    if attachment.clip_scope is ClipScope.PLOT:
        return panel.plot_rect_px
    if attachment.clip_scope is ClipScope.PANEL:
        return panel.panel_rect_px
    return LogicalPixelRect(
        0,
        0,
        snapshot.render_target.logical_width_px,
        snapshot.render_target.logical_height_px,
    )
