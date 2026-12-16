"""ARCH-AXES-2 stage 5 in the Matplotlib reference adapter.

- Twin-bound DATA positions are mapped into the primary domain in float64 by the core
  ``domain_to_primary`` rule, into new arrays (producer arrays are never touched), so twin and
  primary visuals keep one Matplotlib axes and one attachment z-order.
- Twin and secondary guides are Matplotlib secondary axes on their side, with GSP-resolved ticks
  (``resolve_ticks`` over the twin range or the converted parent range). A secondary guide is
  hidden while its converter is undefined on the parent's visible range.
- Primary guides take the top or right side through Matplotlib's own tick and label positions.
- Extra-guide grid lines (GSP-SCENE-037) are ordinary host-axes lines at the converted primary
  positions of the guide's major ticks, ranked after the primary grids in native add order.
- Queries on twin-bound visuals report twin units; navigation updates every twin by the shared
  F6 rule from the source view, so repeated pans do not drift.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from gsp_matplotlib._text_markup import text_kwargs
from gsp.protocol import (
    LINEAR_SCALE,
    Axes2DiagnosticCode,
    AxisDimension,
    AxisDomain,
    AxisGuide,
    AxisScaleKind,
    PointVisual,
    QueryResult,
    View2D,
    VisualFamily,
    converter_guide_hidden_diagnostic,
    domain_to_primary,
    guide_uses_axes2,
    is_extra_guide,
    navigate_axis_domains,
    primary_to_domain,
    scene_uses_axes2,
    TickSpec,
    TickSpecKind,
    secondary_guide_range,
    secondary_guide_tick_piece,
)

_PLAN_ATTR = "_gsp_axes2_plan"
_FIELD = Axes2DiagnosticCode.AXES2_FIELD_UNSUPPORTED.value


@dataclass
class Axes2Plan:
    """AXES-2 lowering of one View2D panel."""

    view: View2D  # source view: the maps below are invariant under navigation (F6)
    domains: tuple[AxisDomain, ...]
    extra_guides: tuple[AxisGuide, ...]
    bindings: dict[str, tuple[AxisDomain | None, AxisDomain | None]]
    secondary_axes: dict[str, Any] = field(default_factory=dict)
    # z_order of every attachment of the view, and each extra guide's grid tie rank.
    z_orders: tuple[int, ...] = ()
    grid_ranks: dict[str, int] = field(default_factory=dict)
    grid_lines: dict[str, list[Any]] = field(default_factory=dict)
    # Secondary guides currently drawn in partial-range mode (converter undefined somewhere).
    hidden: set[str] = field(default_factory=set)
    diagnostics: list[str] = field(default_factory=list)


def refuse_unrealized_axes2(scene: Any, *, consumed_layout: bool) -> None:
    """Refuse, by name, the AXES-2 fields the reference does not draw."""
    if not scene_uses_axes2(scene):
        return
    if consumed_layout:
        raise ValueError(
            f"{_FIELD}: twin domains, top/right sides and secondary axes need "
            "adapter-resolved layout, not a consumed layout snapshot"
        )
    if scene.figure_layers:
        raise ValueError(f"{_FIELD}: figure layers draw no axis guides")
    for guide in scene.axis_guides:
        if not is_extra_guide(guide):
            continue
        if guide.tick_spec.minor is not None or guide.tick_spec.minor_visible:
            raise ValueError(f"{_FIELD}: minor ticks on extra axis guide {guide.id!r}")
        if guide.style.tick_dash is not None:
            raise ValueError(f"{_FIELD}: dashed ticks on extra axis guide {guide.id!r}")


def plan_axes2(scene: Any, view: View2D | None) -> Axes2Plan | None:
    """The AXES-2 plan of one panel view, or None for ordinary 2D views."""
    if view is None:
        return None
    domains = tuple(d for d in scene.axis_domains if d.view_id == view.id)
    guides = tuple(g for g in scene.axis_guides if g.view_id == view.id)
    if not domains and not any(guide_uses_axes2(g) for g in guides):
        return None
    by_id = {d.id: d for d in domains}
    bindings: dict[str, tuple[AxisDomain | None, AxisDomain | None]] = {}
    for attachment in scene.attachments:
        if attachment.view_id != view.id:
            continue
        if attachment.x_domain_id is None and attachment.y_domain_id is None:
            continue
        bindings[attachment.visual_id] = (
            by_id.get(attachment.x_domain_id) if attachment.x_domain_id else None,
            by_id.get(attachment.y_domain_id) if attachment.y_domain_id else None,
        )
    # Native add order: one axis per twin domain (its guide, if any), then each secondary
    # guide. At one grid_z_order, extra grids draw after the primaries in this order.
    added: list[str | None] = [
        next((g.id for g in guides if g.domain_id == d.id and g.converter is None), None)
        for d in domains
    ]
    added += [g.id for g in guides if g.converter is not None]
    return Axes2Plan(
        view=view,
        domains=domains,
        extra_guides=tuple(g for g in guides if is_extra_guide(g)),
        bindings=bindings,
        z_orders=tuple(a.z_order for a in scene.attachments if a.view_id == view.id),
        grid_ranks={gid: rank for rank, gid in enumerate(added) if gid is not None},
    )


def install_axes2(axes: Any, plan: Axes2Plan | None) -> None:
    setattr(axes, _PLAN_ATTR, plan)


def axes2_plan(axes: Any) -> Axes2Plan | None:
    return getattr(axes, _PLAN_ATTR, None)


def to_primary_positions(axes: Any, visual: Any, positions: np.ndarray) -> np.ndarray:
    """DATA positions of a twin-bound visual in primary-domain values (new array)."""
    plan = axes2_plan(axes)
    binding = plan.bindings.get(visual.id) if plan is not None else None
    if binding is None:
        return positions
    assert plan is not None
    out = np.array(positions, dtype=np.float64, copy=True)
    for column, domain in enumerate(binding):
        if domain is not None:
            out[:, column] = domain_to_primary(plan.view, domain, out[:, column])
    return out


def lower_query_visual(axes: Any, visual: Any) -> Any:
    """The visual a query evaluates: twin positions mapped into the primary domain."""
    plan = axes2_plan(axes)
    if plan is None or visual.id not in plan.bindings or isinstance(visual, PointVisual):
        # Point hits use the native marker evaluator, which already reports source units.
        return visual
    return replace(visual, positions=to_primary_positions(axes, visual, visual.positions))


def query_result_in_domain_units(axes: Any, result: QueryResult) -> QueryResult:
    """Report a hit on a twin-bound visual in its own domain units (Q1)."""
    plan = axes2_plan(axes)
    if plan is None or result.visual_id not in plan.bindings:
        return result
    if result.visual_family is VisualFamily.POINT:
        return result  # native marker evaluator: already in the visual's own units
    binding = plan.bindings[result.visual_id]

    def back(pair: tuple[float, float] | None) -> tuple[float, float] | None:
        if pair is None:
            return None
        values = [float(pair[0]), float(pair[1])]
        for column, domain in enumerate(binding):
            if domain is not None:
                values[column] = float(primary_to_domain(plan.view, domain, values[column]))
        return (values[0], values[1])

    return replace(result, data_coordinate=back(result.data_coordinate))


def guide_axes(axes: Any, guide: AxisGuide) -> Any:
    """The Matplotlib axes that draws a guide (its secondary axes for an extra guide)."""
    plan = axes2_plan(axes)
    if plan is not None and guide.id in plan.secondary_axes:
        return plan.secondary_axes[guide.id]
    return axes


def _functions(
    plan: Axes2Plan, guide: AxisGuide
) -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    domains = {d.id: d for d in plan.domains}
    parent = domains.get(guide.domain_id) if guide.domain_id is not None else None
    view = plan.view
    if guide.converter is None:
        assert parent is not None

        def twin_forward(values: Any) -> Any:
            return primary_to_domain(view, parent, np.asarray(values, dtype=np.float64))

        def twin_inverse(values: Any) -> Any:
            return domain_to_primary(view, parent, np.asarray(values, dtype=np.float64))

        return twin_forward, twin_inverse
    converter = guide.converter

    def forward(values: Any) -> Any:
        array = np.asarray(values, dtype=np.float64)
        if parent is not None:
            array = primary_to_domain(view, parent, array)
        return converter.forward(array)

    def inverse(values: Any) -> Any:
        array = converter.inverse(np.asarray(values, dtype=np.float64))
        return domain_to_primary(view, parent, array) if parent is not None else array

    return forward, inverse


def render_extra_guides(axes: Any, view: View2D) -> list[str]:
    """Draw the twin and secondary guides of the installed plan; return diagnostics."""
    plan = axes2_plan(axes)
    if plan is None:
        return []
    update_extra_guides(axes, view)
    return list(plan.diagnostics)


def _create_secondary_axes(
    axes: Any, plan: Axes2Plan, guide: AxisGuide, *, identity: bool = False
) -> Any:
    import math

    from .guides import _apply_tick_style, _axis_label_kwargs, _dash_spine, _style_spine

    # Partial-range mode places GSP ticks at primary positions on an identity axis, because
    # Matplotlib cannot hold a secondary transform across the converter's singularity.
    functions = None if identity else _functions(plan, guide)
    location = guide.side.value
    label_kwargs = _axis_label_kwargs(axes, guide)
    if guide.dimension is AxisDimension.X:
        sec = axes.secondary_xaxis(location, functions=functions)
        axis_name = "x"
        sec.xaxis.set_label_position(location)
        sec.set_xlabel(guide.label_text or "", **label_kwargs, **text_kwargs(guide.label_markup))
    else:
        sec = axes.secondary_yaxis(location, functions=functions)
        axis_name = "y"
        sec.yaxis.set_label_position(location)
        sec.set_ylabel(guide.label_text or "", **label_kwargs, **text_kwargs(guide.label_markup))
    sec.set_gid(f"{guide.id}:secondary-axis")
    _apply_tick_style(sec, axis_name, guide.style)  # type: ignore[arg-type]
    sec.tick_params(
        axis=axis_name,
        **{location: guide.tick_marks_visible, f"label{location}": guide.tick_labels_visible},
    )
    if guide.tick_label_rotation_rad and axis_name == "x":
        sec.tick_params(
            axis="x",
            labelrotation=math.degrees(guide.tick_label_rotation_rad),
            rotation_mode="default" if guide.tick_label_rotation_centered else "xtick",
        )
    sec.spines[location].set_visible(guide.spine_visible)
    _dash_spine(sec, location, guide.style.spine_dash)
    _style_spine(sec, location, guide.style)
    return sec


def update_extra_guides(axes: Any, view: View2D) -> None:
    """Create or update extra guides for the current ``view``.

    A secondary guide whose converter is undefined somewhere on the parent's visible range
    keeps its spine and label; its ticks cover only the widest valid piece of that range, at
    least ``CONVERTER_SINGULAR_EXCLUSION_PX`` away from each singular parent value (ARCH-AXES-2
    "reciprocal across zero", the native AX2-04 policy), with one diagnostic per transition.
    """
    from matplotlib.ticker import NullFormatter

    from .guides import _resolve_guide_ticks

    plan = axes2_plan(axes)
    if plan is None or view.id != plan.view.id:
        return
    domains = (
        plan.domains if view == plan.view else navigate_axis_domains(plan.view, view, plan.domains)
    )
    by_id = {d.id: d for d in domains}
    for guide in plan.extra_guides:
        if guide.converter is None:
            domain = by_id[guide.domain_id or ""]
            scale = domain.scale
            shown: tuple[float, float] | None = domain.range
        else:
            scale = _secondary_tick_scale(view, guide, by_id)
            shown = secondary_guide_range(view, guide, domains)
            if shown is not None and scale.kind is AxisScaleKind.LOG and min(shown) <= 0.0:
                scale = LINEAR_SCALE
        sec = plan.secondary_axes.get(guide.id)
        partial = shown is None
        if partial and guide.id not in plan.hidden:
            plan.diagnostics.append(converter_guide_hidden_diagnostic(guide))
        if partial != (guide.id in plan.hidden) and sec is not None:
            sec.remove()  # switch between converter and identity transforms
            del plan.secondary_axes[guide.id]
            sec = None
        if partial:
            plan.hidden.add(guide.id)
        else:
            plan.hidden.discard(guide.id)
        if sec is None:
            sec = plan.secondary_axes[guide.id] = _create_secondary_axes(
                axes, plan, guide, identity=partial
            )
        sec.set_visible(guide.visible)
        if not guide.visible:
            _update_extra_grid(axes, plan, guide, view, ())
            continue
        axis = sec.xaxis if guide.dimension is AxisDimension.X else sec.yaxis
        set_ticks = sec.set_xticks if guide.dimension is AxisDimension.X else sec.set_yticks
        if shown is None:
            values, labels = _partial_range_ticks(axes, view, guide, by_id, axis)
            set_ticks(values, labels=labels)
            primary = np.asarray(values, dtype=np.float64)  # identity axis: primary units
        else:
            ticks = _resolve_guide_ticks(axis, scale, _secondary_tick_guide(guide, scale), shown)
            set_ticks(ticks.values, labels=ticks.labels)
            with np.errstate(all="ignore"):
                primary = np.asarray(
                    _functions(plan, guide)[1](np.asarray(ticks.values, dtype=np.float64)),
                    dtype=np.float64,
                )
        set_ticks((), minor=True)
        axis.set_minor_formatter(NullFormatter())
        _update_extra_grid(axes, plan, guide, view, primary)


def _extra_grid_zorder(plan: Axes2Plan, guide: AxisGuide) -> float:
    """Matplotlib zorder of an extra guide's grid lines (GSP-SCENE-037).

    The primary grids sit at ``grid_z_order + 0.25`` (x) and ``+ 0.5`` (y); extra grids take
    the rest of the band up to the next integer, in native add order, so ties draw x, y,
    then the extra axes, as Datoviz does. Without a placement the grid sits below every
    attached visual, like the primary grid.
    """
    rank = plan.grid_ranks.get(guide.id, 0)
    offset = 0.5 + 0.5 * (rank + 1) / (len(plan.grid_ranks) + 1)
    if guide.grid_z_order is not None:
        return guide.grid_z_order + offset
    return (min(plan.z_orders) if plan.z_orders else 0) - 1 + offset


def _update_extra_grid(
    axes: Any, plan: Axes2Plan, guide: AxisGuide, view: View2D, primary: Any
) -> None:
    """Draw an extra guide's major grid lines at primary positions on the host axes."""
    import matplotlib
    from matplotlib.lines import Line2D

    from .guides import _grid_kwargs, unscaled_dashes

    for line in plan.grid_lines.pop(guide.id, []):
        line.remove()
    if not (guide.grid_visible and guide.visible):
        return
    x = guide.dimension is AxisDimension.X
    lo, hi = sorted(view.x_range if x else view.y_range)
    tol = 1e-9 * max(hi - lo, 1e-300)
    positions = [
        float(p) for p in np.asarray(primary, dtype=np.float64) if lo - tol <= p <= hi + tol
    ]
    kwargs: dict[str, Any] = {
        "color": matplotlib.rcParams["grid.color"],
        "linewidth": matplotlib.rcParams["grid.linewidth"],
        "linestyle": matplotlib.rcParams["grid.linestyle"],
    }
    style = _grid_kwargs(axes, guide.style)
    if "color" not in style:
        kwargs["alpha"] = matplotlib.rcParams["grid.alpha"]
    kwargs.update(style)
    zorder = _extra_grid_zorder(plan, guide)
    transform = axes.get_xaxis_transform() if x else axes.get_yaxis_transform()
    lines = []
    with unscaled_dashes():
        for p in positions:
            line = Line2D(
                [p, p] if x else [0.0, 1.0],
                [0.0, 1.0] if x else [p, p],
                transform=transform,
                zorder=zorder,
                **kwargs,
            )
            line.set_clip_path(axes.patch)
            axes.add_artist(line)
            lines.append(line)
    plan.grid_lines[guide.id] = lines


def _secondary_tick_scale(view: View2D, guide: AxisGuide, domains: dict[str, AxisDomain]) -> Any:
    """The parent's scale when it selects secondary ticks (LOG), else linear (AX2-02)."""
    parent = domains.get(guide.domain_id or "")
    if parent is not None:
        scale = parent.scale
    else:
        scale = view.x_scale if guide.dimension is AxisDimension.X else view.y_scale
    return scale if scale.kind is AxisScaleKind.LOG else LINEAR_SCALE


def _secondary_tick_guide(guide: AxisGuide, scale: Any) -> AxisGuide:
    """Automatic secondary ticks over a log parent are Matplotlib's base-10 log ticks."""
    if scale.kind is AxisScaleKind.LOG and guide.tick_spec.kind is TickSpecKind.AUTO_LINEAR_NICE_V0:
        return replace(guide, tick_spec=TickSpec.auto_log(minor_visible=False))
    return guide


def _partial_range_ticks(
    axes: Any, view: View2D, guide: AxisGuide, domains: dict[str, AxisDomain], axis: Any
) -> tuple[list[float], list[str]]:
    """Primary positions and labels of GSP ticks on the widest valid parent piece."""
    from .guides import _px_to_points, _resolve_guide_ticks

    converter = guide.converter
    assert converter is not None
    dim = 0 if guide.dimension is AxisDimension.X else 1
    parent = domains.get(guide.domain_id or "")
    other = view.y_range[0] if dim == 0 else view.x_range[0]

    def to_primary(values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        return domain_to_primary(view, parent, array) if parent is not None else array

    def to_px(primary: float) -> float:
        point = (primary, other) if dim == 0 else (other, primary)
        return float(axes.transData.transform(point)[dim])

    # Display px per logical px of this figure; the plot side in logical px.
    per_px = _px_to_points(axes, 1.0) * float(axes.figure.dpi) / 72.0
    bbox = axes.get_window_extent()
    extent_px = float(bbox.width if dim == 0 else bbox.height) / per_px
    piece = secondary_guide_tick_piece(
        view, guide, tuple(domains.values()), plot_extent_px=extent_px
    )
    if piece is None:
        return [], []  # no valid piece: the spine (and label) only
    lo, hi = piece
    shown = converter.map_interval((lo, hi))
    if shown is None:
        return [], []
    ticks = _resolve_guide_ticks(axis, LINEAR_SCALE, guide, shown)
    positions = converter.inverse(np.asarray(ticks.values, dtype=np.float64))
    tol = 1e-9 * max(hi - lo, 1e-300)
    values: list[float] = []
    labels: list[str] = []
    for position, label in zip(positions, ticks.labels, strict=True):
        # Margin ticks past the piece would land next to the singular value: dropped.
        if lo - tol <= position <= hi + tol:
            values.append(float(to_primary([position])[0]))
            labels.append(label)
    if parent is not None:
        limits = parent.range
    else:
        limits = view.x_range if dim == 0 else view.y_range
    # Trimmed ends sit next to a singular value; label culling keeps ticks away from them.
    cuts = [to_px(float(to_primary([end])[0])) for end in (lo, hi) if end not in limits]
    return _cull_crowded_labels(axes, guide, values, labels, cuts, to_px)


def _cull_crowded_labels(
    axes: Any,
    guide: AxisGuide,
    values: list[float],
    labels: list[str],
    cuts: list[float],
    to_px: Callable[[float], float],
) -> tuple[list[float], list[str]]:
    """Drop ticks whose labels would overlap, keeping those farthest from a singularity.

    Near a singular parent value the converted range grows without bound, so evenly spaced
    secondary values crowd together on screen; Matplotlib's own label spacing is the bound.
    """
    import matplotlib

    from .guides import _px_to_points

    if guide.style.tick_label_font_size_px is not None:
        size_pt = _px_to_points(axes, guide.style.tick_label_font_size_px)
    else:
        rc_size = (
            matplotlib.rcParams["xtick.labelsize"]
            if guide.dimension is AxisDimension.X
            else matplotlib.rcParams["ytick.labelsize"]
        )
        size_pt = matplotlib.font_manager.FontProperties(size=rc_size).get_size_in_points()
    size_px = size_pt * float(axes.figure.dpi) / 72.0
    horizontal = guide.dimension is AxisDimension.X
    positions = [to_px(value) for value in values]

    def extent(label: str) -> float:
        return 0.6 * size_px * len(label) if horizontal else 1.2 * size_px

    order = sorted(
        range(len(values)),
        key=lambda i: -min((abs(positions[i] - cut) for cut in cuts), default=0.0),
    )
    kept: list[int] = []
    for index in order:
        if all(
            abs(positions[index] - positions[other])
            >= (extent(labels[index]) + extent(labels[other])) / 2.0 + 0.5 * size_px
            for other in kept
        ):
            kept.append(index)
    kept.sort(key=lambda i: values[i])
    return [values[i] for i in kept], [labels[i] for i in kept]


__all__ = [
    "Axes2Plan",
    "axes2_plan",
    "guide_axes",
    "install_axes2",
    "lower_query_visual",
    "plan_axes2",
    "query_result_in_domain_units",
    "refuse_unrealized_axes2",
    "render_extra_guides",
    "to_primary_positions",
    "update_extra_guides",
]
