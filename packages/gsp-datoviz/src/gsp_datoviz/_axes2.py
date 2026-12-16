"""ARCH-AXES-2 stage 5: native Datoviz lowering of twin domains, axis sides and secondary axes.

GSP records (``AxisDomain``, ``VisualAttachment.x_domain_id``/``y_domain_id``, ``AxisGuide``
``side``/``domain_id``/``converter``) map onto the native AXES-2 API of Datoviz ``b103249f2``:

- a twin domain is ``dvz_panel_add_axis`` with ``DVZ_AXIS_ROLE_TWIN`` (domain index 1), then
  ``dvz_panel_set_scale_at`` and ``dvz_panel_set_domain_at``; DATA attachments bind to it with
  ``DvzVisualAttachDesc.domain_x``/``domain_y`` and keep their source positions;
- a secondary guide is ``DVZ_AXIS_ROLE_SECONDARY`` with a ``DvzAxisConvertDesc`` built from the
  closed GSP step chain; native code places each tick ``t`` at the parent value ``inverse(t)``
  and hides the guide while the converter is undefined on the visible range;
- sides go through ``DvzAxisDesc.side`` and ``dvz_axis_set_side``; native reserve bands follow.

Navigation stays shared: every twin domain of a view follows the view by the core F6 rule
(``navigate_axis_domains``), applied from the scene's base view so repeated pans do not drift.
Capabilities are probed from exported symbols, record sizes and a GPU-free converter round
trip; an older runtime advertises nothing and AXES-2 scenes are refused by name.
"""

from __future__ import annotations

import ctypes
import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ContextManager

import numpy as np
from gsp.protocol import (
    AXES2_CAPABILITIES,
    AxisDimension,
    AxisDomain,
    AxisGuide,
    AxisScaleKind,
    AxisSide,
    Axes2DiagnosticCode,
    ConverterStepKind,
    ImageVisual,
    SphereVisual,
    TickSpecKind,
    View2D,
    AxisConverter,
    ConverterStep,
    converter_guide_hidden_diagnostic,
    default_side,
    guide_uses_axes2,
    is_extra_guide,
    navigate_axis_domains,
    negotiate_axes2_capabilities,
    opposite_side,
    scene_uses_axes2,
    secondary_guide_range,
)

from ._grid_order import apply_grid_paint, native_grid_cuts
from ._label_position import AXIS_SETTER, apply_position, require_position
from ._text_markup import set_axis_label_markup
from ._probe_runtime import probe_runtime
from ._state import DatovizV04Unsupported
from .native_api import _ctypes_pointer_arg, _is_null_handle, _require_datoviz_success

if TYPE_CHECKING:
    from gsp import Scene

    from .protocol_renderer import DatovizV04ProtocolRenderer


NATIVE_AXES2_SYMBOLS = (
    "dvz_axis_desc",
    "dvz_axis_convert_desc",
    "dvz_panel_add_axis",
    "dvz_axis_domain_index",
    "dvz_axis_set_side",
    "dvz_axis_convert_forward",
    "dvz_axis_convert_inverse",
    "dvz_panel_set_domain_at",
    "dvz_panel_set_scale_at",
    "dvz_panel_visible_domain_at",
    "dvz_axis_set_visible",
    "dvz_axis_set_label",
    "dvz_axis_set_ticks",
    "dvz_axis_clear_ticks",
)
NATIVE_AXES2_CONSTANTS = (
    "DVZ_AXIS_ROLE_TWIN",
    "DVZ_AXIS_ROLE_SECONDARY",
    "DVZ_AXIS_SIDE_BOTTOM",
    "DVZ_AXIS_SIDE_TOP",
    "DVZ_AXIS_SIDE_LEFT",
    "DVZ_AXIS_SIDE_RIGHT",
    "DVZ_AXIS_CONVERT_AFFINE",
    "DVZ_AXIS_CONVERT_RECIPROCAL",
    "DVZ_AXIS_CONVERT_LOG10",
    "DVZ_AXIS_CONVERT_EXP10",
)
# Record sizes of the matched b103249f2 ABI (x86_64); a mismatch means a different ABI.
NATIVE_AXES2_RECORD_SIZES = (
    ("DvzAxisDesc", 136),
    ("DvzAxisConvertDesc", 112),
    ("DvzAxisConvertStep", 24),
    ("DvzVisualAttachDesc", 40),
)
NATIVE_AXES2_RECORD_FIELDS = (
    ("DvzAxisDesc", ("dim", "role", "side", "parent_domain", "convert")),
    ("DvzAxisConvertDesc", ("step_count", "steps")),
    ("DvzVisualAttachDesc", ("domain_x", "domain_y")),
)
# Qualification gate. The independent native audit of b103249f2 (AX2-01..09) is fixed at
# native checkpoint 2 (f2ecc3d7d). Its ABI is checked by layout (field presence alone is not
# enough): DvzTextPlacement grows 72 -> 80 bytes with domain_x@68/domain_y@72 (AX2-01), and
# DvzGuideLayout/DvzGuideHit grow 208 -> 224 bytes with the appended axis identity (AX2-09).
# The GPU-free behaviour probe then checks the AX2-01 placement contract. Paired tick, pixel,
# pick, navigation and reserve proofs live in the native tests (GSP_NATIVE_AXIS_QUALIFICATION).
NATIVE_AXES2_QUALIFICATION_LAYOUT = (
    ("DvzTextPlacement", 80, (("domain_x", 68), ("domain_y", 72))),
    ("DvzGuideLayout", 224, (("axis_role", None), ("axis_side", None), ("axis_domain", None))),
    ("DvzGuideHit", 224, (("axis_role", None), ("axis_side", None), ("axis_domain", None))),
)
NATIVE_TEXT_PLACEMENT_SIZE_V0 = 72
NATIVE_SECONDARY_DOMAIN_INDEX = 0xFFFFFFFF
_MAX_STEPS = 4

_SIDE_CONSTANTS = {
    AxisSide.BOTTOM: "DVZ_AXIS_SIDE_BOTTOM",
    AxisSide.TOP: "DVZ_AXIS_SIDE_TOP",
    AxisSide.LEFT: "DVZ_AXIS_SIDE_LEFT",
    AxisSide.RIGHT: "DVZ_AXIS_SIDE_RIGHT",
}
_STEP_CONSTANTS = {
    ConverterStepKind.AFFINE: "DVZ_AXIS_CONVERT_AFFINE",
    ConverterStepKind.RECIPROCAL: "DVZ_AXIS_CONVERT_RECIPROCAL",
    ConverterStepKind.LOG10: "DVZ_AXIS_CONVERT_LOG10",
    ConverterStepKind.EXP10: "DVZ_AXIS_CONVERT_EXP10",
}
# One converter per registry step kind, with off-domain samples; the probe compares the
# native forward/inverse with the GSP float64 reference (NaN positions included).
_PROBE_CONVERTERS = (
    AxisConverter((ConverterStep.affine(math.pi / 180.0, 0.25),)),
    AxisConverter((ConverterStep.reciprocal(2.0),)),
    AxisConverter((ConverterStep.log10(),)),
    AxisConverter((ConverterStep.exp10(),)),
    AxisConverter((ConverterStep.affine(1.8, 32.0), ConverterStep.reciprocal(1.0))),
)
_PROBE_VALUES = (-2.0, 0.0, 0.5, 1.0, 3.0, 90.0)


# ---------------------------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------------------------


def datoviz_axes2_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Why this runtime does not realize ARCH-AXES-2 (empty when it does)."""
    missing = [
        name for name in (*NATIVE_AXES2_SYMBOLS, *NATIVE_AXES2_CONSTANTS) if not hasattr(dvz, name)
    ]
    if missing:
        return (f"datoviz_axes2_api_missing:{','.join(missing)}",)
    out: list[str] = []
    for record, size in NATIVE_AXES2_RECORD_SIZES:
        cls = getattr(dvz, record, None)
        try:
            actual = ctypes.sizeof(cls) if cls is not None else None
        except TypeError:
            actual = None
        if actual != size:
            out.append(f"datoviz_axes2_record_size:{record}={actual}!={size}")
    for record, names in NATIVE_AXES2_RECORD_FIELDS:
        cls = getattr(dvz, record, None)
        fields = {item[0] for item in getattr(cls, "_fields_", ())}
        absent = [name for name in names if name not in fields]
        if absent:
            out.append(f"datoviz_axes2_record_fields:{record}:{','.join(absent)}")
    if out:
        return tuple(out)
    out.extend(_qualification_layout_diagnostics(dvz))
    if not out:
        out.extend(_cached_twin_text_probe(dvz))
    try:
        for converter in _PROBE_CONVERTERS:
            if not _converter_round_trip_matches(dvz, converter):
                return (*out, f"datoviz_axes2_converter_mismatch:{converter.to_dict()['steps']!r}")
    except Exception as exc:  # noqa: BLE001 - any binding failure means "not realized"
        return (*out, f"datoviz_axes2_converter_probe_failed:{type(exc).__name__}")
    return tuple(out)


def _qualification_layout_diagnostics(dvz: Any) -> list[str]:
    out: list[str] = []
    for record, size, fields in NATIVE_AXES2_QUALIFICATION_LAYOUT:
        cls = getattr(dvz, record, None)
        try:
            actual = ctypes.sizeof(cls) if cls is not None else None
        except TypeError:
            actual = None
        bad = [
            name
            for name, offset in fields
            if cls is None
            or not hasattr(cls, name)
            or (offset is not None and getattr(cls, name).offset != offset)
        ]
        if actual != size or bad:
            out.append(
                f"datoviz_axes2_unqualified:{record}={actual}!={size}"
                + (f":{','.join(bad)}" if bad else "")
                + " (native AXES-2 audit fixes of checkpoint f2ecc3d7d absent)"
            )
    return out


_TWIN_TEXT_PROBES: dict[int, tuple[Any, tuple[str, ...]]] = {}


def _cached_twin_text_probe(dvz: Any) -> tuple[str, ...]:
    """The behaviour probe, once per runtime module (it builds and destroys a native scene)."""
    dvz = probe_runtime(dvz)
    cached = _TWIN_TEXT_PROBES.get(id(dvz))
    if cached is not None and cached[0] is dvz:
        return cached[1]
    try:
        result = tuple(_twin_text_placement_diagnostics(dvz))
    except Exception as exc:  # noqa: BLE001 - any binding failure means "not qualified"
        result = (f"datoviz_axes2_unqualified:twin_text_probe_failed:{type(exc).__name__}",)
    _TWIN_TEXT_PROBES[id(dvz)] = (dvz, result)
    return result


def _twin_text_placement_diagnostics(dvz: Any) -> list[str]:
    """GPU-free AX2-01 contract: twin text refused without a twin, accepted with one."""
    out: list[str] = []
    scene = dvz.dvz_scene()
    try:
        figure = dvz.dvz_figure(scene, 64, 64, 0)
        panel = dvz.dvz_panel_full(figure)
        text = dvz.dvz_text(panel, 0)
        placement = dvz.dvz_text_placement()
        placement.mode = int(dvz.DVZ_TEXT_PLACEMENT_DATA)
        placement.domain_y = 1
        if dvz.dvz_text_set_placement(text, ctypes.byref(placement)) == 0:
            out.append("datoviz_axes2_unqualified:twin_text_accepted_without_twin_axis")
        desc = dvz.dvz_axis_desc()
        desc.dim = _dim(dvz, AxisDimension.Y)
        desc.role = int(dvz.DVZ_AXIS_ROLE_TWIN)
        desc.side = _side(dvz, AxisSide.RIGHT)
        if _is_null_handle(dvz.dvz_panel_add_axis(panel, ctypes.byref(desc))):
            out.append("datoviz_axes2_unqualified:twin_axis_refused")
        elif dvz.dvz_text_set_placement(text, ctypes.byref(placement)) != 0:
            out.append("datoviz_axes2_unqualified:twin_text_refused_with_twin_axis")
        v0 = dvz.dvz_text_placement()
        v0.struct_size = NATIVE_TEXT_PLACEMENT_SIZE_V0
        if dvz.dvz_text_set_placement(text, ctypes.byref(v0)) != 0:
            out.append("datoviz_axes2_unqualified:v0_text_placement_refused")
    finally:
        dvz.dvz_scene_destroy(scene)
    return out


def datoviz_axes2_capabilities(dvz: Any) -> tuple[str, ...]:
    """``LayoutCapability.view2d_axes`` for this runtime: all three ids, or none."""
    return AXES2_CAPABILITIES if not datoviz_axes2_diagnostics(dvz) else ()


def native_convert_desc(dvz: Any, converter: AxisConverter) -> Any:
    """The ``DvzAxisConvertDesc`` of a closed GSP converter chain."""
    if not 1 <= len(converter.steps) <= _MAX_STEPS:
        raise DatovizV04Unsupported(
            f"{Axes2DiagnosticCode.CONVERTER_INVALID.value}: {len(converter.steps)} steps"
        )
    desc = dvz.dvz_axis_convert_desc()
    desc.step_count = len(converter.steps)
    for index, step in enumerate(converter.steps):
        native = desc.steps[index]
        native.kind = int(getattr(dvz, _STEP_CONSTANTS[step.kind]))
        native.p[0] = float(step.params[0]) if len(step.params) > 0 else 0.0
        native.p[1] = float(step.params[1]) if len(step.params) > 1 else 0.0
    return desc


def _native_convert(dvz: Any, desc: Any, values: np.ndarray, *, inverse: bool) -> np.ndarray:
    src = np.ascontiguousarray(values, dtype=np.float64)
    dst = np.zeros_like(src)
    fn = dvz.dvz_axis_convert_inverse if inverse else dvz.dvz_axis_convert_forward
    ptr = ctypes.POINTER(ctypes.c_double)
    rc = fn(ctypes.byref(desc), len(src), src.ctypes.data_as(ptr), dst.ctypes.data_as(ptr))
    if rc != 0:
        raise DatovizV04Unsupported(
            f"{Axes2DiagnosticCode.CONVERTER_INVALID.value}: the native converter refused "
            "the descriptor"
        )
    return dst


def _converter_round_trip_matches(dvz: Any, converter: AxisConverter) -> bool:
    desc = native_convert_desc(dvz, converter)
    values = np.array(_PROBE_VALUES, dtype=np.float64)
    native = _native_convert(dvz, desc, values, inverse=False)
    expected = np.asarray(converter.forward(values), dtype=np.float64)
    if not np.array_equal(np.isnan(native), np.isnan(expected)):
        return False
    ok = ~np.isnan(expected)
    if not np.allclose(native[ok], expected[ok], rtol=1e-12, atol=1e-12):
        return False
    back = _native_convert(dvz, desc, native[ok], inverse=True)
    return bool(np.allclose(back, values[ok], rtol=1e-12, atol=1e-9))


# ---------------------------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------------------------


def refuse_unrealized_axes2(
    scene: Scene, advertised: tuple[str, ...], *, consumed_layout: bool, dvz: Any = None
) -> None:
    """Refuse, by name, every AXES-2 field this renderer cannot draw (no fallback drawing).

    ``dvz`` is the runtime: straight vectors on a nonlinear twin are drawn only when it
    reports S1 vector anchors (``anchor_families_ready``); without it they stay refused.
    """
    if not scene_uses_axes2(scene):
        return
    missing = negotiate_axes2_capabilities(scene, advertised)
    if missing:
        raise DatovizV04Unsupported("; ".join(missing))
    field_code = Axes2DiagnosticCode.AXES2_FIELD_UNSUPPORTED.value
    if consumed_layout:
        raise DatovizV04Unsupported(
            f"{field_code}: twin domains, top/right sides and secondary axes need "
            "adapter-resolved layout (native reserve bands), not a consumed layout snapshot"
        )
    for guide in scene.axis_guides:
        if not is_extra_guide(guide):
            continue
        if guide.grid_visible and dvz is not None and not hasattr(dvz, "dvz_axis_set_grid"):
            # PLAN-GRID-ORDER-1: the extra axis draws its own native grid; never approximated.
            raise DatovizV04Unsupported(
                f"{field_code}: grid lines of extra axis guide {guide.id!r} need "
                "dvz_axis_set_grid on the extra axis"
            )
        if guide.tick_spec.minor is not None or guide.tick_spec.minor_visible:
            raise DatovizV04Unsupported(
                f"{field_code}: minor ticks on extra axis guide {guide.id!r} are not realized"
            )
    views = {view.id: view for view in scene.views2d}
    for domain in scene.axis_domains:
        view = views[domain.view_id]
        primary = scene.primary_view_for_panel(view.panel_id)
        if getattr(primary, "id", None) != view.id:
            raise DatovizV04Unsupported(
                f"{field_code}: twin domain {domain.id!r} needs the primary View2D of panel "
                f"{view.panel_id!r}"
            )
    _refuse_unscaled_twin_visuals(scene, dvz)


# Visual families still refused on a nonlinear twin domain. Native f17a670b8 draws DATA
# text through its DvzTextPlacement domains (clipped glyphs with the twin scale and
# NO_PLOT_CLIP anchors projected domain-aware), qualified with the AXES-2 checkpoint-2
# layout and the paired log-twin proof, so TextVisual is no longer refused here. Spheres
# and images stay refused by the native contract. Straight vectors go through the twin chain
# too (native S1 maps both endpoints), proven on checkpoint 2 with PLOT clipping; they are
# lifted only on a runtime whose S1 behaviour call reports vector anchors.
_UNSCALED_TWIN_VISUAL_TYPES = (SphereVisual, ImageVisual)


def _refuse_unscaled_twin_visuals(scene: Scene, dvz: Any = None) -> None:
    from gsp.protocol import VectorVisual

    from ._axis_scales import anchor_families_ready

    nonlinear = {d.id for d in scene.axis_domains if d.scale.kind is not AxisScaleKind.LINEAR}
    if not nonlinear:
        return
    refused: tuple[type, ...] = _UNSCALED_TWIN_VISUAL_TYPES
    if dvz is None or not anchor_families_ready(dvz):
        refused = (*refused, VectorVisual)
    visuals = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if {attachment.x_domain_id, attachment.y_domain_id}.isdisjoint(nonlinear):
            continue
        visual = visuals.get(attachment.visual_id)
        if visual is not None and isinstance(visual, refused):
            raise DatovizV04Unsupported(
                f"{Axes2DiagnosticCode.AXES2_FIELD_UNSUPPORTED.value}: {type(visual).__name__} "
                f"{visual.id!r} on a nonlinear twin domain is not drawn by the Datoviz scale stage"
            )


def primary_axis_guides(guides: tuple[AxisGuide, ...]) -> tuple[AxisGuide, ...]:
    """The guides that drive the panel's primary X/Y axes (extra guides excluded)."""
    return tuple(guide for guide in guides if not is_extra_guide(guide))


# ---------------------------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------------------------


@dataclass
class _ExtraAxis:
    axis: Any
    dimension: AxisDimension
    guide: AxisGuide | None
    domain_id: str | None = None  # twin domain the axis owns
    native_index: int = 0


@dataclass
class Axes2PanelState:
    """Retained AXES-2 state of one panel."""

    view_id: str
    base_view: View2D
    base_domains: tuple[AxisDomain, ...]
    domains: tuple[AxisDomain, ...]
    domain_index: dict[str, int] = field(default_factory=dict)
    extras: list[_ExtraAxis] = field(default_factory=list)
    hidden_secondary: set[str] = field(default_factory=set)
    diagnostics: list[str] = field(default_factory=list)


def _dim(dvz: Any, dimension: AxisDimension) -> int:
    if dimension is AxisDimension.X:
        return int(getattr(dvz, "DVZ_DIM_X", 0))
    return int(getattr(dvz, "DVZ_DIM_Y", 1))


def _side(dvz: Any, side: AxisSide) -> int:
    return int(getattr(dvz, _SIDE_CONSTANTS[side]))


def configure_axes2_panel(
    renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str
) -> list[str]:
    """Create the native sides, twin domains and secondary axes of the active panel.

    Runs after the primary axes are configured and before visuals are attached (attachments
    bind to the twin domain indices). Returns diagnostics for the session.
    """
    view = scene.primary_view_for_panel(panel_id)
    if not isinstance(view, View2D):
        return []
    domains = tuple(d for d in scene.axis_domains if d.view_id == view.id)
    guides = tuple(g for g in scene.axis_guides if g.view_id == view.id)
    for guide in guides:
        require_position(renderer.dvz, AXIS_SETTER, guide.label_position)
    if not domains and not any(guide_uses_axes2(g) for g in guides):
        return []
    dvz, panel = renderer.dvz, renderer.panel
    state = Axes2PanelState(view_id=view.id, base_view=view, base_domains=domains, domains=domains)
    renderer.axes2_panels[panel_id] = state
    primaries = {g.dimension: g for g in primary_axis_guides(guides)}

    # 1. Primary sides first, so an extra axis can then take the side the primary left.
    for guide in primaries.values():
        if guide.side is not default_side(guide.dimension, extra=False):
            axis = dvz.dvz_panel_axis(panel, _dim(dvz, guide.dimension))
            _require_datoviz_success(
                dvz.dvz_axis_set_side(axis, _side(dvz, guide.side)),
                f"{Axes2DiagnosticCode.SIDE_INVALID.value}: Datoviz refused side "
                f"{guide.side.value!r} for axis guide {guide.id!r}",
            )

    def extra_side(dimension: AxisDimension, guide: AxisGuide | None) -> AxisSide:
        if guide is not None:
            return guide.side
        primary = primaries.get(dimension)
        return opposite_side(primary.side) if primary else default_side(dimension, extra=True)

    # 2. Twin domains: native axis (domain index 1), its scale and its range.
    for domain in domains:
        twin_guide = next(
            (g for g in guides if g.domain_id == domain.id and g.converter is None), None
        )
        desc = dvz.dvz_axis_desc()
        desc.dim = _dim(dvz, domain.dimension)
        desc.role = int(dvz.DVZ_AXIS_ROLE_TWIN)
        desc.side = _side(dvz, extra_side(domain.dimension, twin_guide))
        axis = dvz.dvz_panel_add_axis(panel, _ctypes_pointer_arg(desc))
        if _is_null_handle(axis):
            raise DatovizV04Unsupported(
                f"{Axes2DiagnosticCode.DOMAIN_LIMIT.value}: Datoviz refused twin domain "
                f"{domain.id!r} (one extra axis per dimension, Cartesian unconstrained panels)"
            )
        index = int(dvz.dvz_axis_domain_index(axis))
        state.domain_index[domain.id] = index
        _set_twin_domain(dvz, panel, domain, index, scale=True)
        state.extras.append(
            _ExtraAxis(axis, domain.dimension, twin_guide, domain_id=domain.id, native_index=index)
        )

    # 3. Secondary guides on their parent domain.
    for guide in guides:
        if guide.converter is None:
            continue
        desc = dvz.dvz_axis_desc()
        desc.dim = _dim(dvz, guide.dimension)
        desc.role = int(dvz.DVZ_AXIS_ROLE_SECONDARY)
        desc.side = _side(dvz, guide.side)
        desc.parent_domain = (
            state.domain_index[guide.domain_id] if guide.domain_id is not None else 0
        )
        desc.convert = native_convert_desc(dvz, guide.converter)
        axis = dvz.dvz_panel_add_axis(panel, _ctypes_pointer_arg(desc))
        if _is_null_handle(axis):
            raise DatovizV04Unsupported(
                f"{Axes2DiagnosticCode.CONVERTER_INVALID.value}: Datoviz refused secondary axis "
                f"guide {guide.id!r}"
            )
        state.extras.append(_ExtraAxis(axis, guide.dimension, guide))

    for extra in state.extras:
        _configure_extra_style(renderer, extra)
    update_axes2_axes(renderer, view)
    # GSP-SCENE-037 on the extra axis handle; its rank follows the primaries in add order.
    cuts = native_grid_cuts(dvz, scene, panel_id)
    for extra in state.extras:
        if extra.guide is not None:
            apply_grid_paint(dvz, extra.axis, extra.guide, cuts)
    return list(state.diagnostics)


def _set_twin_domain(dvz: Any, panel: Any, domain: AxisDomain, index: int, *, scale: bool) -> None:
    from ._axis_scales import native_scale_desc

    dim = _dim(dvz, domain.dimension)
    if scale:
        _require_datoviz_success(
            dvz.dvz_panel_set_scale_at(
                panel, dim, index, _ctypes_pointer_arg(native_scale_desc(dvz, domain.scale))
            ),
            f"{Axes2DiagnosticCode.DOMAIN_INVALID.value}: Datoviz refused the "
            f"{domain.scale.kind.value} scale of twin domain {domain.id!r}",
        )
    _require_datoviz_success(
        dvz.dvz_panel_set_domain_at(
            panel, dim, index, float(domain.range[0]), float(domain.range[1])
        ),
        f"{Axes2DiagnosticCode.DOMAIN_INVALID.value}: Datoviz refused the range of twin "
        f"domain {domain.id!r}",
    )


def _configure_extra_style(renderer: DatovizV04ProtocolRenderer, extra: _ExtraAxis) -> None:
    from ._axis_scales import auto_log_spec, shows_minor_ticks
    from .guides import _configure_axis_review_plot_margins, _configure_axis_review_style

    guide = extra.guide
    if guide is None:
        return
    _configure_axis_review_style(
        renderer.dvz,
        extra.axis,
        show_spine=guide.spine_visible,
        show_tick_marks=guide.tick_marks_visible,
        show_tick_labels=guide.tick_labels_visible,
        tick_labels_on_top=guide.side is AxisSide.TOP,
        tick_label_rotation_rad=(
            guide.tick_label_rotation_rad if guide.dimension is AxisDimension.X else 0.0
        ),
        tick_label_rotation_centered=guide.tick_label_rotation_centered,
        guide_style=guide.style,
        theme_scale=renderer._native_theme_scale(),
        px_scale=renderer._canvas_px_scale(),
        show_minor_ticks=shows_minor_ticks(auto_log_spec(guide.tick_spec)),
    )
    _configure_axis_review_plot_margins(renderer.dvz, extra.axis)


def update_axes2_axes(renderer: DatovizV04ProtocolRenderer, view: View2D) -> None:
    """Refresh twin domains, extra-axis ticks and secondary visibility for ``view``."""
    state = getattr(renderer, "axes2_panels", {}).get(renderer.panel_id)
    if state is None or state.view_id != view.id:
        return
    dvz, panel = renderer.dvz, renderer.panel
    if view != state.base_view:
        try:
            domains = navigate_axis_domains(state.base_view, view, state.base_domains)
        except ValueError as exc:
            raise DatovizV04Unsupported(
                f"{Axes2DiagnosticCode.DOMAIN_INVALID.value}: twin domains cannot follow "
                f"View2D {view.id!r}: {exc}"
            ) from exc
    else:
        domains = state.base_domains
    if domains != state.domains:
        for domain in domains:
            _set_twin_domain(dvz, panel, domain, state.domain_index[domain.id], scale=False)
        state.domains = domains
    for extra in state.extras:
        _update_extra_axis(renderer, extra)
        guide = extra.guide
        if guide is None or guide.converter is None:
            continue
        undefined = secondary_guide_range(view, guide, state.domains) is None
        if undefined and guide.id not in state.hidden_secondary:
            # Native AX2-04 (73bf9347a): spine and label stay, ticks cover the widest valid
            # piece; one diagnostic per transition, as the reference adapter.
            state.hidden_secondary.add(guide.id)
            state.diagnostics.append(converter_guide_hidden_diagnostic(guide))
        elif not undefined:
            state.hidden_secondary.discard(guide.id)


def _update_extra_axis(renderer: DatovizV04ProtocolRenderer, extra: _ExtraAxis) -> None:
    from ._axis_scales import apply_log_tick_policy, auto_log_spec
    from .guides import NATIVE_THEME_MIN_TICK_SPACING_PT, native_theme_px
    from .native_api import _set_axis_ticks

    dvz, axis, guide = renderer.dvz, extra.axis, extra.guide
    if guide is None:
        # A twin domain without a guide keeps its native axis (it owns the domain) hidden.
        _require_datoviz_success(
            dvz.dvz_axis_set_visible(axis, False), "Datoviz twin axis visibility failed"
        )
        if hasattr(dvz, "dvz_axis_set_grid"):
            dvz.dvz_axis_set_grid(axis, False)
        return
    spec = guide.tick_spec
    if spec.kind is not TickSpecKind.EXPLICIT:
        dvz.dvz_axis_clear_ticks(axis)
    policy = dvz.dvz_axis_tick_policy()
    if hasattr(policy, "min_pixel_spacing"):
        policy.min_pixel_spacing = native_theme_px(
            NATIVE_THEME_MIN_TICK_SPACING_PT, renderer._native_theme_scale()
        )
    apply_log_tick_policy(policy, auto_log_spec(spec), dvz)
    dvz.dvz_axis_set_tick_policy(axis, policy)
    if spec.kind is TickSpecKind.EXPLICIT:
        _set_axis_ticks(dvz, axis, spec.explicit_values, spec.explicit_labels)
    elif spec.kind is TickSpecKind.NONE:
        _set_axis_ticks(dvz, axis, (), None)
    if hasattr(dvz, "dvz_axis_set_grid"):
        # The extra axis's own grid, at its ticks through its domain or converter.
        dvz.dvz_axis_set_grid(axis, guide.grid_visible and guide.visible)
    _require_datoviz_success(
        dvz.dvz_axis_set_visible(axis, guide.visible), "Datoviz extra axis visibility failed"
    )
    if guide.label_text is not None:
        dvz.dvz_axis_set_label(axis, guide.label_text.encode("utf-8"))
        set_axis_label_markup(dvz, axis, guide.label_markup)  # PLAN-MATH-1 M4
    apply_position(dvz, AXIS_SETTER, axis, guide.label_position)


def attach_domains_for(
    renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str, visual_id: str
) -> ContextManager[None]:
    """Context binding one visual's DATA attachment to its native twin domain indices."""
    from .native_api import attach_domains

    state = getattr(renderer, "axes2_panels", {}).get(panel_id)
    if state is None:
        return nullcontext()
    attachment = next(
        (a for a in scene.attachments if a.visual_id == visual_id and a.panel_id == panel_id),
        None,
    )
    if attachment is None or (attachment.x_domain_id is None and attachment.y_domain_id is None):
        return nullcontext()
    x = state.domain_index[attachment.x_domain_id] if attachment.x_domain_id else 0
    y = state.domain_index[attachment.y_domain_id] if attachment.y_domain_id else 0
    return attach_domains(x, y)


def axes2_panel_domains(
    renderer: DatovizV04ProtocolRenderer, panel_id: str | None = None
) -> tuple[AxisDomain, ...]:
    """Current twin domains of a panel (after navigation), for queries and tests."""
    state = getattr(renderer, "axes2_panels", {}).get(panel_id or renderer.panel_id)
    return () if state is None else state.domains


def native_visible_domain(
    renderer: DatovizV04ProtocolRenderer, dimension: AxisDimension, index: int
) -> tuple[float, float] | None:
    """Native ``dvz_panel_visible_domain_at`` readback (None when unavailable)."""
    lo, hi = ctypes.c_double(), ctypes.c_double()
    ok = renderer.dvz.dvz_panel_visible_domain_at(
        renderer.panel, _dim(renderer.dvz, dimension), index, ctypes.byref(lo), ctypes.byref(hi)
    )
    return (lo.value, hi.value) if ok else None


__all__ = [
    "Axes2PanelState",
    "attach_domains_for",
    "axes2_panel_domains",
    "configure_axes2_panel",
    "datoviz_axes2_capabilities",
    "datoviz_axes2_diagnostics",
    "native_convert_desc",
    "native_visible_domain",
    "primary_axis_guides",
    "refuse_unrealized_axes2",
    "update_axes2_axes",
]
