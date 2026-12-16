"""ARCH-POLAR-1 P6: native Datoviz lowering of PolarAxisGuide records and projected queries.

A ``PolarAxisGuide`` maps onto the panel-owned native polar axes (``DvzPolarAxes``):

- ``dvz_panel_polar_axes`` after the projection is set (native refuses it without POLAR), then
  ``dvz_polar_axes_set_visible(true)``;
- per dimension (``DVZ_DIM_X`` angle, ``DVZ_DIM_Y`` radius): automatic ticks keep the native
  generators with a ``DvzAxisTickPolicy`` (``target_count``, ``log_numticks``, the themed
  ``min_pixel_spacing``); ``explicit`` ticks go through ``dvz_polar_axes_set_ticks`` in
  original units (radians for the angle) with their labels; ``none`` is an empty explicit set;
- ``dvz_polar_axes_set_grid`` for the rays and rings, ``dvz_polar_axes_set_style`` per dimension
  (label size, gap and colour, grid width, colour and shared GPU dash, the spine on the angle
  style; tick marks stay hidden as in Matplotlib), ``dvz_polar_axes_set_rlabel_angle``;
- ``dvz_polar_axes_set_navigation(0)``: projected views are static in v1 (no gesture claims).

Native code owns the geometry, the label measurement and the reserve bands that keep the tight
sector fit; GSP substitutes no CPU guide. Without a guide the native polar axes are never
created, so nothing is drawn. After a frame ``dvz_polar_axes_state`` reports estimated label
sizes (``GSP_POLAR_GUIDE_TEXT_ESTIMATED``) and undrawn guides, never as frame failures.

Queries on projected panels use the native item query on the drawn geometry and fill
``data_coordinate`` from ``dvz_panel_position_to_data`` (float64 inverse of the affine fit, the
projection and the scales) with inverse status ``EXACT``.

``guide.polar.v1`` is advertised only together with a qualified ``transform.polar.v1``, when the
polar axes symbols and records match, and when a CPU-only native scene behaves as the lowering
needs: no polar axes on a Cartesian panel, every guide setting accepted on a polar panel, and an
exact pixel read-out round trip. The audited ``d0d136fdc`` pin advertises neither.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import replace
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from gsp.protocol import (
    GUIDE_POLAR_CAPABILITY,
    AxisGuideStyle,
    InverseStatus,
    PolarAxisGuide,
    PolarGuideDiagnosticCode,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryPayload,
    QueryRequest,
    QueryResult,
    QueryScope,
    QueryStatus,
    StrokeCap,
    TickSpec,
    TickSpecKind,
    TransformQueryPayload,
    TRANSFORM_QUERY_PAYLOAD_KIND,
    View2D,
    ViewKind,
    negotiate_polar_guide_capabilities,
    polar_guide_for_view,
    projected_region_contains,
)

from ._native_abi import record_size, wasm32_layout_gaps
from ._probe_runtime import probe_runtime
from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success, _stroke_cap_value, fill_stroke_dash

if TYPE_CHECKING:
    from gsp import Scene

    from .protocol_renderer import DatovizV04ProtocolRenderer


NATIVE_POLAR_GUIDE_SYMBOLS = (
    "dvz_panel_polar_axes",
    "dvz_polar_axes_set_visible",
    "dvz_polar_axes_set_tick_policy",
    "dvz_polar_axes_set_ticks",
    "dvz_polar_axes_set_grid",
    "dvz_polar_axes_set_style",
    "dvz_polar_axes_set_rlabel_angle",
    "dvz_polar_axes_set_navigation",
    "dvz_polar_axes_state",
    "dvz_panel_position_to_data",
    "dvz_axis_tick_policy",
    "dvz_axis_style",
)
NATIVE_POLAR_GUIDE_CONSTANTS = (
    "DVZ_POLAR_NAV_ZOOM",
    "DVZ_POLAR_NAV_ROTATE",
    "DVZ_POLAR_NAV_RLABEL_DRAG",
    "DVZ_DIM_X",
    "DVZ_DIM_Y",
    "DVZ_PANEL_COORD_PANEL_PX",
    "DVZ_PANEL_COORD_FIGURE_PX",
    "DVZ_PANEL_COORD_DATA",
)
# Record sizes of the polar axes ABI (64-bit; ``_native_abi`` has the wasm32 ``DvzAxisTicks``);
# a mismatch means a different ABI.
NATIVE_POLAR_GUIDE_RECORD_SIZES = (
    ("DvzPolarAxesState", 48),
    # Versioned by struct_size: matrix guides (DESIGN-r2) append major_locator (168 -> 176),
    # ticks slice 3a the label format and MultipleLocator fields (176 -> 224); polar axes
    # keep the default NICE locator and labels, which every size carries.
    ("DvzAxisTickPolicy", (168, 176, 224)),
    ("DvzAxisTicks", 32),
)
# DvzAxisStyle is versioned by ``struct_size``: native code resolves every earlier size, and later
# runtimes append fields (ARCH-AXES-2 label colours and minor grid lines grew it from 416 to 512
# bytes). GSP starts from the native default record (``dvz_axis_style``) and writes only fields
# of the 416-byte version, so the record must hold that prefix with those fields inside it.
NATIVE_POLAR_GUIDE_STYLE_PREFIX = ("DvzAxisStyle", 416)
NATIVE_POLAR_GUIDE_RECORD_FIELDS = (
    (
        "DvzPolarAxesState",
        (
            "struct_size",
            "flags",
            "rlabel_angle",
            "r_view",
            "theta_tick_count",
            "r_tick_count",
            "navigation",
            "status",
            "revision",
        ),
    ),
    ("DvzAxisTickPolicy", ("struct_size", "target_count", "min_pixel_spacing", "log_numticks")),
    ("DvzAxisTicks", ("struct_size", "count", "values", "labels")),
    (
        "DvzAxisStyle",
        (
            "tick_size_px",
            "tick_gap_px",
            "major_tick_color",
            "show_tick_labels",
            "show_major_ticks",
            "grid_width",
            "grid_color",
            "grid_dash",
            "show_spine",
            "spine_width",
            "spine_color",
        ),
    ),
)
# DvzPolarAxesState.flags (a native header define, not exported as a binding constant).
POLAR_AXES_STATE_TEXT_ESTIMATED = 0x01
POLAR_AXES_STATUS_DRAWN = 0
POLAR_NAVIGATION_STATIC = 0
# Matplotlib polar defaults (points), as the reference draws them.
POLAR_DEFAULT_PT = {
    "tick_size_px": 10.0,  # rcParams xtick.labelsize ("medium")
    "tick_gap_px": 3.5,  # rcParams xtick.major.pad
    "grid_width": 0.8,  # rcParams grid.linewidth
    "spine_width": 0.8,  # rcParams axes.linewidth
}
POLAR_DEFAULT_RGBA8 = {
    "major_tick_color": (0, 0, 0, 255),  # label colour (rcParams xtick.color)
    "grid_color": (176, 176, 176, 254),  # #b0b0b0 (alpha 254: native R-GRID-OPAQUE)
    "spine_color": (0, 0, 0, 255),
}
_NOT_SUPPORTED = PolarGuideDiagnosticCode.NOT_SUPPORTED.value
_TEXT_ESTIMATED = PolarGuideDiagnosticCode.TEXT_ESTIMATED.value
_QUERY = PolarGuideDiagnosticCode.QUERY_UNSUPPORTED.value


# ---------------------------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------------------------


_DIAGNOSTICS_CACHE: dict[str, tuple[str, ...]] = {}


def datoviz_polar_guide_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Why this runtime does not realize ``guide.polar.v1`` (empty when it does).

    Cached per loaded runtime module: the behavioural gate builds CPU-only native scenes (no
    device, no GPU resource). Other facades are probed on every call.
    """
    if not isinstance(dvz, ModuleType):
        return _probe(dvz)
    key = f"{dvz.__name__}:{getattr(dvz, '__file__', '')}"
    if key not in _DIAGNOSTICS_CACHE:
        _DIAGNOSTICS_CACHE[key] = _probe(dvz)
    return _DIAGNOSTICS_CACHE[key]


def _probe(dvz: Any) -> tuple[str, ...]:
    from ._xform import datoviz_xform_diagnostics

    xform = datoviz_xform_diagnostics(dvz)
    if xform:
        return ("datoviz_polar_guide_needs_transform.polar.v1", *xform)
    missing = [
        name
        for name in (*NATIVE_POLAR_GUIDE_SYMBOLS, *NATIVE_POLAR_GUIDE_CONSTANTS)
        if not hasattr(dvz, name)
    ]
    if missing:
        return (f"datoviz_polar_guide_api_missing:{','.join(missing)}",)
    out: list[str] = []
    for record, size in NATIVE_POLAR_GUIDE_RECORD_SIZES:
        cls = getattr(dvz, record, None)
        try:
            actual = ctypes.sizeof(cls) if cls is not None else None
        except TypeError:
            actual = None
        sizes = size if isinstance(size, tuple) else (record_size(record, size),)
        if actual not in sizes:
            expected = "|".join(str(item) for item in sizes)
            out.append(f"datoviz_polar_guide_record_size:{record}={actual}!={expected}")
    for record, names in NATIVE_POLAR_GUIDE_RECORD_FIELDS:
        fields = {item[0] for item in getattr(getattr(dvz, record, None), "_fields_", ())}
        absent = [name for name in names if name not in fields]
        if absent:
            out.append(f"datoviz_polar_guide_record_fields:{record}:{','.join(absent)}")
    out.extend(
        f"datoviz_polar_guide_record_layout:{gap}"
        for gap in wasm32_layout_gaps(dvz, "DvzAxisTicks")
    )
    out.extend(_style_prefix_gaps(dvz))
    if out:
        return tuple(out)
    return tuple(_behaviour_gaps(dvz))


def _style_prefix_gaps(dvz: Any) -> list[str]:
    record, prefix = NATIVE_POLAR_GUIDE_STYLE_PREFIX
    cls = getattr(dvz, record, None)
    try:
        actual = ctypes.sizeof(cls) if cls is not None else None
    except TypeError:
        actual = None
    if actual is None or actual < prefix:
        return [f"datoviz_polar_guide_record_size:{record}={actual}<{prefix}"]
    written = dict(NATIVE_POLAR_GUIDE_RECORD_FIELDS)[record]
    outside = [
        name
        for name in written
        if hasattr(cls, name) and getattr(cls, name).offset + getattr(cls, name).size > prefix
    ]
    if outside:
        return [f"datoviz_polar_guide_record_prefix:{record}:{','.join(outside)}"]
    return []


def _behaviour_gaps(dvz: Any) -> list[str]:
    """CPU-only behavioural checks of the native polar axes the lowering relies on."""
    from ._xform import _silenced_native_log

    dvz = probe_runtime(dvz)

    try:
        gaps: list[str] = _silenced_native_log(lambda: _polar_axes_behave(dvz))
        return gaps
    except Exception as exc:  # noqa: BLE001 - a probe failure is not a qualification
        return [f"datoviz_polar_guide_unqualified:probe_failed:{type(exc).__name__}"]


_PROBE_READOUT = ((0.3, 5.0), (math.pi / 2.0, 6.0), (2.5, 9.0), (6.0, 2.5))


def _polar_axes_behave(dvz: Any) -> list[str]:
    from gsp.protocol import StrokeDash, TransformKind

    from ._xform import _native_desc
    from .native_api import _is_null_handle

    gaps: list[str] = []
    scene = dvz.dvz_scene()
    try:
        figure = dvz.dvz_figure(scene, 400, 400, 0)
        panel = dvz.dvz_panel_full(figure)
        dvz.dvz_panel_set_domain(panel, dvz.DVZ_DIM_X, 0.0, 2.0 * math.pi)
        dvz.dvz_panel_set_domain(panel, dvz.DVZ_DIM_Y, 1.0, 10.0)
        if not _is_null_handle(dvz.dvz_panel_polar_axes(panel)):
            gaps.append("datoviz_polar_guide_unqualified:polar axes on a Cartesian panel")
        desc = _native_desc(dvz, TransformKind.POLAR, (0.0, 1.0, 0.0))
        if dvz.dvz_panel_set_coord_transform(panel, ctypes.byref(desc)) != 0:
            return [*gaps, "datoviz_polar_guide_unqualified:POLAR panel refused"]
        axes = dvz.dvz_panel_polar_axes(panel)
        if _is_null_handle(axes):
            return [*gaps, "datoviz_polar_guide_unqualified:no polar axes on a POLAR panel"]
        guide = PolarAxisGuide(id="guide:probe", view_id="view:probe")
        explicit = replace(
            guide,
            theta_ticks=TickSpec(
                kind=TickSpecKind.EXPLICIT,
                explicit_values=(0.0, math.pi),
                explicit_labels=("E", "W"),
            ),
            r_ticks=TickSpec(kind=TickSpecKind.NONE),
            style=AxisGuideStyle(grid_dash=StrokeDash(pattern=(4.0, 2.0))),
        )
        try:
            for variant in (guide, explicit, guide):
                configure_polar_axes(dvz, axes, variant, theme_scale=1.0, px_scale=1.0)
            hide_polar_axes(dvz, axes)
            configure_polar_axes(dvz, axes, guide, theme_scale=1.0, px_scale=1.0)
        except DatovizV04Unsupported as exc:
            return [*gaps, f"datoviz_polar_guide_unqualified:guide setting refused ({exc})"]
        worst = 0.0
        for theta, r in _PROBE_READOUT:
            px = _transform(
                dvz, panel, dvz.DVZ_PANEL_COORD_DATA, dvz.DVZ_PANEL_COORD_PANEL_PX, (theta, r)
            )
            back = native_readout(dvz, panel, px) if px is not None else None
            if back is None:
                worst = math.inf
                break
            worst = max(worst, abs(back[0] - theta), abs(back[1] - r))
        if not worst <= 1e-9:
            gaps.append(
                f"datoviz_polar_guide_unqualified:read-out round trip error {worst:.3g} > 1e-9"
            )
        return gaps
    finally:
        dvz.dvz_scene_destroy(scene)


def datoviz_polar_guide_capabilities(dvz: Any) -> tuple[str, ...]:
    """``LayoutCapability.view2d_projected_guides`` for this runtime."""
    return (GUIDE_POLAR_CAPABILITY,) if not datoviz_polar_guide_diagnostics(dvz) else ()


def refuse_unrealized_polar_guides(scene: Scene, advertised: tuple[str, ...], dvz: Any) -> None:
    """Refuse, by name and before any native resource exists, a guide this runtime lacks."""
    missing = negotiate_polar_guide_capabilities(scene, advertised)
    if missing:
        reasons = datoviz_polar_guide_diagnostics(dvz) if dvz is not None else ()
        detail = f" ({'; '.join(reasons)})" if reasons else ""
        raise DatovizV04Unsupported("; ".join(missing) + detail)


# ---------------------------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------------------------


def _assign_rgba8(style: Any, name: str, rgba8: tuple[int, int, int, int]) -> None:
    target = getattr(style, name)
    for index, channel in enumerate(rgba8):
        target[index] = int(channel)


def _rgba8(rgba: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    r, g, b, a = (round(255 * float(c)) for c in rgba)
    return (r, g, b, a)


def polar_axis_style(
    dvz: Any,
    guide_style: AxisGuideStyle,
    *,
    angle: bool,
    theme_scale: float,
    px_scale: float,
) -> Any:
    """The native ``DvzAxisStyle`` of the angle or radius guides (Matplotlib polar defaults).

    ``theme_scale`` is Datoviz px per point and ``px_scale`` Datoviz px per GSP canvas px.
    """
    style = dvz.dvz_axis_style()
    for name, points in POLAR_DEFAULT_PT.items():
        setattr(style, name, float(points) * float(theme_scale))
    for name, rgba8 in POLAR_DEFAULT_RGBA8.items():
        _assign_rgba8(style, name, rgba8)
    for gsp_name, native_name in (
        ("tick_label_font_size_px", "tick_size_px"),
        ("tick_label_padding_px", "tick_gap_px"),
        ("grid_width_px", "grid_width"),
        ("spine_width_px", "spine_width"),
    ):
        value = getattr(guide_style, gsp_name)
        if value is not None:
            setattr(style, native_name, float(value) * float(px_scale))
    if guide_style.grid_rgba is not None:
        r, g, b, a = _rgba8(guide_style.grid_rgba)
        _assign_rgba8(style, "grid_color", (r, g, b, min(a, 254)))
    if guide_style.spine_rgba is not None:
        _assign_rgba8(style, "spine_color", _rgba8(guide_style.spine_rgba))
    if guide_style.grid_dash is not None:
        # Shared GPU dashing with butt ends, as every GSP guide dash (GSP-SCENE-028).
        fill_stroke_dash(
            style.grid_dash, guide_style.grid_dash, 1.0, _stroke_cap_value(dvz, StrokeCap.BUTT)
        )
    style.show_tick_labels = True
    style.show_major_ticks = False
    if hasattr(style, "show_minor_ticks"):
        style.show_minor_ticks = False
    # The spine rides on the angle style; a zero spine width hides it, as in the reference.
    style.show_spine = bool(angle and guide_style.spine_width_px != 0.0)
    return style


def _apply_ticks(dvz: Any, axes: Any, dim: Any, spec: TickSpec, *, theme_scale: float) -> None:
    from .guides import NATIVE_THEME_MIN_TICK_SPACING_PT, native_theme_px

    policy = dvz.dvz_axis_tick_policy()
    policy.min_pixel_spacing = native_theme_px(NATIVE_THEME_MIN_TICK_SPACING_PT, theme_scale)
    if spec.kind is TickSpecKind.AUTO_LOG_V1:
        policy.log_numticks = int(spec.target_count or 0)  # 0: Matplotlib numticks='auto'
    elif spec.kind in (TickSpecKind.AUTO_LINEAR_NICE_V0, TickSpecKind.AUTO_SYMLOG_V1):
        if spec.target_count is not None:
            policy.target_count = int(spec.target_count)
    _require_datoviz_success(
        dvz.dvz_polar_axes_set_tick_policy(axes, dim, ctypes.byref(policy)),
        "Datoviz refused the polar tick policy",
    )
    if spec.kind is TickSpecKind.EXPLICIT:
        values = tuple(float(v) for v in spec.explicit_values)
        labels = spec.explicit_labels
    elif spec.kind is TickSpecKind.NONE:
        values, labels = (), None
    else:
        _require_datoviz_success(
            dvz.dvz_polar_axes_set_ticks(axes, dim, None),
            "Datoviz refused automatic polar ticks",
        )
        return
    count = len(values)
    array = (ctypes.c_double * max(count, 1))(*values)
    record = dvz.DvzAxisTicks()
    record.struct_size = ctypes.sizeof(record)
    record.count = count
    record.values = ctypes.cast(array, type(record.values))
    keep: list[Any] = [array]
    if labels is not None:
        encoded = (ctypes.c_char_p * max(count, 1))(*(label.encode("utf-8") for label in labels))
        record.labels = ctypes.cast(encoded, type(record.labels))
        keep.append(encoded)
    _require_datoviz_success(
        dvz.dvz_polar_axes_set_ticks(axes, dim, ctypes.byref(record)),
        "Datoviz refused explicit polar ticks",
    )
    del keep


def apply_polar_guide(
    dvz: Any,
    panel: Any,
    view: View2D,
    guide: PolarAxisGuide,
    *,
    theme_scale: float,
    px_scale: float,
) -> Any:
    """Create and configure the panel's native polar axes; return the axes handle."""
    from .native_api import _is_null_handle

    axes = dvz.dvz_panel_polar_axes(panel)
    if _is_null_handle(axes):
        raise DatovizV04Unsupported(
            f"{_NOT_SUPPORTED}: Datoviz refused polar axes on view {view.id!r} (no POLAR "
            "projection on the panel)"
        )
    configure_polar_axes(dvz, axes, guide, theme_scale=theme_scale, px_scale=px_scale)
    return axes


def configure_polar_axes(
    dvz: Any, axes: Any, guide: PolarAxisGuide, *, theme_scale: float, px_scale: float
) -> None:
    """Apply every guide setting (also used to reapply changed settings on existing axes)."""
    dims = (
        (dvz.DVZ_DIM_X, guide.theta_ticks, guide.theta_grid_visible, True),
        (dvz.DVZ_DIM_Y, guide.r_ticks, guide.r_grid_visible, False),
    )
    for dim, spec, grid, angle in dims:
        _apply_ticks(dvz, axes, dim, spec, theme_scale=theme_scale)
        _require_datoviz_success(
            dvz.dvz_polar_axes_set_grid(axes, dim, bool(grid)), "Datoviz refused the polar grid"
        )
        style = polar_axis_style(
            dvz, guide.style, angle=angle, theme_scale=theme_scale, px_scale=px_scale
        )
        _require_datoviz_success(
            dvz.dvz_polar_axes_set_style(axes, dim, ctypes.byref(style)),
            "Datoviz refused the polar guide style",
        )
    _require_datoviz_success(
        dvz.dvz_polar_axes_set_rlabel_angle(axes, float(guide.rlabel_position_rad)),
        "Datoviz refused the radius-label angle",
    )
    _require_datoviz_success(
        dvz.dvz_polar_axes_set_navigation(axes, POLAR_NAVIGATION_STATIC),
        "Datoviz refused static polar navigation",
    )
    _require_datoviz_success(
        dvz.dvz_polar_axes_set_visible(axes, True), "Datoviz refused to show the polar axes"
    )


def hide_polar_axes(dvz: Any, axes: Any) -> None:
    """Hide existing polar axes; native code keeps their settings for a later reapply."""
    _require_datoviz_success(
        dvz.dvz_polar_axes_set_visible(axes, False), "Datoviz refused to hide the polar axes"
    )


def configure_polar_guide_panel(
    renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str
) -> tuple[str, ...]:
    """Lower the active panel's PolarAxisGuide (none: never create the native polar axes)."""
    view = scene.primary_view_for_panel(panel_id)
    if not isinstance(view, View2D) or view.kind is not ViewKind.VIEW2D_PROJECTED:
        return ()
    guide = polar_guide_for_view(scene, view.id)
    registry = polar_axes_registry(renderer)
    existing = registry.get(panel_id)
    if guide is None:
        if existing is not None:
            hide_polar_axes(renderer.dvz, existing)
        return ()
    scales = {
        "theme_scale": renderer._native_theme_scale(),
        "px_scale": renderer._canvas_px_scale(),
    }
    if existing is not None:
        configure_polar_axes(renderer.dvz, existing, guide, **scales)
    else:
        registry[panel_id] = apply_polar_guide(renderer.dvz, renderer.panel, view, guide, **scales)
    return ()


def polar_axes_registry(renderer: Any) -> dict[str, Any]:
    registry = getattr(renderer, "_gsp_polar_axes", None)
    if registry is None:
        registry = {}
        renderer._gsp_polar_axes = registry
    return registry


# ---------------------------------------------------------------------------------------------
# After a frame
# ---------------------------------------------------------------------------------------------


def polar_state_diagnostic(view_id: str, state: Any) -> tuple[str, ...]:
    """Named diagnostics of one ``DvzPolarAxesState`` (empty when drawn and measured)."""
    out: list[str] = []
    if int(state.status) != POLAR_AXES_STATUS_DRAWN:
        out.append(
            f"{_NOT_SUPPORTED}: the polar guide of view {view_id!r} was not drawn (native "
            f"status {int(state.status)})"
        )
    if int(state.flags) & POLAR_AXES_STATE_TEXT_ESTIMATED:
        out.append(
            f"{_TEXT_ESTIMATED}: some polar label sizes of view {view_id!r} were estimated "
            "(the font could not measure them)"
        )
    return tuple(out)


def polar_guide_diagnostics(renderer: Any, scene: Scene) -> tuple[str, ...]:
    """Diagnostics of every lowered polar guide, after a frame (never a frame failure)."""
    if not scene.polar_axis_guides:
        return ()
    registry = getattr(renderer, "_gsp_polar_axes", None) or {}
    dvz = renderer.dvz
    out: list[str] = []
    for guide in scene.polar_axis_guides:
        view = next(v for v in scene.views2d if v.id == guide.view_id)
        axes = registry.get(view.panel_id)
        if axes is None:
            continue
        state = dvz.DvzPolarAxesState()
        state.struct_size = ctypes.sizeof(state)
        if not dvz.dvz_polar_axes_state(axes, ctypes.byref(state)):
            continue
        for item in polar_state_diagnostic(view.id, state):
            if item not in out:
                out.append(item)
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------


def _unsupported(request: QueryRequest, diagnostic: str) -> QueryResult:
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.UNSUPPORTED,
        hit=False,
        panel_coordinate=request.coordinate,
        diagnostic=diagnostic,
        layout_snapshot_id=request.layout_snapshot_id,
        view_snapshot_id=request.view_snapshot_id,
    )


def _miss(request: QueryRequest) -> QueryResult:
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.MISS,
        hit=False,
        panel_coordinate=request.coordinate,
        layout_snapshot_id=request.layout_snapshot_id,
        view_snapshot_id=request.view_snapshot_id,
    )


def _transform(dvz: Any, panel: Any, src: Any, dst: Any, xy: tuple[float, float]) -> Any:
    out = (ctypes.c_double * 2)()
    ok = dvz.dvz_panel_transform_point(panel, src, dst, (ctypes.c_double * 2)(*xy), out)
    return (float(out[0]), float(out[1])) if ok else None


def native_readout(dvz: Any, panel: Any, panel_xy: tuple[float, float]) -> Any:
    """Exact float64 ``(theta, r)`` of a panel pixel (``dvz_panel_position_to_data``)."""
    out = (ctypes.c_double * 2)()
    ok = dvz.dvz_panel_position_to_data(
        panel, dvz.DVZ_PANEL_COORD_PANEL_PX, (ctypes.c_double * 2)(*panel_xy), out
    )
    return (float(out[0]), float(out[1])) if ok else None


def query_projected_panel(
    renderer: DatovizV04ProtocolRenderer, scene: Scene, view: View2D, request: QueryRequest
) -> QueryResult:
    """Native item query on the drawn geometry plus the exact native ``(theta, r)`` read-out."""
    if request.scope is not QueryScope.DATA:
        return _unsupported(
            request,
            f"{_QUERY}: scope {request.scope.value!r} on projected view {view.id!r} (polar "
            "guide geometry is not queryable; use the DATA scope)",
        )
    extra = tuple(
        p
        for p in request.requested_payload
        if p not in (QueryPayload.IDENTITY, QueryPayload.COORDINATE)
    )
    if extra or request.requested_extension_payload_kinds:
        return _unsupported(
            request,
            f"{_QUERY}: the Datoviz projected query reports identity and the exact (theta, r) "
            f"read-out only, not {tuple(p.value for p in extra)} "
            f"{request.requested_extension_payload_kinds}",
        )
    if request.hit_policy is not QueryHitPolicy.FRONTMOST:
        return _unsupported(
            request,
            f"{_QUERY}: hit policy {request.hit_policy.value!r} on projected view {view.id!r} "
            "(the native item query reports the frontmost item only)",
        )
    renderer.activate_panel(request.panel_id)
    dvz, panel = renderer.dvz, renderer.panel
    if request.coordinate_space is QueryCoordinateSpace.DATA:
        panel_xy = _transform(
            dvz,
            panel,
            dvz.DVZ_PANEL_COORD_DATA,
            dvz.DVZ_PANEL_COORD_PANEL_PX,
            (float(request.coordinate[0]), float(request.coordinate[1])),
        )
        if panel_xy is None:
            return _miss(request)
    else:
        panel_xy = (float(request.coordinate[0]), float(request.coordinate[1]))
    readout = native_readout(dvz, panel, panel_xy)
    if readout is None or not bool(projected_region_contains(view, np.array([readout]))[0]):
        return _miss(request)
    native_request = replace(
        request,
        coordinate=panel_xy,
        coordinate_space=QueryCoordinateSpace.PANEL,
        requested_payload=(QueryPayload.IDENTITY,),
    )
    result = renderer.query_panel(native_request)
    result = replace(result, request_id=request.id, panel_coordinate=request.coordinate)
    if result.status is not QueryStatus.HIT or result.visual_id is None:
        return result
    figure_xy = _transform(
        dvz, panel, dvz.DVZ_PANEL_COORD_PANEL_PX, dvz.DVZ_PANEL_COORD_FIGURE_PX, panel_xy
    )
    from ._fixed_aspect import native_plot_rect

    plot = native_plot_rect(dvz, panel)
    fx, fy = figure_xy if figure_xy is not None else panel_xy
    ndc = (2.0 * (fx - plot.x) / plot.width - 1.0, 1.0 - 2.0 * (fy - plot.y) / plot.height)
    visual = next(v for v in scene.visuals if v.id == result.visual_id)
    payload = TransformQueryPayload(
        visual_id=visual.id,
        panel_xy=panel_xy,
        plot_ndc=ndc,
        declared_coordinate_space=visual.coordinate_space.value,
        declared_space_coord=result.visual_coordinate,
        source_coord=result.visual_coordinate,
        data_coord=readout,
        inverse_status=InverseStatus.EXACT,
        view_id=view.id,
    )
    hits = tuple(
        replace(
            hit,
            data_coordinate=readout,
            extension_payload_kind=TRANSFORM_QUERY_PAYLOAD_KIND,
            extension_payload=payload,
        )
        for hit in result.hits[:1]
    )
    return replace(
        result,
        data_coordinate=readout,
        extension_payload_kind=TRANSFORM_QUERY_PAYLOAD_KIND,
        extension_payload=payload,
        hits=hits,
    )


__all__ = [
    "NATIVE_POLAR_GUIDE_CONSTANTS",
    "NATIVE_POLAR_GUIDE_RECORD_SIZES",
    "NATIVE_POLAR_GUIDE_STYLE_PREFIX",
    "NATIVE_POLAR_GUIDE_SYMBOLS",
    "apply_polar_guide",
    "configure_polar_axes",
    "configure_polar_guide_panel",
    "datoviz_polar_guide_capabilities",
    "datoviz_polar_guide_diagnostics",
    "hide_polar_axes",
    "native_readout",
    "polar_axis_style",
    "polar_guide_diagnostics",
    "polar_state_diagnostic",
    "query_projected_panel",
    "refuse_unrealized_polar_guides",
]
