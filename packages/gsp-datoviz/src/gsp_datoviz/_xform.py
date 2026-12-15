"""ARCH-XFORM-1 X4: native Datoviz lowering and negotiation of projected (polar) View2Ds.

GSP records map onto the native X1-X3 coordinate-transform API:

- ``View2D.projection`` is ``dvz_panel_set_coord_transform`` with a ``DvzCoordTransformDesc``
  (``kind = DVZ_COORD_TRANSFORM_POLAR``; params ``[theta_offset, theta_direction, r_origin]``,
  NaN ``r_origin`` meaning the radius-domain minimum), set after the panel scales and domains
  and before any attachment. Native code fits the tight projected box itself.
- ``VisualAttachment.interpolation = DATA`` on a projected panel is
  ``DvzVisualAttachDesc.interpolation = DVZ_COORD_INTERPOLATION_DATA``. Native code tessellates
  paths and triangle primitives; segments, meshes, vectors and line/point primitives would be
  reported ``UNSUPPORTED`` per attachment, so GSP refuses those pairs by name before drawing.
  On Cartesian panels DATA has no effect and is not forwarded.
- After a frame, ``dvz_panel_visual_coord_state`` reports per attachment: ``UNSUPPORTED``,
  ``BUDGET_EXCEEDED`` (4M derived vertices), depth-limited tessellation and hidden items become
  named diagnostics. The frame continues; nothing is redrawn as a chord or dropped silently.

Capability ``transform.polar.v1`` is advertised only when the runtime passes the probe: exported
symbols and constants, the matched record sizes and fields, a GPU-free float64 forward/inverse
check against the GSP registry math, and a CPU-only qualification gate for the open native
audit defects. Older runtimes and the audited ``d0d136fdc`` pin advertise nothing, and projected
scenes are refused by name. Live navigation on projected panels is refused in v1 (no polar
gestures); polar guides and exact ``(theta, r)`` queries are ``_polar_guides`` (ARCH-POLAR-1 P6).
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from contextlib import nullcontext
from types import ModuleType
from typing import TYPE_CHECKING, Any, ContextManager

import numpy as np
from gsp.protocol import (
    TRANSFORM_POLAR_CAPABILITY,
    CoordinateSpace,
    CoordTransformDiagnosticCode,
    Interpolation,
    MeshVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    SegmentVisual,
    TransformKind,
    VectorVisual,
    View2D,
    ViewKind,
    negotiate_xform_capabilities,
    polar_forward,
    scene_uses_projection,
)

from ._probe_runtime import probe_runtime
from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success

if TYPE_CHECKING:
    from gsp import Scene

    from .protocol_renderer import DatovizV04ProtocolRenderer


NATIVE_XFORM_SYMBOLS = (
    "dvz_coord_transform_desc",
    "dvz_coord_transform_forward",
    "dvz_coord_transform_inverse",
    "dvz_panel_set_coord_transform",
    "dvz_panel_coord_transform",
    "dvz_panel_visual_coord_state",
    "dvz_panel_transform_point",
)
NATIVE_XFORM_CONSTANTS = (
    "DVZ_COORD_TRANSFORM_NONE",
    "DVZ_COORD_TRANSFORM_POLAR",
    "DVZ_COORD_INTERPOLATION_CHORD",
    "DVZ_COORD_INTERPOLATION_DATA",
    "DVZ_COORD_ATTACH_DRAWN",
    "DVZ_COORD_ATTACH_UNSUPPORTED",
    "DVZ_COORD_ATTACH_BUDGET_EXCEEDED",
    "DVZ_COORD_ATTACH_PENDING",
    "DVZ_PANEL_COORD_DATA",
    "DVZ_PANEL_COORD_FIGURE_PX",
)
# Record sizes of the X1-X3 ABI (x86_64); a mismatch means a different ABI.
NATIVE_XFORM_RECORD_SIZES = (
    ("DvzCoordTransformDesc", 80),
    ("DvzVisualAttachDesc", 40),
    ("DvzCoordAttachState", 64),
)
NATIVE_XFORM_RECORD_FIELDS = (
    ("DvzCoordTransformDesc", ("struct_size", "flags", "kind", "params")),
    ("DvzVisualAttachDesc", ("interpolation",)),
    (
        "DvzCoordAttachState",
        ("struct_size", "flags", "status", "derived_vertices", "hidden_items", "worst_error_px"),
    ),
)
# DvzCoordAttachState.flags (native header defines, not exported as binding constants).
COORD_ATTACH_DEPTH_LIMITED = 1
COORD_ATTACH_ITEMS_HIDDEN = 2
COORD_ATTACH_TESSELLATED = 4
_KIND_CONSTANTS = {TransformKind.POLAR: "DVZ_COORD_TRANSFORM_POLAR"}
_CAPABILITY_KINDS = {TRANSFORM_POLAR_CAPABILITY: TransformKind.POLAR}
# Families native code reports UNSUPPORTED with DATA interpolation (CHORD only).
_CHORD_ONLY_FAMILIES = (SegmentVisual, MeshVisual, VectorVisual)
_TRIANGLES = (PrimitiveTopology.TRIANGLE_LIST, PrimitiveTopology.TRIANGLE_STRIP)
_FIELD = CoordTransformDiagnosticCode.PROJECTED_FIELD_UNSUPPORTED.value
_INTERP = CoordTransformDiagnosticCode.INTERPOLATION_NOT_SUPPORTED.value
_PROBE_THETA = (-7.0, -math.pi, 0.0, 0.3, math.pi / 2, 2.0, 6.5, 1.0e3)
_PROBE_RHO = (0.0, 1.0e-9, 0.25, 1.0, 3.5, 1.0e3)


# ---------------------------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------------------------

_DIAGNOSTICS_CACHE: dict[str, tuple[str, ...]] = {}


def datoviz_xform_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Why this runtime does not realize ``transform.polar.v1`` (empty when it does).

    Cached per loaded runtime module: the qualification gate builds one CPU-only native
    scene (no device, no GPU resource). Other facades are probed on every call.
    """
    if not isinstance(dvz, ModuleType):
        return _probe(dvz)
    key = f"{dvz.__name__}:{getattr(dvz, '__file__', '')}"
    if key not in _DIAGNOSTICS_CACHE:
        _DIAGNOSTICS_CACHE[key] = _probe(dvz)
    return _DIAGNOSTICS_CACHE[key]


def datoviz_xform_capabilities(dvz: Any) -> tuple[str, ...]:
    """``LayoutCapability.view2d_transforms`` for this runtime."""
    return (TRANSFORM_POLAR_CAPABILITY,) if not datoviz_xform_diagnostics(dvz) else ()


def _probe(dvz: Any) -> tuple[str, ...]:
    missing = [
        name for name in (*NATIVE_XFORM_SYMBOLS, *NATIVE_XFORM_CONSTANTS) if not hasattr(dvz, name)
    ]
    if missing:
        return (f"datoviz_xform_api_missing:{','.join(missing)}",)
    out: list[str] = []
    for record, size in NATIVE_XFORM_RECORD_SIZES:
        cls = getattr(dvz, record, None)
        try:
            actual = ctypes.sizeof(cls) if cls is not None else None
        except TypeError:
            actual = None
        if actual != size:
            out.append(f"datoviz_xform_record_size:{record}={actual}!={size}")
    for record, names in NATIVE_XFORM_RECORD_FIELDS:
        fields = {item[0] for item in getattr(getattr(dvz, record, None), "_fields_", ())}
        absent = [name for name in names if name not in fields]
        if absent:
            out.append(f"datoviz_xform_record_fields:{record}:{','.join(absent)}")
    if out:
        return tuple(out)
    dvz = probe_runtime(dvz)
    try:
        if not _polar_entry_matches(dvz):
            return ("datoviz_xform_polar_mismatch: native forward/inverse differ from GSP",)
    except Exception as exc:  # noqa: BLE001 - any binding failure means "not realized"
        return (f"datoviz_xform_polar_probe_failed:{type(exc).__name__}",)
    return tuple(_qualification_gaps(dvz))


def _native_desc(dvz: Any, kind: TransformKind, params: tuple[float, ...]) -> Any:
    desc = dvz.dvz_coord_transform_desc()
    desc.kind = int(getattr(dvz, _KIND_CONSTANTS[kind]))
    for index, value in enumerate(params):
        desc.params[index] = float(value)
    return desc


def _native_points(dvz: Any, desc: Any, points: np.ndarray, *, inverse: bool) -> np.ndarray:
    src = np.ascontiguousarray(points, dtype=np.float64)
    dst = np.zeros_like(src)
    fn = dvz.dvz_coord_transform_inverse if inverse else dvz.dvz_coord_transform_forward
    ptr = ctypes.POINTER(ctypes.c_double)
    rc = fn(ctypes.byref(desc), len(src), src.ctypes.data_as(ptr), dst.ctypes.data_as(ptr))
    if rc != 0:
        raise DatovizV04Unsupported(
            f"{CoordTransformDiagnosticCode.PARAMS_INVALID.value}: the native transform refused "
            "the descriptor"
        )
    return dst


def _polar_entry_matches(dvz: Any) -> bool:
    """GPU-free check of the standalone native polar entry against the GSP float64 math.

    The standalone entry takes ``(theta, rho)`` with ``rho`` already relative to the pole
    (offset and direction are panel-level), so it is compared with ``polar_forward``.
    """
    theta, rho = np.meshgrid(np.array(_PROBE_THETA), np.array(_PROBE_RHO))
    points = np.column_stack([theta.ravel(), rho.ravel()])
    desc = _native_desc(dvz, TransformKind.POLAR, (0.0, 1.0, 0.0))
    native = _native_points(dvz, desc, points, inverse=False)
    expected = polar_forward(points[:, 0], points[:, 1])
    if not np.allclose(native, expected, rtol=1e-12, atol=1e-12):
        return False
    back = _native_points(dvz, desc, native, inverse=True)
    again = _native_points(dvz, desc, back, inverse=False)
    return bool(np.allclose(again, native, rtol=1e-12, atol=1e-12))


def _qualification_gaps(dvz: Any) -> list[str]:
    """CPU-only behavioural checks of the open native polar audit (empty when fixed).

    PA2: a refused ``dvz_panel_set_view2d`` on a POLAR panel must not change the panel. The
    audited ``d0d136fdc`` pin commits the new X domain and view settings before refusing.
    """
    try:
        atomic = _silenced_native_log(lambda: _view2d_refusal_is_atomic(dvz))
    except Exception as exc:  # noqa: BLE001 - a probe failure is not a qualification
        return [f"datoviz_xform_unqualified:PA2_probe_failed:{type(exc).__name__}"]
    if not atomic:
        return [
            "datoviz_xform_unqualified:PA2 refused dvz_panel_set_view2d changes a POLAR panel "
            "(native polar audit PA1/PA2/PA3 open at d0d136fdc)"
        ]
    return []


def _view2d_refusal_is_atomic(dvz: Any) -> bool:
    scene = dvz.dvz_scene()
    try:
        figure = dvz.dvz_figure(scene, 400, 400, 0)
        panel = dvz.dvz_panel_full(figure)
        dvz.dvz_panel_set_domain(panel, dvz.DVZ_DIM_X, 0.0, 2.0 * math.pi)
        dvz.dvz_panel_set_domain(panel, dvz.DVZ_DIM_Y, 0.0, 1.0)
        view = dvz.dvz_panel_view2d_desc()
        view.has_domain_x, view.domain_x[0], view.domain_x[1] = True, 0.0, math.pi
        view.has_domain_y, view.domain_y[0], view.domain_y[1] = True, 0.0, 1.0
        if dvz.dvz_panel_set_view2d(panel, ctypes.byref(view)) != 0:
            return False
        desc = _native_desc(dvz, TransformKind.POLAR, (0.0, 1.0, 0.5))
        if dvz.dvz_panel_set_coord_transform(panel, ctypes.byref(desc)) != 0:
            return False

        def pixel() -> tuple[bool, float, float]:
            out = (ctypes.c_double * 2)()
            ok = dvz.dvz_panel_transform_point(
                panel,
                dvz.DVZ_PANEL_COORD_DATA,
                dvz.DVZ_PANEL_COORD_FIGURE_PX,
                (ctypes.c_double * 2)(math.pi / 2, 0.9),
                out,
            )
            return bool(ok), float(out[0]), float(out[1])

        before = pixel()
        # r_origin 0.5 above the new radius maximum 0.3: the call must be refused atomically.
        view.domain_x[0], view.domain_x[1] = 0.0, 2.0 * math.pi
        view.domain_y[0], view.domain_y[1] = 0.0, 0.3
        refused = dvz.dvz_panel_set_view2d(panel, ctypes.byref(view)) != 0
        return refused and pixel() == before
    finally:
        dvz.dvz_scene_destroy(scene)


def _silenced_native_log(fn: Any) -> Any:
    """Run ``fn`` with file descriptor 2 redirected: the probe's refusal logs an error."""
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):
        return fn()
    try:
        with open(os.devnull, "wb") as devnull:
            os.dup2(devnull.fileno(), 2)
            return fn()
    finally:
        os.dup2(saved, 2)
        os.close(saved)


# ---------------------------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------------------------


def refuse_unrealized_xform(
    scene: Scene, advertised: tuple[str, ...], dvz: Any, *, consumed_layout: bool
) -> None:
    """Refuse, by name and before any native resource exists, what this renderer cannot draw."""
    if not scene_uses_projection(scene):
        return
    missing = negotiate_xform_capabilities(scene, advertised)
    if missing:
        reasons = datoviz_xform_diagnostics(dvz) if dvz is not None else ()
        detail = f" ({'; '.join(reasons)})" if reasons else ""
        raise DatovizV04Unsupported("; ".join(missing) + detail)
    if consumed_layout:
        raise DatovizV04Unsupported(
            f"{_FIELD}: projected views need adapter-resolved layout, not a consumed layout "
            "snapshot"
        )
    if scene.figure_layers:
        raise DatovizV04Unsupported(f"{_FIELD}: figure layers on a scene with projected views")
    projected = {view.id for view in scene.views2d if view.kind is ViewKind.VIEW2D_PROJECTED}
    visuals = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if attachment.view_id not in projected:
            continue
        visual = visuals[attachment.visual_id]
        if attachment.interpolation is Interpolation.DATA:
            if isinstance(visual, _CHORD_ONLY_FAMILIES) or (
                isinstance(visual, PrimitiveVisual) and visual.topology not in _TRIANGLES
            ):
                raise DatovizV04Unsupported(
                    f"{_INTERP}: DATA interpolation of {type(visual).__name__} {visual.id!r} on "
                    "a projected view (native tessellation covers paths and triangle "
                    "primitives)"
                )


def refuse_projected_navigation(renderer: Any, view: View2D) -> None:
    """Refuse, by name and before any mutation, a raw View2D navigation on a projected panel.

    ARCH-XFORM-1 v1 has no projected navigation (no polar gestures). The session never enables
    it; this guards the raw renderer entry point. The incoming view, the active view and the
    stored view of the incoming view's panel must all be Cartesian.
    """
    states = getattr(renderer, "_panel_states", None) or {}
    stored = states.get(getattr(view, "panel_id", None))
    _refuse_projected_views((view, renderer.view, None if stored is None else stored.view))


def refuse_projected_navigation_target(renderer: Any, view: View2D) -> None:
    """Refuse, by name and before any mutation, enabling live navigation on a projected panel.

    ``enable_gsp_view2d_navigation`` first activates the requested view's panel, so the
    controller drives that panel. Only the requested view and the driven panel's view are
    checked: a Cartesian panel stays navigable while another, projected panel is active. A
    renderer with one retained panel never switches, so its active view is the driven one.
    """
    states = getattr(renderer, "_panel_states", None) or {}
    panel_id = getattr(view, "panel_id", None)
    stored = states.get(panel_id)
    driven = [None if stored is None else stored.view]
    if panel_id == getattr(renderer, "panel_id", None) or len(states) <= 1:
        driven.append(renderer.view)
    _refuse_projected_views((view, *driven))


def _refuse_projected_views(views: tuple[Any, ...]) -> None:
    for candidate in views:
        if isinstance(candidate, View2D) and candidate.kind is ViewKind.VIEW2D_PROJECTED:
            raise DatovizV04Unsupported(
                f"{_FIELD}: live navigation of projected view {candidate.id!r} on panel "
                f"{candidate.panel_id!r} is refused in v1"
            )


# ---------------------------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------------------------


def apply_projection(dvz: Any, panel: Any, view: View2D) -> None:
    """Set a projected view's native coordinate transform (after scales and domains)."""
    if view.kind is not ViewKind.VIEW2D_PROJECTED or view.projection is None:
        return
    projection = view.projection
    desc = _native_desc(dvz, projection.kind, projection.native_params())
    _require_datoviz_success(
        dvz.dvz_panel_set_coord_transform(panel, ctypes.byref(desc)),
        f"{CoordTransformDiagnosticCode.TRANSFORM_NOT_SUPPORTED.value}: Datoviz refused the "
        f"{projection.kind.value} projection of view {view.id!r}",
    )


def attach_interpolation_for(scene: Scene, panel_id: str, visual_id: str) -> ContextManager[None]:
    """Bind one visual's DATA interpolation on a projected panel (CHORD and Cartesian: no-op)."""
    from .native_api import attach_interpolation

    view = scene.primary_view_for_panel(panel_id)
    if not isinstance(view, View2D) or view.kind is not ViewKind.VIEW2D_PROJECTED:
        return nullcontext()
    attachment = next(
        (a for a in scene.attachments if a.visual_id == visual_id and a.panel_id == panel_id),
        None,
    )
    if attachment is None or attachment.interpolation is not Interpolation.DATA:
        return nullcontext()
    return attach_interpolation(Interpolation.DATA)


def projected_image_items(view: Any, visual: Any) -> dict[str, np.ndarray] | None:
    """Generated-quad attributes of a DATA image on a projected panel, else None.

    Native projected images sample through the GPU inverse only from generated quads: one
    item with ``position`` (corner), signed ``extent``, ``anchor`` (-1, -1: the corner) and a
    top-origin ``tex_rect``. Explicit vertex quads are refused per attachment by native code.
    """
    if not isinstance(view, View2D) or view.kind is not ViewKind.VIEW2D_PROJECTED:
        return None
    if getattr(visual, "coordinate_space", None) is not CoordinateSpace.DATA:
        return None
    left, right, bottom, top = (float(v) for v in visual.extent)
    upper = getattr(visual.origin, "value", visual.origin) == "upper"
    return {
        "position": np.array([[left, bottom, 0.0]], dtype=np.float32),
        "extent": np.array([[right - left, top - bottom]], dtype=np.float32),
        "anchor": np.array([[-1.0, -1.0]], dtype=np.float32),
        # Generated quads take top-origin UV bounds at (left, bottom) then (right, top).
        "tex_rect": np.array(
            [[0.0, 1.0, 1.0, 0.0] if upper else [0.0, 0.0, 1.0, 1.0]], dtype=np.float32
        ),
    }


# ---------------------------------------------------------------------------------------------
# Per-attachment states (after a frame)
# ---------------------------------------------------------------------------------------------


def coord_state_diagnostic(visual_id: str, state: Any, dvz: Any) -> tuple[str, ...]:
    """Named diagnostics of one ``DvzCoordAttachState`` (empty when drawn as asked)."""
    status = int(state.status)
    flags = int(state.flags)
    out: list[str] = []
    if status == int(dvz.DVZ_COORD_ATTACH_UNSUPPORTED):
        out.append(
            f"{CoordTransformDiagnosticCode.ATTACH_UNSUPPORTED.value}: {visual_id!r} was not "
            "drawn (the runtime cannot project this attachment)"
        )
    elif status == int(dvz.DVZ_COORD_ATTACH_BUDGET_EXCEEDED):
        out.append(
            f"{CoordTransformDiagnosticCode.ATTACH_BUDGET_EXCEEDED.value}: {visual_id!r} was not "
            f"drawn ({int(state.derived_vertices)} derived vertices over the tessellation budget)"
        )
    if flags & COORD_ATTACH_DEPTH_LIMITED:
        out.append(
            f"{CoordTransformDiagnosticCode.ATTACH_DEPTH_LIMITED.value}: {visual_id!r} "
            f"tessellation stopped at its depth limit (worst error {float(state.worst_error_px):.3g}"
            " px)"
        )
    if flags & COORD_ATTACH_ITEMS_HIDDEN:
        out.append(
            f"{CoordTransformDiagnosticCode.ATTACH_ITEMS_HIDDEN.value}: {visual_id!r} hid "
            f"{int(state.hidden_items)} items outside the projection domain"
        )
    return tuple(out)


def projected_attachment_diagnostics(
    renderer: DatovizV04ProtocolRenderer, scene: Scene
) -> tuple[str, ...]:
    """Diagnostics of every DATA attachment of the projected panels, after a frame."""
    if not scene_uses_projection(scene):
        # No-projection identity: never touch the renderer or runtime.
        return ()
    dvz = getattr(renderer, "dvz", None)
    if dvz is None or not hasattr(dvz, "dvz_panel_visual_coord_state"):
        return ()
    out: list[str] = []
    for view in scene.views2d:
        if view.kind is not ViewKind.VIEW2D_PROJECTED:
            continue
        panel = (
            renderer.panel
            if view.panel_id == renderer.panel_id
            else renderer._panel_states[view.panel_id].panel
        )
        for visual in scene.visuals_for_panel(view.panel_id):
            if getattr(visual, "coordinate_space", None) is not CoordinateSpace.DATA:
                continue
            handles = renderer.visuals.get(visual.id)
            for handle in handles if isinstance(handles, tuple) else (handles,):
                if handle is None:
                    continue
                state = dvz.DvzCoordAttachState()
                state.struct_size = ctypes.sizeof(state)
                try:
                    found = dvz.dvz_panel_visual_coord_state(panel, handle, ctypes.byref(state))
                except (ctypes.ArgumentError, TypeError):
                    # Batched text handles are not visuals: text has no projected edges.
                    continue
                if not found:
                    continue
                for item in coord_state_diagnostic(visual.id, state, dvz):
                    if item not in out:
                        out.append(item)
    return tuple(out)


__all__ = [
    "COORD_ATTACH_DEPTH_LIMITED",
    "COORD_ATTACH_ITEMS_HIDDEN",
    "COORD_ATTACH_TESSELLATED",
    "NATIVE_XFORM_CONSTANTS",
    "NATIVE_XFORM_RECORD_SIZES",
    "NATIVE_XFORM_SYMBOLS",
    "apply_projection",
    "attach_interpolation_for",
    "coord_state_diagnostic",
    "datoviz_xform_capabilities",
    "datoviz_xform_diagnostics",
    "projected_attachment_diagnostics",
    "refuse_projected_navigation",
    "refuse_projected_navigation_target",
    "refuse_unrealized_xform",
]
