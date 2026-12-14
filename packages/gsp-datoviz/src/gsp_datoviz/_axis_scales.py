"""Lower GSP-SCENE-029 View2D scales and GSP-SCENE-030 log ticks to native Datoviz.

Follows the native axis-scale contract (``datoviz.native-axis-scale.contract/v1``,
revision 1): ``dvz_axis_scale_desc``/``dvz_panel_set_scale`` with ``DvzAxisScaleDesc``
(40 bytes) and ``DvzAxisTickPolicy.log_numticks``. Positions, view ranges and tick
values stay in DATA units; Datoviz applies the scale per attachment (Stage A). The
adapter advertises only what the loaded runtime realizes, so an older runtime keeps
refusing nonlinear views (``GSP_VIEW2D_UNSUPPORTED_SCALE``) instead of drawing them linear.
"""

from __future__ import annotations

import ctypes
from typing import Any

from gsp.protocol import (
    VIEW2D_SCALE_LOG_CAPABILITY,
    VIEW2D_SCALE_SYMLOG_CAPABILITY,
    AxisScale,
    AxisScaleKind,
    MinorTickKind,
    CoordinateSpace,
    ImageVisual,
    SphereVisual,
    TextVisual,
    VectorVisual,
    LogNonpositive,
    TickSpec,
    TickSpecKind,
    TransformDiagnosticCode,
    View2D,
)

from ._probe_runtime import probe_runtime
from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success

AXIS_SCALE_DESC_SIZE = 40
_SCALE_SYMBOLS = ("dvz_axis_scale_desc", "dvz_panel_set_scale")
_UNSUPPORTED = TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value
# GSP-SCENE-034: the initial view needs more minor ticks than Datoviz draws per axis
# (DVZ_AXIS_MAX_MINOR_TICKS); Datoviz then draws none, so the adapter refuses.
MINOR_TICKS_OVERFLOW = "GSP_AXIS_MINOR_TICKS_OVERFLOW"
MINOR_TICKS_UNSUPPORTED = "GSP_AXIS_MINOR_TICKS_UNSUPPORTED"
EXPLICIT_TICKS_OVERFLOW = "GSP_AXIS_EXPLICIT_TICKS_OVERFLOW"
# dvz_axis_set_ticks accepts at most 64 explicit ticks per axis (it fails above that).
EXPLICIT_TICKS_MAX = 64
# Matrix guides (DESIGN-r2): private capabilities and fail-closed diagnostics.
MAXN_TICKS_CAPABILITY = "ticks.auto-maxn-integer-v1"
MIRROR_CAPABILITY = "guide.mirror-tick-marks-v1"
MAXN_TICKS_UNSUPPORTED = "GSP_AXIS_MAXN_TICKS_UNSUPPORTED"
MAXN_TICKS_REFUSED = "GSP_AXIS_MAXN_TICKS_REFUSED"
MAXN_TICKS_MISMATCH = "GSP_AXIS_MAXN_TICKS_MISMATCH"
MAXN_TICKS_STALE = "GSP_AXIS_MAXN_TICKS_STALE"
MIRROR_UNSUPPORTED = "GSP_AXIS_MIRROR_UNSUPPORTED"
_MINOR_SYMBOLS = ("dvz_axis_minor_tick_state", "dvz_axis_set_minor_ticks")


def _struct_fields(struct_type: Any) -> set[str]:
    return {field[0] for field in getattr(struct_type, "_fields_", ())}


def axis_scale_ready(dvz: Any) -> bool:
    """Whether the runtime exposes native axis scales (contract probe)."""
    if dvz is None or not all(hasattr(dvz, name) for name in _SCALE_SYMBOLS):
        return False
    desc_type = getattr(dvz, "DvzAxisScaleDesc", None)
    try:
        return ctypes.sizeof(desc_type) == AXIS_SCALE_DESC_SIZE
    except TypeError:
        return False


def auto_log_ticks_ready(dvz: Any) -> bool:
    """Whether log axes generate GSP-SCENE-030 auto-log-v1 ticks natively."""
    policy_type = getattr(dvz, "DvzAxisTickPolicy", None) if dvz is not None else None
    return axis_scale_ready(dvz) and "log_numticks" in _struct_fields(policy_type)


def minor_ticks_ready(dvz: Any) -> bool:
    """Whether the runtime realizes GSP-SCENE-034 minor ticks (native minor contract r2).

    Needs the minor locator policy fields, fixed minor ticks and the minor tick state
    query that reports overflow instead of drawing a partial set.
    """
    if not auto_log_ticks_ready(dvz) or not all(hasattr(dvz, name) for name in _MINOR_SYMBOLS):
        return False
    fields = _struct_fields(getattr(dvz, "DvzAxisTickPolicy", None))
    return {"minor_locator", "minor_ndivs", "minor_sub_count", "minor_subs"} <= fields and all(
        hasattr(dvz, name)
        for name in (
            "DVZ_AXIS_MINOR_LOCATOR_AUTO",
            "DVZ_AXIS_MINOR_STATUS_OVERFLOW",
            "DvzAxisMinorTickState",
        )
    )


def symlog_ready(dvz: Any) -> bool:
    """Whether symlog axes and their GSP-SCENE-034 auto-symlog-v1 ticks are native.

    The symlog majors, labels and minors were validated against Matplotlib with the
    native minor contract, so symlog is advertised only with it.
    """
    return minor_ticks_ready(dvz) and hasattr(dvz, "DVZ_AXIS_SCALE_SYMLOG")


def maxn_ticks_ready(dvz: Any) -> bool:
    """Private capability ticks.auto-maxn-integer-v1 (matrix guides, DESIGN-r2)."""
    policy_type = getattr(dvz, "DvzAxisTickPolicy", None) if dvz is not None else None
    state_type = getattr(dvz, "DvzAxisMajorTickState", None) if dvz is not None else None
    return (
        minor_ticks_ready(dvz)
        and "major_locator" in _struct_fields(policy_type)
        and {"status", "generation", "count", "values", "labels"} <= _struct_fields(state_type)
        and all(
            hasattr(dvz, name)
            for name in (
                "dvz_axis_major_tick_state",
                "DVZ_AXIS_MAJOR_LOCATOR_MAXN_INTEGER_V1",
                "DVZ_AXIS_MAJOR_STATUS_OK",
            )
        )
    )


def mirror_ready(dvz: Any) -> bool:
    """Private capability guide.mirror-tick-marks-v1 (matrix guides, DESIGN-r2 R5)."""
    return dvz is not None and all(
        hasattr(dvz, name)
        for name in (
            "dvz_axis_set_mirror",
            "dvz_axis_mirror_desc",
            "DVZ_AXIS_MIRROR_MAJOR_MARKS",
            "DVZ_AXIS_MIRROR_SPINE",
        )
    )


def private_axis_capabilities(dvz: Any) -> tuple[str, ...]:
    """Provider-private capabilities; never part of the public AxisProviderCapability."""
    out: tuple[str, ...] = ()
    if maxn_ticks_ready(dvz):
        out += (MAXN_TICKS_CAPABILITY,)
    if mirror_ready(dvz):
        out += (MIRROR_CAPABILITY,)
    return out


def apply_axis_mirror(dvz: Any, axis: Any, guide: Any) -> None:
    """Set (or clear) the guide's mirror marks and spine on its native primary axis."""
    if not mirror_ready(dvz):
        if guide.mirror_tick_marks or guide.mirror_spine_visible:
            raise DatovizV04Unsupported(
                f"{MIRROR_UNSUPPORTED}: the Datoviz runtime cannot mirror guide {guide.id!r}"
            )
        return
    desc = dvz.dvz_axis_mirror_desc()
    parts = 0
    if guide.mirror_tick_marks:
        parts |= int(dvz.DVZ_AXIS_MIRROR_MAJOR_MARKS)
    if guide.mirror_spine_visible:
        parts |= int(dvz.DVZ_AXIS_MIRROR_SPINE)
    desc.parts = parts
    _require_datoviz_success(
        dvz.dvz_axis_set_mirror(axis, ctypes.byref(desc)),
        f"{MIRROR_UNSUPPORTED}: Datoviz refused the mirror of guide {guide.id!r}",
    )


class MaxnCheck:
    """One auto-maxn-integer-v1 axis whose committed ticks gate every readback (R3)."""

    __slots__ = ("guide_id", "panel_id", "axis", "spec", "base_view", "navigated", "generation")

    def __init__(self, guide_id: str, panel_id: Any, axis: Any, spec: TickSpec, view: Any):
        self.guide_id = guide_id
        self.panel_id = panel_id
        self.axis = axis
        self.spec = spec
        self.base_view = view
        self.navigated = False
        self.generation = 0


def verify_committed_major_ticks(dvz: Any, checks: Any) -> None:
    """Fail closed unless every MAXN axis committed exactly the producer's source reading.

    Called after the frame is prepared and before any pixel readback (DESIGN-r2 R3/R8):
    the status must be OK, the generation nonzero, and the committed float64 values and
    UTF-8 labels equal to the TickSpec source witness. A navigated view fails: the
    witness covers the static source view only.
    """
    for check in checks:
        name = check.guide_id
        if check.navigated:
            raise DatovizV04Unsupported(
                f"{MAXN_TICKS_STALE}: axis guide {name!r} left its source view; "
                "auto-maxn-integer-v1 is static-only"
            )
        state = dvz.DvzAxisMajorTickState()
        state.struct_size = ctypes.sizeof(dvz.DvzAxisMajorTickState)
        _require_datoviz_success(
            dvz.dvz_axis_major_tick_state(check.axis, ctypes.byref(state)),
            "Datoviz major tick state query failed",
        )
        if int(state.status) != int(dvz.DVZ_AXIS_MAJOR_STATUS_OK) or int(state.generation) == 0:
            raise DatovizV04Unsupported(
                f"{MAXN_TICKS_REFUSED}: axis guide {name!r} committed no ticks "
                f"(status {int(state.status)}, reason {int(state.reason)})"
            )
        count = int(state.count)
        values = [float(state.values[i]) for i in range(count)]
        labels = [bytes(state.labels[i]).split(b"\0", 1)[0].decode("utf-8") for i in range(count)]
        expected = list(check.spec.source_values)
        if (
            len(values) != len(expected)
            or any(a.hex() != b.hex() for a, b in zip(values, expected))
            or labels != list(check.spec.source_labels)
        ):
            raise DatovizV04Unsupported(
                f"{MAXN_TICKS_MISMATCH}: axis guide {name!r} committed {values}/{labels}, "
                f"the source shows {expected}/{list(check.spec.source_labels)}"
            )
        check.generation = int(state.generation)


def supported_minor_tick_kinds(dvz: Any) -> tuple[str, ...]:
    """``AxisProviderCapability.minor_tick_kinds`` for this runtime."""
    return tuple(kind.value for kind in MinorTickKind) if minor_ticks_ready(dvz) else ()


def advertised_view2d_scales(dvz: Any) -> tuple[str, ...]:
    """``LayoutCapability.view2d_scales`` for this runtime."""
    scales: tuple[str, ...] = ()
    if auto_log_ticks_ready(dvz):
        scales += (VIEW2D_SCALE_LOG_CAPABILITY,)
    if symlog_ready(dvz):
        scales += (VIEW2D_SCALE_SYMLOG_CAPABILITY,)
    return scales


def set_panel_scales(dvz: Any, panel: Any, view: View2D) -> None:
    """Set both axis scales of ``panel`` before its DATA domains are applied.

    Linear axes are set too when the runtime has scales, so a retained update that
    returns an axis to linear takes effect. Without native scales, a nonlinear axis
    is refused.
    """
    ready = axis_scale_ready(dvz)
    dims = (
        (getattr(dvz, "DVZ_DIM_X", 0), view.x_scale),
        (getattr(dvz, "DVZ_DIM_Y", 1), view.y_scale),
    )
    for dim, scale in dims:
        if scale.kind is AxisScaleKind.LINEAR and not ready:
            continue
        if scale.kind is not AxisScaleKind.LINEAR and (
            not ready or scale.capability not in advertised_view2d_scales(dvz)
        ):
            raise DatovizV04Unsupported(
                f"{_UNSUPPORTED}: the Datoviz runtime does not realize a {scale.kind.value} axis"
            )
        desc = native_scale_desc(dvz, scale)
        _require_datoviz_success(
            dvz.dvz_panel_set_scale(panel, dim, desc),
            f"Datoviz rejected the {scale.kind.value} axis scale",
        )


def native_scale_desc(dvz: Any, scale: AxisScale) -> Any:
    """The native ``DvzAxisScaleDesc`` of one GSP axis scale (also used for twin domains)."""
    desc = dvz.dvz_axis_scale_desc()
    if scale.kind is AxisScaleKind.LOG:
        desc.kind = int(dvz.DVZ_AXIS_SCALE_LOG)
        desc.base = float(scale.base)
        desc.nonpositive = int(
            dvz.DVZ_AXIS_SCALE_NONPOSITIVE_MASK
            if scale.nonpositive is LogNonpositive.MASK
            else dvz.DVZ_AXIS_SCALE_NONPOSITIVE_CLIP
        )
    elif scale.kind is AxisScaleKind.SYMLOG:
        desc.kind = int(dvz.DVZ_AXIS_SCALE_SYMLOG)
        desc.base = float(scale.base)
        desc.linthresh = float(scale.linthresh)
        desc.linscale = float(scale.linscale)
    return desc


def auto_log_spec(spec: TickSpec) -> TickSpec | None:
    """The guide's tick spec when it needs a native tick policy, else None.

    That is auto-log-v1 and auto-symlog-v1 ticks and any GSP-SCENE-034 minor ticks.
    """
    if spec.kind in (
        TickSpecKind.AUTO_LOG_V1,
        TickSpecKind.AUTO_SYMLOG_V1,
        TickSpecKind.AUTO_MAXN_INTEGER_V1,
    ):
        return spec
    return spec if spec.minor is not None else None


def shows_minor_ticks(spec: TickSpec | None) -> bool:
    """Whether the guide draws minor ticks (auto-log minors or a GSP-SCENE-034 spec)."""
    return spec is not None and (spec.minor_visible or spec.minor is not None)


def apply_log_tick_policy(policy: Any, spec: TickSpec | None, dvz: Any = None) -> None:
    """Map a guide's tick spec to the native ``DvzAxisTickPolicy``.

    auto-log-v1 ``target_count`` (Matplotlib numticks) becomes ``log_numticks``, where
    ``None`` means Matplotlib's ``'auto'`` (0). GSP-SCENE-034 automatic minor ticks
    select ``DVZ_AXIS_MINOR_LOCATOR_AUTO`` with ``minor_ndivs`` (0 is ``n='auto'``) or
    ``minor_subs``. Explicit minor ticks are set by ``apply_minor_ticks``.
    """
    if spec is None:
        return
    if spec.kind is TickSpecKind.AUTO_MAXN_INTEGER_V1:
        # Parameter-free (DESIGN-r2 R4): every other policy field keeps its default, so
        # the theme's minimum pixel spacing set by the caller is undone here.
        if dvz is None or not maxn_ticks_ready(dvz):
            raise DatovizV04Unsupported(
                f"{MAXN_TICKS_UNSUPPORTED}: the Datoviz runtime cannot generate "
                "auto-maxn-integer-v1 ticks"
            )
        defaults = dvz.dvz_axis_tick_policy()
        ctypes.memmove(ctypes.byref(policy), ctypes.byref(defaults), ctypes.sizeof(policy))
        policy.major_locator = int(dvz.DVZ_AXIS_MAJOR_LOCATOR_MAXN_INTEGER_V1)
        return
    if spec.kind is TickSpecKind.AUTO_LOG_V1:
        if not hasattr(policy, "log_numticks"):
            raise DatovizV04Unsupported(
                f"{_UNSUPPORTED}: the Datoviz runtime cannot generate auto-log-v1 ticks"
            )
        policy.log_numticks = int(spec.target_count or 0)
    minor = spec.minor
    if minor is None or minor.kind is MinorTickKind.EXPLICIT:
        return
    if dvz is None or not minor_ticks_ready(dvz):
        raise DatovizV04Unsupported(
            f"{MINOR_TICKS_UNSUPPORTED}: the Datoviz runtime cannot place "
            f"{minor.kind.value} minor ticks"
        )
    policy.minor_locator = int(dvz.DVZ_AXIS_MINOR_LOCATOR_AUTO)
    if minor.kind is MinorTickKind.AUTO_LINEAR_V1:
        policy.minor_ndivs = int(minor.divisions or 0)
    else:
        if len(minor.subs) > len(policy.minor_subs):
            raise DatovizV04Unsupported(
                f"{MINOR_TICKS_UNSUPPORTED}: Datoviz holds at most "
                f"{len(policy.minor_subs)} symlog minor subs"
            )
        policy.minor_sub_count = len(minor.subs)
        for index, value in enumerate(minor.subs):
            policy.minor_subs[index] = float(value)


def apply_minor_ticks(dvz: Any, axis: Any, spec: TickSpec | None) -> None:
    """Set (or clear) the axis's GSP-SCENE-034 explicit minor ticks."""
    if not minor_ticks_ready(dvz):
        if spec is not None and spec.minor is not None:
            raise DatovizV04Unsupported(
                f"{MINOR_TICKS_UNSUPPORTED}: the Datoviz runtime cannot place minor ticks"
            )
        return
    values = None
    if spec is not None and spec.minor is not None and spec.minor.kind is MinorTickKind.EXPLICIT:
        values = list(spec.minor.values)
    result = dvz.dvz_axis_set_minor_ticks(axis, values)
    if values is not None:
        _require_datoviz_success(
            result, f"{MINOR_TICKS_UNSUPPORTED}: Datoviz rejected the explicit minor ticks"
        )


def refuse_unrealized_minor_ticks(dvz: Any, guides: Any) -> None:
    """Preflight: refuse GSP-SCENE-034/035 guide content this runtime cannot draw."""
    kinds = set(supported_minor_tick_kinds(dvz))
    for guide in guides:
        minor = guide.tick_spec.minor
        if minor is not None and minor.kind.value not in kinds:
            raise DatovizV04Unsupported(
                f"{MINOR_TICKS_UNSUPPORTED}: the Datoviz runtime cannot place "
                f"{minor.kind.value} minor ticks ({guide.id!r})"
            )
        if guide.tick_spec.kind is TickSpecKind.AUTO_SYMLOG_V1 and not symlog_ready(dvz):
            raise DatovizV04Unsupported(
                f"{_UNSUPPORTED}: the Datoviz runtime cannot generate auto-symlog-v1 ticks"
            )
        if guide.tick_spec.kind is TickSpecKind.AUTO_MAXN_INTEGER_V1 and not maxn_ticks_ready(dvz):
            raise DatovizV04Unsupported(
                f"{MAXN_TICKS_UNSUPPORTED}: the Datoviz runtime cannot generate "
                f"auto-maxn-integer-v1 ticks ({guide.id!r})"
            )
        mirrored = getattr(guide, "mirror_tick_marks", False) or getattr(
            guide, "mirror_spine_visible", False
        )
        if mirrored and not mirror_ready(dvz):
            raise DatovizV04Unsupported(
                f"{MIRROR_UNSUPPORTED}: the Datoviz runtime cannot mirror guide {guide.id!r}"
            )


def refuse_explicit_tick_overflow(guides: Any) -> None:
    """Preflight: refuse explicit major ticks beyond what one native axis holds."""
    for guide in guides:
        count = len(guide.tick_spec.explicit_values)
        if guide.tick_spec.kind is TickSpecKind.EXPLICIT and count > EXPLICIT_TICKS_MAX:
            raise DatovizV04Unsupported(
                f"{EXPLICIT_TICKS_OVERFLOW}: {guide.id!r} has {count} explicit ticks; a "
                f"Datoviz axis holds at most {EXPLICIT_TICKS_MAX}"
            )


def refuse_minor_tick_overflow(dvz: Any, axis: Any, guide_id: str) -> None:
    """Refuse an axis whose current view needs more minor ticks than Datoviz draws.

    Datoviz draws no minor tick at all on such an axis (all-or-nothing overflow), so the
    adapter refuses the initial view instead of reporting complete minor ticks.
    """
    if not minor_ticks_ready(dvz):
        return
    state = dvz.DvzAxisMinorTickState()
    state.struct_size = ctypes.sizeof(dvz.DvzAxisMinorTickState)
    _require_datoviz_success(
        dvz.dvz_axis_minor_tick_state(axis, ctypes.byref(state)),
        "Datoviz minor tick state query failed",
    )
    if int(state.status) == int(dvz.DVZ_AXIS_MINOR_STATUS_OVERFLOW):
        raise DatovizV04Unsupported(
            f"{MINOR_TICKS_OVERFLOW}: axis guide {guide_id!r} needs {int(state.requested)} "
            f"minor ticks in its initial view; Datoviz draws at most {int(state.capacity)}"
        )


# Visual types the native scale stage does not draw on a nonlinear panel (native-log
# contract revision 2: TEXT, SPHERE and VECTOR have no scaled build; images on scaled
# panels are not advertised, image.sampling.inverse.v1). Datoviz skips them with a log
# warning, so the adapter refuses them instead of dropping them silently.
_UNSCALED_VISUAL_TYPES = (TextVisual, SphereVisual, VectorVisual, ImageVisual)
# Native coordinate stage S1 (transform.anchor_families.v1, 058ec4aa8) draws TEXT anchors
# (as glyph anchors, clipped or NO_PLOT_CLIP) and straight VECTOR endpoints through the
# log/symlog chain. Spheres and images stay refused by that contract
# (stay_refused_on_nonlinear_chains). The lift follows the GPU-free behaviour call
# dvz_panel_visual_coord_supported, not the symbol alone.
_ANCHOR_FAMILY_VISUAL_TYPES = (TextVisual, VectorVisual)
_CONTRACT_UNSCALED_VISUAL_TYPES = (SphereVisual, ImageVisual)
_ANCHOR_FAMILY_PROBES: dict[int, tuple[Any, bool]] = {}


def anchor_families_ready(dvz: Any) -> bool:
    """Whether log/symlog panels draw TEXT and VECTOR anchors (cached per runtime module)."""
    if dvz is None or not hasattr(dvz, "dvz_panel_visual_coord_supported"):
        return False
    dvz = probe_runtime(dvz)
    cached = _ANCHOR_FAMILY_PROBES.get(id(dvz))
    if cached is not None and cached[0] is dvz:
        return cached[1]
    try:
        ready = _anchor_family_probe(dvz)
    except Exception:  # noqa: BLE001 - any binding failure means "not realized"
        ready = False
    _ANCHOR_FAMILY_PROBES[id(dvz)] = (dvz, ready)
    return ready


def _anchor_family_probe(dvz: Any) -> bool:
    """S1 behaviour call: glyph (text) and vector anchors on log and symlog, sphere refused."""
    import numpy as np

    from .native_api import _visual_attach_desc

    for scale in (AxisScale.log(), AxisScale.symlog()):
        scene = dvz.dvz_scene()
        try:
            panel = dvz.dvz_panel_full(dvz.dvz_figure(scene, 64, 64, 0))
            if dvz.dvz_panel_set_scale(panel, int(dvz.DVZ_DIM_Y), native_scale_desc(dvz, scale)):
                return False
            supported = {}
            for name in ("glyph", "vector", "sphere"):
                visual = getattr(dvz, f"dvz_{name}")(scene, 0)
                position = np.array([[1.0, 10.0, 0.0]], dtype=np.float32)
                if dvz.dvz_visual_set_data(visual, "position", position):
                    return False
                desc = _visual_attach_desc(dvz, coord_space="data", z_layer=0)
                if dvz.dvz_panel_add_visual(panel, visual, desc):
                    return False
                supported[name] = bool(dvz.dvz_panel_visual_coord_supported(panel, visual))
        finally:
            dvz.dvz_scene_destroy(scene)
        # The sphere control proves the call reports the chain, not a constant.
        if not (supported["glyph"] and supported["vector"]) or supported["sphere"]:
            return False
    return True


def unscaled_visual_types(
    dvz: Any,
) -> tuple[type[TextVisual | SphereVisual | VectorVisual | ImageVisual], ...]:
    """DATA visual types this runtime cannot draw on a log/symlog View2D."""
    return _CONTRACT_UNSCALED_VISUAL_TYPES if anchor_families_ready(dvz) else _UNSCALED_VISUAL_TYPES


def refuse_unscaled_visuals(scene: Any, dvz: Any = None) -> None:
    """Refuse DATA visuals on a nonlinear View2D that the native scale stage skips."""
    unscaled = unscaled_visual_types(dvz)
    nonlinear = {
        view.id: view
        for view in scene.views2d
        if not (
            view.x_scale.kind is AxisScaleKind.LINEAR and view.y_scale.kind is AxisScaleKind.LINEAR
        )
    }
    if not nonlinear:
        return
    panels = {view.panel_id for view in nonlinear.values()}
    visuals = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if attachment.view_id is not None:
            if attachment.view_id not in nonlinear:
                continue
        elif attachment.panel_id not in panels:
            continue
        visual = visuals.get(attachment.visual_id)
        if not isinstance(visual, unscaled):
            continue
        if getattr(visual, "coordinate_space", CoordinateSpace.DATA) is not CoordinateSpace.DATA:
            continue
        raise DatovizV04Unsupported(
            f"{_UNSUPPORTED}: {type(visual).__name__} {visual.id!r} in DATA coordinates on a "
            "nonlinear axis is not drawn by the Datoviz scale stage"
        )
