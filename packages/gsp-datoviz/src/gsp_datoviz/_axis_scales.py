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
    AxisScaleKind,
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

from ._state import DatovizV04Unsupported
from .native_api import _require_datoviz_success

AXIS_SCALE_DESC_SIZE = 40
_SCALE_SYMBOLS = ("dvz_axis_scale_desc", "dvz_panel_set_scale")
_UNSUPPORTED = TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value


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


def advertised_view2d_scales(dvz: Any) -> tuple[str, ...]:
    """``LayoutCapability.view2d_scales`` for this runtime.

    Symlog is not advertised yet: VisPy2 does not produce it and its native ticks are
    not validated against GSP.
    """
    return (VIEW2D_SCALE_LOG_CAPABILITY,) if auto_log_ticks_ready(dvz) else ()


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
        desc = dvz.dvz_axis_scale_desc()
        if scale.kind is AxisScaleKind.LOG:
            desc.kind = int(dvz.DVZ_AXIS_SCALE_LOG)
            desc.base = float(scale.base)
            desc.nonpositive = int(
                dvz.DVZ_AXIS_SCALE_NONPOSITIVE_MASK
                if scale.nonpositive is LogNonpositive.MASK
                else dvz.DVZ_AXIS_SCALE_NONPOSITIVE_CLIP
            )
        _require_datoviz_success(
            dvz.dvz_panel_set_scale(panel, dim, desc),
            f"Datoviz rejected the {scale.kind.value} axis scale",
        )


def auto_log_spec(spec: TickSpec) -> TickSpec | None:
    """The guide's auto-log-v1 tick spec, or None for any other tick authority."""
    return spec if spec.kind is TickSpecKind.AUTO_LOG_V1 else None


def apply_log_tick_policy(policy: Any, spec: TickSpec | None) -> None:
    """Map auto-log-v1 ``target_count`` (Matplotlib numticks) to ``log_numticks``.

    ``None`` means Matplotlib's ``'auto'``, which the native generator encodes as 0.
    """
    if spec is None:
        return
    if not hasattr(policy, "log_numticks"):
        raise DatovizV04Unsupported(
            f"{_UNSUPPORTED}: the Datoviz runtime cannot generate auto-log-v1 ticks"
        )
    policy.log_numticks = int(spec.target_count or 0)


# Visual types the native scale stage does not draw on a nonlinear panel (native-log
# contract revision 2: TEXT, SPHERE and VECTOR have no scaled build; images on scaled
# panels are not advertised, image.sampling.inverse.v1). Datoviz skips them with a log
# warning, so the adapter refuses them instead of dropping them silently.
_UNSCALED_VISUAL_TYPES = (TextVisual, SphereVisual, VectorVisual, ImageVisual)


def refuse_unscaled_visuals(scene: Any) -> None:
    """Refuse DATA visuals on a nonlinear View2D that the native scale stage skips."""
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
        if not isinstance(visual, _UNSCALED_VISUAL_TYPES):
            continue
        if getattr(visual, "coordinate_space", CoordinateSpace.DATA) is not CoordinateSpace.DATA:
            continue
        raise DatovizV04Unsupported(
            f"{_UNSUPPORTED}: {type(visual).__name__} {visual.id!r} in DATA coordinates on a "
            "nonlinear axis is not drawn by the Datoviz scale stage"
        )
