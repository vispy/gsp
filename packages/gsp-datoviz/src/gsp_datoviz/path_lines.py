"""Per-visual native line-representation decisions for retained paths.

Source arrays are scanned only when a scene is published or its values are
authored. Reports and navigation use the cached decisions.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from gsp import Scene
from gsp.backends import BackendCapabilityError
from gsp.path_rendering import PathRenderingOptions, PathRenderingReport
from gsp.protocol import CoordinateSpace, PathVisual

from .native_api import _require_datoviz_success

_MODE_NAMES = {0: "stroked", 1: "thin", 2: "envelope", 3: "auto"}
_REASON_NAMES = (
    "none",
    "not_emitted",
    "unsupported_visual_state",
    "not_opaque",
    "unsupported_blend",
    "depth_cue",
    "non_uniform_style",
    "closed_subpath",
    "endpoint_gaps",
    "non_planar_z",
    "non_monotone_x",
    "no_finite_runs",
    "singleton_runs",
    "unsupported_transform",
    "unsupported_view",
    "precision_limit",
    "resource_limit",
    "uncalibrated",
    "output_not_smaller",
    "below_threshold",
)
_NOT_EMITTED = 1
_REQUEST_FAILED = 2


@dataclass(frozen=True)
class PathDecision:
    sample_count: int
    panel_width_px: float
    width_basis: str
    dense: bool
    geometry_reason: str | None
    style_reason: str | None
    requested: str = "stroked"
    rejected: bool = False
    # Native emission serial that predates the current values.
    stale_serial: int | None = None

    @property
    def ineligible_reason(self) -> str | None:
        return self.geometry_reason or self.style_reason

    @property
    def native_mode(self) -> str:
        return "stroked" if self.rejected else self.requested


def line_modes_available(dvz: Any) -> bool:
    return all(
        hasattr(dvz, name)
        for name in (
            "dvz_path_set_line_mode",
            "dvz_panel_path_line_status",
            "DvzPathLineStatus",
            "DVZ_PATH_LINE_STROKED",
            "DVZ_PATH_LINE_ENVELOPE",
            "DVZ_PATH_LINE_AUTO",
        )
    )


def require_policy(dvz: Any, options: PathRenderingOptions) -> None:
    if options.mode != "stroked" and not line_modes_available(dvz):
        raise BackendCapabilityError(
            f"Datoviz runtime lacks path line-mode support required by mode={options.mode!r}"
        )


def geometry_reason(
    renderer: Any, visual: PathVisual, positions: npt.NDArray[Any], view: object
) -> str | None:
    """Check adapted (n, 3) positions against the supported envelope subset."""
    if visual.coordinate_mapping is not None:
        return "ineligible_mixed_coordinates"
    if visual.coordinate_space is not CoordinateSpace.DATA:
        return "ineligible_coordinate_space"
    # ``view`` is the panel's View2D, or None for 3D and viewless panels.
    if view is None:
        return "ineligible_view"
    if renderer.figure_layers:
        return "ineligible_figure_layers"
    if renderer._cpu_map_data_visuals_to_view:
        return "ineligible_runtime_view_mapping"
    binding = visual.transform
    if binding is not None:
        transform = binding.inline
        if transform is None and binding.ref is not None:
            transform = (renderer.transform_resources or {}).get(binding.ref.id)
        # An unresolved optional reference leaves positions untransformed.
        if transform is not None and (transform.matrix[0, 1] or transform.matrix[1, 0]):
            return "ineligible_transform"
    if not np.isfinite(positions).all():
        return "ineligible_non_finite"
    if np.any(positions[:, 2] != positions[0, 2]):
        return "ineligible_non_planar"
    x = positions[:, 0]
    # Native monotonicity spans all subpaths, in either direction.
    if not (np.all(x[1:] >= x[:-1]) or np.all(x[1:] <= x[:-1])):
        return "ineligible_non_monotone_x"
    return None


def style_reason(visual: PathVisual) -> str | None:
    if visual.dash is not None:
        return "ineligible_dashed"  # GSP-VIS-022: only stroked paths dash.
    if visual.color_encoding is not None:
        return "ineligible_non_uniform_style"  # Scalar colours vary per subpath.
    colors = np.asarray(visual.colors)
    if np.any(colors[:, 3] != 255):
        return "ineligible_not_opaque"
    widths = visual.width_values()
    if np.any(colors != colors[0]) or np.any(widths != widths[0]):
        return "ineligible_non_uniform_style"
    return None


def _choose(options: PathRenderingOptions, decision: PathDecision) -> PathDecision:
    wanted = decision.dense and decision.ineligible_reason is None
    return replace(decision, requested=options.mode if wanted else "stroked", rejected=False)


def decide_new(renderer: Any, visual: PathVisual, positions: npt.NDArray[Any]) -> PathDecision:
    """Decide for a path being added to the renderer's active panel."""
    options = renderer.path_rendering
    canvas = renderer.resolved_canvas
    snapshot = renderer.consumed_layout_snapshot
    if snapshot is not None:
        width = float(snapshot.only_panel().plot_rect_px.width)
        width *= float(snapshot.render_target.device_scale)
        basis = "consumed_plot"
    else:
        fraction = 1.0
        if renderer.panel_layout is not None:
            fraction = next(
                (
                    p.allocation_rect.width
                    for p in renderer.panel_layout.placements
                    if p.panel_id == renderer.panel_id
                ),
                1.0,
            )
        width = float(fraction * canvas.framebuffer_width)
        basis = "panel_allocation"
    count = len(visual.positions)
    return _choose(
        options,
        PathDecision(
            sample_count=count,
            panel_width_px=width,
            width_basis=basis,
            dense=count >= options.min_samples and count / width >= options.min_samples_per_pixel,
            geometry_reason=geometry_reason(renderer, visual, positions, renderer.view),
            style_reason=style_reason(visual),
        ),
    )


def decide_update(
    renderer: Any,
    visual: PathVisual,
    positions: npt.NDArray[Any] | None,
    view: object,
) -> PathDecision:
    """Preflight replaced values; ``positions`` is None when they are unchanged."""
    old: PathDecision = renderer.path_decisions[visual.id]
    return _choose(
        renderer.path_rendering,
        replace(
            old,
            geometry_reason=old.geometry_reason
            if positions is None
            else geometry_reason(renderer, visual, positions, view),
            style_reason=style_reason(visual),
        ),
    )


def _set_mode(dvz: Any, native: Any, mode: str) -> Any:
    return dvz.dvz_path_set_line_mode(native, getattr(dvz, f"DVZ_PATH_LINE_{mode.upper()}"))


def request_mode(dvz: Any, native: Any, decision: PathDecision) -> PathDecision:
    """Request a non-default mode once data and style are configured.

    The native setter leaves the mode unchanged when it refuses, so a refusal is a
    reported stroked fallback rather than a partial mutation.
    """
    if decision.requested == "stroked":
        return decision
    return replace(decision, rejected=_set_mode(dvz, native, decision.requested) not in (None, 0))


def reset_mode(dvz: Any, native: Any) -> None:
    """Return to stroked before uploading values the envelope may not support."""
    _require_datoviz_success(_set_mode(dvz, native, "stroked"), "path line mode reset failed")


def _status(dvz: Any, panel: Any, native: Any) -> Any:
    status = dvz.DvzPathLineStatus()
    status.struct_size = ctypes.sizeof(status)
    if dvz.dvz_panel_path_line_status(panel, native, ctypes.byref(status)) not in (None, 0):
        return None
    return status


def emitted_serial(dvz: Any, panel: Any, native: Any) -> int | None:
    if not line_modes_available(dvz):
        return None
    status = _status(dvz, panel, native)
    if status is None or int(status.reason) == _NOT_EMITTED:
        return None
    return int(status.emit_serial)


def _observe(
    renderer: Any, panel_id: str, visual_id: str, d: PathDecision
) -> tuple[str | None, str]:
    """Return the effective mode and the reason for a decision."""
    dvz = renderer.dvz
    available = line_modes_available(dvz)
    effective: str | None = None if available else "stroked"
    native_reason = "not_emitted"
    failed = False
    if available:
        panel = (
            renderer.panel
            if panel_id == renderer.panel_id
            else renderer._panel_states[panel_id].panel
        )
        status = _status(dvz, panel, renderer.visuals[visual_id])
        if status is None:
            native_reason = "status_unavailable"
        elif (
            int(status.reason) != _NOT_EMITTED
            and _MODE_NAMES.get(int(status.requested)) == d.native_mode
            and (d.stale_serial is None or int(status.emit_serial) > d.stale_serial)
        ):
            effective = _MODE_NAMES.get(int(status.effective))
            code = int(status.reason)
            native_reason = (
                _REASON_NAMES[code] if 0 <= code < len(_REASON_NAMES) else f"reason_{code}"
            )
            failed = bool(int(status.status_flags) & _REQUEST_FAILED)
    if d.ineligible_reason is not None:
        return effective, d.ineligible_reason
    if not d.dense:
        return effective, "below_density_threshold"
    if d.requested == "stroked":
        return effective, "policy_stroked" if available else "runtime_line_modes_unavailable"
    if d.rejected:
        return effective, "native_request_rejected"
    if effective is None:
        return None, native_reason if native_reason == "not_emitted" else f"native_{native_reason}"
    if failed:
        return effective, "native_request_failed"
    return effective, "selected" if native_reason == "none" else f"native_{native_reason}"


def reports(renderer: Any, scene: Scene) -> tuple[PathRenderingReport, ...]:
    options = renderer.path_rendering
    supported = (
        ("stroked", "auto", "envelope") if line_modes_available(renderer.dvz) else ("stroked",)
    )
    result = []
    for visual in scene.visuals:
        if not isinstance(visual, PathVisual):
            continue
        panel_id = scene.attachment_for_visual(visual.id).panel_id
        d: PathDecision = renderer.path_decisions[visual.id]
        effective, reason = _observe(renderer, panel_id, visual.id, d)
        result.append(
            PathRenderingReport(
                scene_id=scene.id,
                visual_id=visual.id,
                panel_id=panel_id,
                policy=options.mode,
                requested_mode=d.requested,
                effective_mode=effective,
                eligible=d.ineligible_reason is None,
                reason=reason,
                sample_count=d.sample_count,
                panel_width_px=d.panel_width_px,
                samples_per_pixel=d.sample_count / d.panel_width_px,
                dense=d.dense,
                supported_modes=supported,
                width_basis=d.width_basis,
            )
        )
    return tuple(result)
