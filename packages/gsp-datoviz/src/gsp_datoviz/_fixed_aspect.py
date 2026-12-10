"""GSP-SCENE-019 fixed data aspect lowered onto native Datoviz panel geometry.

Native axis, colorbar and title reserves resolve the available plot rectangle.
BOX views then add panel padding (applied before reserves, so guides follow the
shrunk plot) and DATALIM views apply the expanded effective limits; both come
from the shared GSP resolvers. Tick-label reserves can change with the new
geometry, so the resolution repeats until the native plot rectangle is stable.
GSP-SCENE-024 box aspects pad the panel the same way to a constant ratio.
The result is resolved once at render: live resize does not re-resolve it.
Navigation keeps it because fixed-aspect zoom is uniform and a box aspect does
not depend on the limits.
"""

from __future__ import annotations

import math
from typing import Any

from gsp.protocol import (
    AspectAdjustable,
    LogicalPixelRect,
    TransformDiagnosticCode,
    View2D,
    fixed_aspect_box_ratio,
    fixed_aspect_plot_rect,
    fixed_aspect_view_limits,
    plot_box_ratio,
)

from ._state import DatovizV04Unsupported

FIXED_ASPECT_ADAPTATION = (
    "view2d_fixed_aspect_adapted: the fixed data aspect is resolved once against the "
    "native plot rectangle at render (box: panel padding; datalim: expanded limits); "
    "navigation keeps it, live resize does not re-resolve it"
)
_ITERATIONS = 4
_TOLERANCE_PX = 0.5


def fixed_aspect_api_ready(dvz: Any) -> bool:
    names = (
        "DvzPanelReserve",
        "DvzPanelFrameInfo",
        "dvz_panel_set_padding",
        "dvz_panel_get_padding",
        "dvz_panel_resolve_frame",
        "dvz_panel_frame_info",
    )
    return dvz is not None and all(getattr(dvz, name, None) is not None for name in names)


def native_plot_rect(dvz: Any, panel: Any) -> LogicalPixelRect:
    """The resolved plot rectangle in figure logical pixels (top-left origin)."""
    from .native_api import _ctypes_pointer_arg, _is_null_handle

    snapshot = dvz.dvz_panel_resolve_frame(panel)
    if _is_null_handle(snapshot):
        raise DatovizV04Unsupported("fixed aspect needs a resolved Datoviz panel frame")
    try:
        info = dvz.DvzPanelFrameInfo()
        if not dvz.dvz_panel_frame_info(snapshot, _ctypes_pointer_arg(info)):
            raise DatovizV04Unsupported("Datoviz panel frame info copy failed")
        plot = info.plot_rect_px
        rect = (float(plot.x), float(plot.y), float(plot.width), float(plot.height))
    finally:
        frame_unref = getattr(dvz, "dvz_panel_frame_unref", None)
        if frame_unref is not None:
            frame_unref(snapshot)
    if not all(math.isfinite(v) for v in rect) or rect[2] <= 0.0 or rect[3] <= 0.0:
        raise DatovizV04Unsupported("fixed aspect needs a non-empty native plot rectangle")
    return LogicalPixelRect(*rect)


def apply_fixed_aspect(renderer: Any, view: View2D) -> View2D:
    """Constrain the active panel's native plot rectangle or limits; return the shown view."""
    dvz, panel = renderer.dvz, renderer.panel
    if not fixed_aspect_api_ready(dvz):
        raise DatovizV04Unsupported(
            f"{TransformDiagnosticCode.VIEW2D_ASPECT_UNSUPPORTED.value}: Datoviz runtime lacks "
            "the panel padding and frame readback APIs fixed aspect needs"
        )
    if plot_box_ratio(view) is not None:
        _pad_to_plot_box(dvz, panel, view)
    if view.fixed_aspect and view.aspect_adjustable is AspectAdjustable.DATALIM:
        effective = view
        for _ in range(_ITERATIONS):
            # Always resolve from the requested view so expansion never compounds.
            candidate = fixed_aspect_view_limits(view, native_plot_rect(dvz, panel))
            if candidate == effective:
                break
            effective = candidate
            renderer.apply_retained_view2d_navigation(effective)
        _check_scale(effective, native_plot_rect(dvz, panel))
        return effective
    return view


def _pad_to_plot_box(dvz: Any, panel: Any, view: View2D) -> None:
    """Pad the panel so its native plot rectangle has ``plot_box_ratio(view)``."""
    # Lazy: native_api imports capabilities, which imports this module.
    from .native_api import _ctypes_pointer_arg, _require_datoviz_success

    base = dvz.DvzPanelReserve()
    if not dvz.dvz_panel_get_padding(panel, _ctypes_pointer_arg(base)):
        raise DatovizV04Unsupported("Datoviz panel padding readback failed")
    extra = (0.0, 0.0, 0.0, 0.0)  # left, right, top, bottom
    for _ in range(_ITERATIONS):
        plot = native_plot_rect(dvz, panel)
        left, right, top, bottom = extra
        available = LogicalPixelRect(
            plot.x - left, plot.y - top, plot.width + left + right, plot.height + top + bottom
        )
        target = fixed_aspect_plot_rect(view, available)
        if all(
            abs(a - b) <= _TOLERANCE_PX
            for a, b in zip(
                (plot.x, plot.y, plot.width, plot.height),
                (target.x, target.y, target.width, target.height),
            )
        ):
            break
        extra = (
            target.x - available.x,
            available.x + available.width - target.x - target.width,
            target.y - available.y,
            available.y + available.height - target.y - target.height,
        )
        padding = dvz.DvzPanelReserve(
            base.left_px + extra[0],
            base.right_px + extra[1],
            base.top_px + extra[2],
            base.bottom_px + extra[3],
        )
        _require_datoviz_success(
            dvz.dvz_panel_set_padding(panel, padding), "fixed-aspect panel padding failed"
        )
    _check_ratio(plot_box_ratio(view), native_plot_rect(dvz, panel))


def _check_scale(view: View2D, plot: LogicalPixelRect) -> None:
    """Fail explicitly when the native geometry did not converge to the data aspect."""
    _check_ratio(fixed_aspect_box_ratio(view), plot, f"data aspect {view.data_aspect:g}")


def _check_ratio(ratio: float | None, plot: LogicalPixelRect, what: str = "") -> None:
    if ratio is None:
        return
    if abs(plot.height - ratio * plot.width) > 1.0 + 1e-3 * plot.height:
        raise DatovizV04Unsupported(
            f"{TransformDiagnosticCode.VIEW2D_ASPECT_UNSUPPORTED.value}: native plot rectangle "
            f"{plot.width:.1f}x{plot.height:.1f} px did not converge to "
            f"{what or f'box ratio {ratio:g}'}"
        )
