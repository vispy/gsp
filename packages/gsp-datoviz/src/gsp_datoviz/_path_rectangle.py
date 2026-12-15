"""Opt-in rectangle constructors; integration and candidate lifetime belong to callers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import inspect
import math
from typing import Any

import numpy as np
from gsp.protocol import AxisScaleKind, PathCoverage, PathVisual, View2D
from gsp.protocol.path_paint import validate_path_paint

from ._axes3d import active_data_offset
from ._probe_runtime import probe_runtime
from ._state import DatovizV04Unsupported
from ._surface_quads import _destroy_function
from .geometry import _adapt_visual_positions
from .native_api import _add_visual_to_panel, _enum_value, _is_null_handle, _visual_attach_desc

_CFUNC_PTR: type[Any] = getattr(ctypes, "_CFuncPtr")


def path_rectangle_ready(dvz: Any) -> bool:
    """Inspect the real export and array facade, without executing native code.

    Recording facades cannot represent this constructor yet and are refused.
    """
    runtime = probe_runtime(dvz)
    if runtime is not dvz:
        return False
    try:
        function = getattr(dvz, "dvz_path_rectangle", None)
        raw = getattr(runtime, "raw", None)
        if raw is None:
            raw = getattr(function, "__globals__", {}).get("_raw")
        native = getattr(raw, "dvz_path_rectangle", None)
        scene = getattr(raw, "DvzScene", None)
        visual = getattr(raw, "DvzVisual", None)
        color = getattr(raw, "DvzColor", None)
        if any(
            not isinstance(record, type) or not issubclass(record, ctypes.Structure)
            for record in (scene, visual)
        ):
            return False
        if (
            not isinstance(color, type)
            or not issubclass(color, ctypes.Structure)
            or color._fields_ != [(name, ctypes.c_uint8) for name in ("r", "g", "b", "a")]
            or ctypes.sizeof(color) != 4
            or getattr(dvz, "DvzColor", None) is not color
        ):
            return False
        expected = (ctypes.POINTER(scene), ctypes.c_void_p, color, ctypes.c_float, ctypes.c_uint32)
        if (
            not callable(function)
            or not isinstance(native, _CFUNC_PTR)
            or tuple(native.argtypes or ()) != expected
            or native.restype != ctypes.POINTER(visual)
            or tuple(getattr(function, "argtypes", ()) or ()) != expected
            or getattr(function, "restype", None) != native.restype
            or tuple(inspect.signature(function).parameters)
            != ("scene", "corners", "color", "width_px", "corner_count")
            or not callable(_destroy_function(dvz))
            or not callable(getattr(dvz, "dvz_panel_add_visual", None))
        ):
            return False
        inspect.signature(function).bind(None, None, None, 1.0)
        return True
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return False


@dataclass(frozen=True, slots=True, eq=False)
class PathRectangleRun:
    corners: np.ndarray
    color: tuple[int, int, int, int]
    width_px: float
    source_id: int
    first_run: int


def prepare_path_rectangles(renderer: Any, visual: PathVisual) -> tuple[PathRectangleRun, ...]:
    """Validate all runs before allocation; widths remain host logical pixels."""
    return _prepare_path_rectangles(renderer, visual)


def validate_rectangle_precision(
    renderer: Any, visual: PathVisual, *, view: View2D | None = None
) -> None:
    """Validate without native allocation, optionally against a proposed exact View2D.

    Qualification covers explicit offscreen candidate generation. Callers must
    recheck view, layout and DPI mutations before replacing complete candidates,
    and refuse controller mutations that have not been validated. Consumed layout,
    live view and candidate lifecycle integration remain the caller's responsibility.
    """
    _prepare_path_rectangles(renderer, visual, view=view)


def _prepare_path_rectangles(
    renderer: Any, visual: PathVisual, *, view: View2D | None = None
) -> tuple[PathRectangleRun, ...]:
    if type(visual) is not PathVisual or visual.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE:
        raise DatovizV04Unsupported("path_rectangle_profile: explicit rectangle coverage required")
    validate_path_paint(visual)
    if getattr(renderer, "view3d", None) is not None or getattr(
        renderer, "_cpu_map_data_visuals_to_view", False
    ):
        raise DatovizV04Unsupported("path_rectangle_coordinates: retained 2D DATA required")
    if view is None:
        view = getattr(renderer, "view", None)
    if (
        type(view) is not View2D
        or view.projected
        or view.x_scale.kind is not AxisScaleKind.LINEAR
        or view.y_scale.kind is not AxisScaleKind.LINEAR
    ):
        raise DatovizV04Unsupported("path_rectangle_coordinates: primary linear View2D required")
    canvas = getattr(renderer, "resolved_canvas", None)
    extents = tuple(
        getattr(canvas, name, None) for name in ("framebuffer_width", "framebuffer_height")
    )
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
        for value in extents
    ):
        raise DatovizV04Unsupported("path_rectangle_precision: invalid framebuffer allocation")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            ranges = np.asarray((view.x_range, view.y_range), dtype=np.float64)
            view_spans = np.abs(ranges[:, 1] - ranges[:, 0])
            pixel_extents = np.asarray(extents, dtype=np.float64)
        valid = (
            ranges.shape == (2, 2)
            and np.all(np.isfinite(ranges))
            and np.all(np.isfinite(view_spans))
            and np.all(view_spans > 0)
            and np.all(np.isfinite(pixel_extents))
        )
    except (TypeError, ValueError, IndexError, OverflowError):
        valid = False
    if not valid:
        raise DatovizV04Unsupported("path_rectangle_precision: invalid view span or allocation")
    # Use the same common DATA offset adaptation as visual_lowering. Padding is
    # necessary because the common offset helper accepts xyz, not xy positions.
    offset = active_data_offset(renderer)
    padded = np.column_stack((visual.positions.astype(np.float64), np.zeros(len(visual.positions))))
    source = _adapt_visual_positions(
        visual.id,
        padded,
        None,
        visual.coordinate_space,
        view,
        getattr(renderer, "transform_resources", None),
        data_offset=offset,
    )[:, :2].reshape(-1, 5, 2)[:, :4]
    scale = float(renderer._canvas_px_scale())
    if not math.isfinite(scale) or scale <= 0:
        raise DatovizV04Unsupported("path_rectangle_width: invalid canvas scale")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        widths = np.broadcast_to(visual.widths, (len(visual.paint_operations),)) * scale
        native_widths = widths.astype(np.float32)
    if (
        not np.all(np.isfinite(widths))
        or np.any(widths <= 0)
        or np.any(widths > 4096)
        or np.any(native_widths <= 0)
    ):
        raise DatovizV04Unsupported("path_rectangle_width: host logical width outside (0,4096]")
    result = []
    for index, operation in enumerate(visual.paint_operations):
        points = source[index]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            native = np.require(points, dtype=np.float32, requirements=["C", "A"])
            recovered = native.astype(np.float64)
            spans = np.ptp(points, axis=0)
            error = np.abs(recovered - points) / spans
            # Compare in the common-offset coordinate basis used by native input.
            # Full framebuffer extents conservatively bound the physical plot.
            pixel_error = np.max(np.abs(recovered - points), axis=0) / view_spans * pixel_extents
        if (
            not np.all(np.isfinite(recovered))
            or not np.all(np.isfinite(error))
            or np.any(error > 8 * np.finfo(np.float32).eps)
            or len(set(map(tuple, recovered))) != 4
            or np.any(np.ptp(recovered, axis=0) <= 0)
        ):
            raise DatovizV04Unsupported(
                "path_rectangle_precision: float32 loses rectangle geometry"
            )
        if not np.all(np.isfinite(pixel_error)) or np.any(pixel_error > 1.0):
            raise DatovizV04Unsupported(
                "path_rectangle_precision: projected corner error exceeds one pixel"
            )
        # Immutable byte ownership prevents callers from re-enabling WRITEABLE.
        corners = np.frombuffer(native.tobytes(), dtype=np.float32).reshape(4, 2)
        assert visual.colors is not None
        r, g, b, a = map(int, visual.colors[index])
        result.append(
            PathRectangleRun(
                corners,
                (r, g, b, a),
                float(native_widths[index]),
                operation.source_id,
                operation.first_run,
            )
        )
    return tuple(result)


def add_path_rectangles(renderer: Any, visual: PathVisual) -> tuple[Any, ...]:
    """Stage all constructors then attach in order, without publishing registries.

    On any failure discard the candidate scene. Already attached handles remain
    scene-owned; destroying unattached handles does not reclaim lifetime slots.
    """
    runs = prepare_path_rectangles(renderer, visual)
    if not path_rectangle_ready(renderer.dvz):
        raise DatovizV04Unsupported("path_rectangle_runtime: native array constructor unavailable")
    desc = _visual_attach_desc(
        renderer.dvz, coord_space="data", z_layer=renderer.grid_band, controller_mode="apply"
    )
    desc.clip_rect = _enum_value(renderer.dvz, "DvzVisualClipRect", "DVZ_VISUAL_CLIP_PLOT", 2)
    desc.viewport_rect = _enum_value(
        renderer.dvz, "DvzVisualViewportRect", "DVZ_VISUAL_VIEWPORT_PLOT", 2
    )
    for name in ("domain_x", "domain_y", "interpolation"):
        if hasattr(desc, name):
            setattr(desc, name, 0)
    handles = []
    attached = 0
    try:
        for run in runs:
            handle = renderer.dvz.dvz_path_rectangle(
                renderer.scene, run.corners, renderer.dvz.DvzColor(*run.color), run.width_px
            )
            if _is_null_handle(handle):
                raise DatovizV04Unsupported("path_rectangle_constructor: native allocation refused")
            handles.append(handle)
        for handle in handles:
            _add_visual_to_panel(renderer.dvz, renderer.panel, handle, desc)
            attached += 1
    except Exception:
        for handle in handles[attached:]:
            _destroy_function(renderer.dvz)(handle)
        raise
    return tuple(handles)
