"""Standalone retained-DATA surface lowering, deliberately unadvertised here."""

from __future__ import annotations

import ctypes
import inspect
import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._surface_runs import PreparedSurface
    from .protocol_renderer import DatovizV04ProtocolRenderer

import numpy as np
from gsp.protocol import (
    PerspectiveProjection3D,
    SurfaceQuadVisual,
    View3D,
    project_view3d_data_point,
)

from ._axes3d import active_data_offset, shift_data_positions
from ._state import DatovizV04Unsupported
from ._probe_runtime import probe_runtime
from .layout import _panel_pixel_size
from .native_api import (
    _add_visual_to_panel,
    _enum_value,
    _is_null_handle,
    _stroke_join_value,
    _visual_attach_desc,
    datoviz_v04_view3d_retained_data_ready,
)

_CFUNC_PTR: type[Any] = getattr(ctypes, "_CFuncPtr")


def _destroy_function(dvz: Any) -> Any:
    function = getattr(dvz, "dvz_visual_destroy", None)
    if callable(function):
        return function
    return getattr(getattr(dvz, "raw", None), "dvz_visual_destroy", None)


def surface_quads_ready(dvz: Any) -> bool:
    """Inspect the array facade and required retained symbols without allocation."""
    runtime = probe_runtime(dvz)
    try:
        function = getattr(dvz, "dvz_surface_quads", None)
        underlying = getattr(runtime, "dvz_surface_quads", None)
        raw = getattr(runtime, "raw", None)
        if raw is None:
            raw = getattr(underlying, "__globals__", {}).get("_raw")
        native = getattr(raw, "dvz_surface_quads", None)
        if (
            not isinstance(native, _CFUNC_PTR)
            or len(getattr(native, "argtypes", ()) or ()) != 8
            or tuple(native.argtypes[-3:]) != (ctypes.c_int, ctypes.c_float, ctypes.c_uint32)
            or not callable(function)
            or not callable(_destroy_function(dvz))
        ):
            return False
    except (AttributeError, RuntimeError, OSError):
        return False
    try:
        parameters = tuple(inspect.signature(function).parameters)
        if parameters != (
            "scene",
            "positions",
            "fills",
            "edges",
            "widths",
            "join",
            "miter_limit",
            "count",
        ):
            return False
        inspect.signature(function).bind(None, None, None, None, None, 0, 4.0, count=1)
    except (TypeError, ValueError):
        return False
    for name in ("MITER", "ROUND", "BEVEL"):
        if not (
            hasattr(dvz, f"DVZ_PATH_JOIN_{name}")
            or hasattr(getattr(dvz, "DvzPathJoin", None), f"DVZ_PATH_JOIN_{name}")
        ):
            return False
    return callable(
        getattr(dvz, "dvz_panel_add_visual", None)
    ) and datoviz_v04_view3d_retained_data_ready(dvz)


def _native_geometry(source: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = np.require(source, dtype=np.float32, requirements=["C", "A"])
        local = result.astype(np.float64)
        source_edges = np.roll(source, -1, axis=1) - source
        scale = np.max(np.abs(source_edges), axis=(1, 2))
        tolerance = 8 * np.finfo(np.float32).eps
        if (
            not np.all(np.isfinite(local))
            or not np.all(np.isfinite(scale))
            or np.any(scale <= 0)
            or np.any(np.max(np.abs(local - source), axis=(1, 2)) / scale > tolerance)
        ):
            raise DatovizV04Unsupported(
                "surface_quad_precision: float32 positions lose source geometry"
            )
        edges = (np.roll(local, -1, axis=1) - local) / scale[:, None, None]
        for first in range(4):
            for second in range(first + 1, 4):
                if np.any(np.all(local[:, first] == local[:, second], axis=1)):
                    raise DatovizV04Unsupported(
                        "surface_quad_precision: corners collide after rebasing"
                    )
        crosses = np.cross(edges, np.roll(edges, -1, axis=1))
        normal = crosses[:, 0]
        normal_size = np.linalg.norm(normal, axis=1)
        if np.any(normal_size <= 0) or not np.all(np.isfinite(normal_size)):
            raise DatovizV04Unsupported("surface_quad_precision: degenerate native corners")
        normal /= normal_size[:, None]
        alignment = np.einsum("nkj,nj->nk", crosses, normal)
        distance = np.abs(np.einsum("nj,nj->n", -edges[:, 3], normal))
        if (
            not np.all(np.isfinite(alignment))
            or np.any(alignment <= 0)
            or not np.all(np.isfinite(distance))
            or np.any(distance > tolerance)
        ):
            raise DatovizV04Unsupported(
                "surface_quad_precision: native winding or planarity is unstable"
            )
    return result


def _projected_precision(
    renderer: Any, source: np.ndarray, native: np.ndarray, offset: Any
) -> None:
    # Renderer dimensions normally are framebuffer pixels. Prefer the explicit
    # resolved allocation, also covering callers that retain logical dimensions.
    canvas = renderer.resolved_canvas
    width, height = _panel_pixel_size(
        getattr(canvas, "framebuffer_width", renderer.width),
        getattr(canvas, "framebuffer_height", renderer.height),
        renderer.panel_bounds,
    )
    if not all(math.isfinite(value) and value > 0 for value in (width, height)):
        raise DatovizV04Unsupported("surface_quad_precision: invalid panel allocation")
    restored = native.astype(np.float64)
    if offset is not None:
        restored += np.asarray(offset, dtype=np.float64)
    for original, recovered in zip(source.reshape(-1, 3), restored.reshape(-1, 3), strict=True):
        projections: list[tuple[float, float, float] | None] = []
        for point in (original, recovered):
            try:
                projections.append(
                    project_view3d_data_point(
                        renderer.view3d, tuple(point), aspect_ratio=width / height
                    )
                )
            except ValueError as exc:
                if "point is behind the perspective camera" not in str(exc):
                    raise DatovizV04Unsupported(
                        "surface_quad_precision: invalid source projection"
                    ) from exc
                projections.append(None)
        if projections == [None, None]:
            view = renderer.view3d
            if not isinstance(view.projection, PerspectiveProjection3D):
                raise DatovizV04Unsupported("surface_quad_precision: invalid source projection")
            forward = np.asarray(view.camera.basis().forward)
            eye = np.asarray(view.camera.eye)
            depths = []
            for point in (original, recovered):
                world = (
                    view.data_box.data_to_world(tuple(point))
                    if view.data_box is not None
                    else point
                )
                depths.append(float((np.asarray(world) - eye) @ forward))
            if all(math.isfinite(depth) and depth <= 0 for depth in depths):
                continue  # Native clipping owns corners proven behind the perspective camera.
            raise DatovizV04Unsupported("surface_quad_precision: invalid source projection")
        if any(value is None for value in projections):
            raise DatovizV04Unsupported("surface_quad_precision: camera-plane crossing changed")
        before, after = projections
        assert before is not None and after is not None
        error = (
            np.abs(np.asarray(after[:2]) - np.asarray(before[:2])) * np.array([width, height]) / 2
        )
        if not np.all(np.isfinite(error)) or np.max(error) > 1:
            raise DatovizV04Unsupported(
                "surface_quad_precision: projected corner error exceeds one pixel"
            )


def _surface_arrays(
    renderer: DatovizV04ProtocolRenderer, visual: SurfaceQuadVisual
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if type(visual) is not SurfaceQuadVisual or type(renderer.view3d) is not View3D:
        raise DatovizV04Unsupported(
            "surface_quad_unsupported: requires SurfaceQuadVisual on View3D"
        )
    if visual.id in renderer.visuals:
        raise DatovizV04Unsupported(
            "surface_quad_unsupported: replace the complete candidate scene"
        )
    if not surface_quads_ready(renderer.dvz):
        raise DatovizV04Unsupported(
            "surface_quad_unsupported: missing array facade or retained DATA API"
        )
    order = round(visual.order)
    if not -(2**31) <= order <= 2**31 - 1:
        raise DatovizV04Unsupported(
            "surface_quad_unsupported: order exceeds native attachment range"
        )
    offset = active_data_offset(renderer)
    shifted = shift_data_positions(visual.id, visual.positions.reshape(-1, 3), offset).reshape(
        visual.positions.shape
    )
    positions = _native_geometry(shifted)
    _projected_precision(renderer, visual.positions, positions, offset)
    scale = float(renderer.resolved_canvas.framebuffer_per_canvas_px)
    if not math.isfinite(scale) or scale <= 0:
        raise DatovizV04Unsupported("surface_quad_width: invalid framebuffer scale")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        widths64 = visual.widths_px * scale
        widths = np.require(widths64, dtype=np.float32, requirements=["C", "A"])
    if (
        not np.all(np.isfinite(widths))
        or np.any(widths64 > 4096)
        or np.any((visual.widths_px > 0) & (widths <= 0))
    ):
        raise DatovizV04Unsupported(
            "surface_quad_width: effective framebuffer stroke width is invalid"
        )
    fills = np.require(visual.fill_rgba8, dtype=np.uint8, requirements=["C", "A"])
    edges = np.require(visual.edge_rgba8, dtype=np.uint8, requirements=["C", "A"])
    return positions, fills, edges, widths


def add_surface_quad_visual(renderer: Any, visual: SurfaceQuadVisual) -> Any:
    """Legacy single visual, including panels with unrelated primitives."""
    arrays = _surface_arrays(renderer, visual)
    handle = _attach_surface(renderer, visual, *arrays)
    renderer.visuals[visual.id] = handle
    return handle


def emit_surface_draw(renderer: DatovizV04ProtocolRenderer, draw: PreparedSurface) -> Any:
    """Attach the complete prepared draw. Its handle is published by the owner."""
    return _attach_surface(
        renderer, draw.style, draw.positions, draw.fills, draw.edges, draw.widths
    )


def _attach_surface(
    renderer: DatovizV04ProtocolRenderer,
    visual: SurfaceQuadVisual,
    positions: np.ndarray,
    fills: np.ndarray,
    edges: np.ndarray,
    widths: np.ndarray,
) -> Any:
    order = round(visual.order)
    desc = _visual_attach_desc(
        renderer.dvz, coord_space="data", z_layer=order, controller_mode="apply"
    )
    desc.clip_rect = _enum_value(renderer.dvz, "DvzVisualClipRect", "DVZ_VISUAL_CLIP_PLOT", 2)
    desc.viewport_rect = _enum_value(
        renderer.dvz, "DvzVisualViewportRect", "DVZ_VISUAL_VIEWPORT_PLOT", 2
    )
    for name in ("domain_x", "domain_y", "interpolation"):
        if hasattr(desc, name):
            setattr(desc, name, 0)
    handle = renderer.dvz.dvz_surface_quads(
        renderer.scene,
        positions,
        fills,
        edges,
        widths,
        _stroke_join_value(renderer.dvz, visual.join),
        visual.miter_limit,
        count=len(positions),
    )
    if _is_null_handle(handle):
        raise DatovizV04Unsupported("surface_quad_unsupported: native constructor refused the unit")
    try:
        _add_visual_to_panel(renderer.dvz, renderer.panel, handle, desc)
    except Exception:
        _destroy_function(renderer.dvz)(handle)
        raise
    return handle
