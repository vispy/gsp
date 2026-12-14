"""Submit immutable, source-ordered stock batches through a live Datoviz V1 facade."""

from __future__ import annotations

import ctypes
import math
import sys
import numpy as np
from gsp.protocol import StockMarkerBatchV1, StockMarkerProfile, View2D

from ._state import DatovizV04Unsupported
from .native_api import _add_visual_to_panel, _enum_value, _is_null_handle, _visual_attach_desc

# Explicit translation. The legacy marker discriminants 1..4 have other meanings.
_PROFILES = {
    StockMarkerProfile.DISC: ("DISC", 1, "marker.stock.disc.v1"),
    StockMarkerProfile.OPEN_PLUS: ("OPEN_PLUS", 2, "marker.stock.plus.v1"),
    StockMarkerProfile.TRIANGLE_ROUND: ("TRIANGLE_ROUND", 3, "marker.stock.triangle.round.v1"),
    StockMarkerProfile.TRIANGLE_MITER: ("TRIANGLE_MITER", 4, "marker.stock.triangle.miter.v1"),
}


def _live(dvz):
    api = sys.modules.get("datoviz")
    if api is None or dvz is None:
        return None
    if dvz is not api:
        if (
            getattr(dvz, "_real", None) is not api
            or getattr(dvz, "gsp_probe_runtime", None) is not None
        ):
            return None
        for name in (
            "dvz_scene",
            "dvz_panel_add_visual",
            "dvz_panel_visual_slots_remaining",
            "dvz_scene_visual_slots_remaining",
            "stock_marker_v1",
        ):
            op = getattr(api, name, None)
            if not callable(op) or getattr(getattr(dvz, name, None), "__wrapped__", None) is not op:
                return None
    return api


def _profile_value(api, profile):
    name, expected, _ = _PROFILES[profile]
    value = getattr(api, "DVZ_STOCK_MARKER_PROFILE_V1_" + name)
    if int(value) != expected:
        raise ValueError("stock marker profile ABI mismatch")
    return value


def stock_marker_capabilities(dvz):
    """Check the loaded ABI and exercise each profile in a disposable scene."""
    api = _live(dvz)
    if api is None or not callable(getattr(api, "stock_marker_v1", None)):
        return ()
    raw = sys.modules.get("datoviz._ctypes")
    try:
        desc = raw.DvzStockMarkerDescV1
        style = raw.DvzStockMarkerStyleV1
        if ctypes.sizeof(desc) != 168 or ctypes.sizeof(style) != 40:
            return ()
        if (desc.positions.offset, desc.edge_rgba8.offset, style.stroke_width_px.offset) != (
            88,
            152,
            32,
        ):
            return ()
        for name, args, out in (
            (
                "dvz_stock_marker_v1",
                [
                    ctypes.POINTER(raw.DvzScene),
                    ctypes.POINTER(desc),
                    ctypes.POINTER(ctypes.POINTER(raw.DvzVisual)),
                ],
                ctypes.c_int32,
            ),
            ("dvz_stock_marker_validate_v1", [ctypes.POINTER(desc)], ctypes.c_int32),
            ("dvz_stock_marker_style_v1", [], style),
            ("dvz_stock_marker_desc_v1", [], desc),
        ):
            op = getattr(raw, name)
            if (
                not isinstance(op, ctypes._CFuncPtr)
                or list(op.argtypes or ()) != args
                or op.restype is not out
            ):
                return ()
        if not raw.dvz_stock_marker_desc_v1().abi_version == 1:
            return ()
    except (AttributeError, TypeError, RuntimeError, ValueError, OSError):
        return ()
    scene = api.dvz_scene()
    if _is_null_handle(scene):
        return ()
    available = []
    try:
        rgba = np.array([[20, 60, 220, 128]], np.uint8)
        for profile, (_, _, cap) in _PROFILES.items():
            try:
                handle = api.stock_marker_v1(
                    scene,
                    np.zeros((1, 2), np.float64),
                    np.zeros(1, np.uint32),
                    np.array([4.0], np.float64),
                    1,
                    profile=_profile_value(api, profile),
                    stroke_width_px=1.0,
                    face_rgba8=None if profile is StockMarkerProfile.OPEN_PLUS else rgba,
                    edge_rgba8=rgba,
                )
                if type(handle) is ctypes.POINTER(raw.DvzVisual) and bool(handle):
                    available.append(cap)
            except (TypeError, ValueError, RuntimeError, OSError, AttributeError):
                continue
    finally:
        api.dvz_scene_destroy(scene)
    return tuple(available)


def _capacity(renderer, need):
    raw = sys.modules.get("datoviz._ctypes")
    values = []
    for owner, pointer in (("Scene", renderer.scene), ("Panel", renderer.panel)):
        name = f"dvz_{owner.lower()}_visual_slots_remaining"
        f = getattr(raw, name, None)
        op = getattr(renderer.dvz, name, None)
        if (
            not isinstance(f, ctypes._CFuncPtr)
            or (op is not f and getattr(op, "__wrapped__", None) is not f)
            or f.restype is not ctypes.c_uint32
            or tuple(f.argtypes or ()) != (ctypes.POINTER(getattr(raw, "Dvz" + owner)),)
            or type(pointer) is not f.argtypes[0]
            or not bool(pointer)
        ):
            raise DatovizV04Unsupported("stock marker admission requires live runtime counters")
        values.append(op(pointer))
    if (
        any(type(n) is not int or not need <= n <= 256 for n in values)
        or 256 - values[1] + need > 128
    ):
        raise DatovizV04Unsupported("stock marker scene, panel or node capacity exceeded")
    return tuple(values)


def verify_stock_capacity(renderer):
    active = renderer.panel_id
    try:
        for panel_id in renderer._panel_states:
            renderer.activate_panel(panel_id)
            _capacity(renderer, 0)
    finally:
        renderer.activate_panel(active)


def add_stock_marker_visual(renderer, visual: StockMarkerBatchV1):
    """Stage a single ordered batch and publish the handle only after attachment."""
    dvz = renderer.dvz
    api = _live(dvz)
    if (
        api is None
        or type(visual) is not StockMarkerBatchV1
        or type(renderer.view) is not View2D
        or renderer.view3d is not None
        or renderer._cpu_map_data_visuals_to_view
    ):
        raise DatovizV04Unsupported("stock markers require live primary 2D data")
    scale = renderer._canvas_px_scale()
    if not math.isfinite(scale) or scale <= 0:
        raise DatovizV04Unsupported("stock markers require a finite positive logical scale")
    desc = _visual_attach_desc(dvz, coord_space="data", z_layer=renderer.grid_band)
    desc.clip_rect = _enum_value(dvz, "DvzVisualClipRect", "DVZ_VISUAL_CLIP_PLOT", 2)
    desc.viewport_rect = _enum_value(dvz, "DvzVisualViewportRect", "DVZ_VISUAL_VIEWPORT_PLOT", 2)
    before = _capacity(renderer, 1)
    handle = dvz.stock_marker_v1(
        renderer.scene,
        visual.positions,
        visual.source_indices,
        visual.nominal_sizes_px,
        visual.source_count,
        profile=_profile_value(api, visual.style.profile),
        quarter_turns=visual.style.quarter_turns,
        stroke_width_px=visual.style.stroke_width_px,
        face_rgba8=visual.face_rgba8,
        edge_rgba8=visual.edge_rgba8,
        revision=visual.revision,
        canvas_to_logical_scale=scale,
    )
    if _is_null_handle(handle):
        raise DatovizV04Unsupported("stock marker construction failed")
    try:
        _add_visual_to_panel(dvz, renderer.panel, handle, desc)
    except Exception:
        sys.modules["datoviz._ctypes"].dvz_visual_destroy(handle)
        raise
    if _capacity(renderer, 0) != tuple(n - 1 for n in before):
        raise DatovizV04Unsupported("stock marker allocation count mismatch")
    renderer.visuals[visual.id] = handle
    return handle
