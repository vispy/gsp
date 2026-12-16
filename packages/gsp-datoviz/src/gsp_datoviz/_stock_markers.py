"""Submit immutable, source-ordered stock batches through a live Datoviz V1 facade."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer
    from gsp.scene import Scene
from collections.abc import Callable

import ctypes
import math
import sys
from types import ModuleType
import numpy as np
from gsp.protocol import StockMarkerBatchV1, StockMarkerProfile, View2D

from ._state import DatovizV04Unsupported
from .native_api import _add_visual_to_panel, _enum_value, _is_null_handle, _visual_attach_desc

_CFUNC_PTR: type[Any] = getattr(ctypes, "_CFuncPtr")

# Explicit translation. The legacy marker discriminants 1..4 have other meanings.
_PROFILES = {
    StockMarkerProfile.DISC: ("DISC", 1, "marker.stock.disc.v1"),
    StockMarkerProfile.OPEN_PLUS: ("OPEN_PLUS", 2, "marker.stock.plus.v1"),
    StockMarkerProfile.TRIANGLE_ROUND: ("TRIANGLE_ROUND", 3, "marker.stock.triangle.round.v1"),
    StockMarkerProfile.TRIANGLE_MITER: ("TRIANGLE_MITER", 4, "marker.stock.triangle.miter.v1"),
}


class _ObservedCall:
    """Forward first. Only the result and call metadata reach the observer."""

    __slots__ = ("__wrapped__", "_name", "_observe")

    def __init__(self, function: Any, name: str, observe: Callable[..., None]) -> None:
        object.__setattr__(self, "__wrapped__", function)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_observe", observe)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__wrapped__, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.__wrapped__, name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self.__wrapped__(*args, **kwargs)
        try:
            if kwargs:
                self._observe(self._name, args, result, kwargs)
            else:
                self._observe(self._name, args, result)
        except Exception:
            # Observation is optional, and cannot replace the successful result.
            pass
        return result


class _LiveObserver:
    """Adapter-owned call-through surface for the gallery's trusted observer."""

    __slots__ = ("_real", "_observe")

    def __init__(self, api: ModuleType, observe: Callable[..., None]) -> None:
        if (
            type(api) is not ModuleType
            or api is not sys.modules.get("datoviz")
            or not callable(observe)
        ):
            raise TypeError("expected the live Datoviz module and a call observer")
        object.__setattr__(self, "_real", api)
        object.__setattr__(self, "_observe", observe)

    def __getattr__(self, name: str) -> Any:
        op = getattr(self._real, name)
        if (name.startswith("dvz_") or name == "stock_marker_v1") and callable(op):
            return _ObservedCall(op, name, self._observe)
        return op


def _live(dvz: Any) -> ModuleType | None:
    api = sys.modules.get("datoviz")
    if type(api) is not ModuleType:
        return None
    if dvz is api or (type(dvz) is _LiveObserver and dvz._real is api):
        return sys.modules["datoviz"]
    return None


def _profile_value(api: Any, profile: StockMarkerProfile) -> Any:
    name, expected, _ = _PROFILES[profile]
    value = getattr(api, "DVZ_STOCK_MARKER_PROFILE_V1_" + name)
    if int(value) != expected:
        raise ValueError("stock marker profile ABI mismatch")
    return value


def _binding_ok(api: Any, raw: Any) -> bool:
    """Match complete V1 layout, symbols and fresh defaults on the same loaded library."""
    if type(raw) is not ModuleType or not isinstance(getattr(raw, "dvz", None), ctypes.CDLL):
        return False
    try:
        creator = api.stock_marker_v1
        module = sys.modules.get("datoviz.stock_markers")
        if (
            type(module) is not ModuleType
            or module.stock_marker_v1 is not creator
            or creator.__globals__ is not vars(module)
            or module._raw is not api.raw
        ):
            return False
        p = ctypes.POINTER
        u32, u64, f64 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_double
        desc, style = raw.DvzStockMarkerDescV1, raw.DvzStockMarkerStyleV1
        span, indices, rgba = (
            raw.DvzStockMarkerF64SpanV1,
            raw.DvzStockMarkerU32SpanV1,
            raw.DvzStockMarkerRGBA8SpanV1,
        )

        def layout(record: Any, n: int, fields: Any) -> bool:
            return (
                ctypes.sizeof(record) == n
                and ctypes.alignment(record) == 8
                and record._fields_ == [(k, t) for k, t, _ in fields]
                and all(getattr(record, k).offset == i for k, t, i in fields)
            )

        if not all(
            layout(r, 16, (("data", p(dtype), 0), ("byte_size", u64, 8)))
            for r, dtype in ((span, f64), (indices, u32), (rgba, ctypes.c_uint8))
        ):
            return False
        if not layout(
            style,
            40,
            (
                ("struct_size", u32, 0),
                ("abi_version", u32, 4),
                ("profile", u32, 8),
                ("quarter_turns", u32, 12),
                ("origin", u32, 16),
                ("antialiased", u32, 20),
                ("reserved", u32 * 2, 24),
                ("stroke_width_px", f64, 32),
            ),
        ):
            return False
        if not layout(
            desc,
            168,
            (
                ("struct_size", u32, 0),
                ("abi_version", u32, 4),
                ("flags", u32, 8),
                ("item_count", u32, 12),
                ("source_count", u32, 16),
                ("reserved", u32 * 3, 20),
                ("style", style, 32),
                ("revision", u64, 72),
                ("canvas_to_logical_scale", f64, 80),
                ("positions", span, 88),
                ("source_indices", indices, 104),
                ("nominal_sizes_px", span, 120),
                ("face_rgba8", rgba, 136),
                ("edge_rgba8", rgba, 152),
            ),
        ):
            return False
        scene, panel, visual = p(raw.DvzScene), p(raw.DvzPanel), p(raw.DvzVisual)
        for name, args, out in (
            (
                "dvz_panel_visual_coord_state",
                [panel, visual, p(raw.DvzCoordAttachState)],
                ctypes.c_bool,
            ),
            (
                "dvz_visual_data",
                [visual, ctypes.c_char_p, p(raw.DvzVisualDataView)],
                ctypes.c_int32,
            ),
            ("dvz_panel_resolve_frame", [panel], p(raw.DvzPanelFrameSnapshot)),
            (
                "dvz_panel_frame_info",
                [p(raw.DvzPanelFrameSnapshot), p(raw.DvzPanelFrameInfo)],
                ctypes.c_bool,
            ),
            ("dvz_panel_frame_unref", [p(raw.DvzPanelFrameSnapshot)], None),
            ("dvz_scene", [], scene),
            ("dvz_scene_destroy", [scene], None),
            ("dvz_visual_destroy", [visual], None),
            ("dvz_panel_add_visual", [panel, visual, p(raw.DvzVisualAttachDesc)], ctypes.c_int32),
            ("dvz_panel_visual_slots_remaining", [panel], u32),
            ("dvz_scene_visual_slots_remaining", [scene], u32),
            ("dvz_stock_marker_v1", [scene, p(desc), p(visual)], ctypes.c_int32),
            ("dvz_stock_marker_validate_v1", [p(desc)], ctypes.c_int32),
            ("dvz_stock_marker_style_v1", [], style),
            ("dvz_stock_marker_desc_v1", [], desc),
        ):
            op = getattr(raw, name)
            if (
                not isinstance(op, _CFUNC_PTR)
                or op is not getattr(api, name)
                or op is not getattr(module._raw, name)
                or op.argtypes != args
                or op.restype is not out
                or ctypes.cast(op, ctypes.c_void_p).value
                != ctypes.cast(raw.dvz[name], ctypes.c_void_p).value
            ):
                return False
        for profile in _PROFILES:
            code = _profile_value(api, profile)
            if type(code) is not raw.DvzStockMarkerProfileCodeV1:
                return False
        if int(raw.DVZ_STOCK_MARKER_ORIGIN_V1_SOURCE_OFFSET) != 1:
            return False
        default = style(struct_size=40, abi_version=1, profile=1, origin=1, antialiased=1)
        empty = desc(struct_size=168, abi_version=1, style=default, canvas_to_logical_scale=1.0)
        return bytes(default) == bytes(raw.dvz_stock_marker_style_v1()) and bytes(empty) == bytes(
            raw.dvz_stock_marker_desc_v1()
        )
    except (AttributeError, TypeError, RuntimeError, ValueError, OSError, KeyError):
        return False


def stock_marker_capabilities(dvz: Any) -> tuple[str, ...]:
    """Check the loaded ABI and exercise each profile in a disposable scene."""
    api = _live(dvz)
    if api is None or not callable(getattr(api, "stock_marker_v1", None)):
        return ()
    raw = sys.modules.get("datoviz._ctypes")
    if raw is None or not _binding_ok(api, raw):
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


def stock_reservations(
    scene: Scene, max_buffer_bytes: int | None
) -> tuple[int, dict[str, int]] | None:
    """Bound a new, independent dense-data scene before any renderer allocation.

    One axis can allocate five paths and one text with two glyph children. Allow
    both standard axes even without explicit guides. Reserve a title panel, border,
    background and both glyph paths separately. No public scene buffer is created
    or retired by this profile. Attribute uploads are independent dense allocations.
    """
    from gsp.protocol import (
        CoordinateSpace,
        MarkerVisual,
        PathVisual,
        PointVisual,
        PathCoverage,
        PrimitiveVisual,
        PrimitiveTopology,
        SegmentVisual,
        TextMarkup,
        TextVisual,
    )

    if not any(type(v) is StockMarkerBatchV1 for v in scene.visuals):
        return None
    if (
        scene.views3d
        or scene.axis_domains
        or scene.textures
        or scene.transforms
        or scene.polar_axis_guides
        or scene.axes3d_guides
        or scene.color_scales
        or scene.colorbar_guides
        or scene.figure_layers
    ):
        raise DatovizV04Unsupported("unbudgeted stock marker decorations")
    shared = 2 + 6 * len(scene.figure_title_guides)
    total = shared
    by_panel = {}
    for panel in scene.panels:
        view = scene.primary_view_for_panel(panel.id)
        assert view is not None
        axes = sum(g.view_id == view.id for g in scene.axis_guides)
        titles = sum(g.panel_id == panel.id for g in scene.panel_text_guides)
        # One attachment and one constructor per dense data visual. Include
        # hidden geometry so a visibility change cannot evade the same ceiling.
        members = scene.visuals_for_panel(panel.id, include_hidden=True)
        extra_slots = 0
        for v in members:
            if type(v) is TextVisual:
                if (
                    v.coordinate_space not in (CoordinateSpace.AXES, CoordinateSpace.DATA)
                    or v.markup is not TextMarkup.PLAIN
                    or v.transform is not None
                    or len(v.texts) != 1
                    or len(v.texts[0].encode("utf-8")) > 128
                ):
                    raise DatovizV04Unsupported(
                        "stock marker companion requires one short plain axes or data label"
                    )
                extra_slots += 2  # The text constructor can own two glyph children.
                continue
            # A filled step plot is one nonindexed triangle list. Bound
            # its dense position upload just as for the stock markers.
            if type(v) is PrimitiveVisual:
                if (
                    v.topology is not PrimitiveTopology.TRIANGLE_LIST
                    or v.positions.shape[1] != 2
                    or v.coordinate_space is not CoordinateSpace.DATA
                    or v.indices is not None
                    or v.color_encoding is not None
                    or v.coordinate_mapping is not None
                    or v.transform is not None
                ):
                    raise DatovizV04Unsupported(
                        "stock marker companion requires dense 2D triangles"
                    )
                if max_buffer_bytes is not None and 12 * len(v.positions) > max_buffer_bytes:
                    raise DatovizV04Unsupported("triangle position upload exceeds the device limit")
                continue
            if type(v) not in (
                StockMarkerBatchV1,
                PathVisual,
                MarkerVisual,
                PointVisual,
                SegmentVisual,
            ) or (type(v) is PathVisual and v.coverage is not PathCoverage.LEGACY):
                raise DatovizV04Unsupported(
                    "stock marker companion has no dense allocation profile"
                )
            if (
                type(v) is StockMarkerBatchV1
                and max_buffer_bytes is not None
                and 12 * len(v.positions) > max_buffer_bytes
            ):
                raise DatovizV04Unsupported("stock marker position upload exceeds the device limit")
        # A legend has two frame visuals, up to two shadow visuals,
        # up to two handle visuals per
        # entry, and one text with two glyph children per label and title.
        legends = sum(
            2
            + 2 * bool(guide.frame.shadow_offset_px)
            + 5 * len(guide.entries)
            + 3 * sum(entry.label.count("\n") for entry in guide.entries)
            + sum(len(entry.handle.strokes) for entry in guide.entries)
            + 3 * int(guide.title is not None)
            for guide in scene.legend_guides
            if guide.panel_id == panel.id
        )
        by_panel[panel.id] = (
            2 + 8 * max(2, axes) + 4 * titles + len(members) + extra_slots + legends
        )
        total += by_panel[panel.id]
    # All panels share the scene's lifetime slots. Datoviz emits separate
    # render nodes per panel. Conservatively allow every attachment on that
    # panel, pending text and all figure overhead to land in one node.
    if total > 256:
        raise DatovizV04Unsupported("stock marker scene lifetime capacity exceeded")
    if any(shared + demand > 128 for demand in by_panel.values()):
        raise DatovizV04Unsupported("stock marker render pass capacity exceeded")
    return total, by_panel


def _capacity(renderer: Renderer, need: int) -> tuple[int, ...]:
    raw = sys.modules.get("datoviz._ctypes")
    values = []
    for owner, pointer in (("Scene", renderer.scene), ("Panel", renderer.panel)):
        name = f"dvz_{owner.lower()}_visual_slots_remaining"
        f: Any = getattr(raw, name, None)
        op = getattr(renderer.dvz, name, None)
        if (
            f is None
            or not isinstance(f, _CFUNC_PTR)
            or f.restype != ctypes.c_uint32
            or tuple(f.argtypes or ()) != (ctypes.POINTER(getattr(raw, "Dvz" + owner)),)
            or type(pointer) is not f.argtypes[0]
            or (
                op is not f
                and not (
                    type(renderer.dvz) is _LiveObserver
                    and type(op) is _ObservedCall
                    and op.__wrapped__ is f
                )
            )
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


def _dense_payload(dvz: Any, handle: Any, v: StockMarkerBatchV1, scale: float) -> None:
    """Check all six realized attributes in native storage while the candidate is live."""
    count = len(v.positions)
    positions = np.zeros((count, 3), np.float32)
    positions[:, :2] = v.positions - v.positions[0]
    code = _PROFILES[v.style.profile][1] | (v.style.quarter_turns << 8)
    blank = np.zeros((count, 4), np.uint8)
    for name, array in (
        ("position", positions),
        ("color", v.face_rgba8 if v.face_rgba8 is not None else blank),
        ("size", (v.nominal_sizes_px * scale).astype(np.float32)),
        ("line_width", np.full(count, v.style.stroke_width_px * scale, np.float32)),
        ("shape", np.full(count, code, np.uint32)),
        ("edge_rgba8", v.edge_rgba8 if v.edge_rgba8 is not None else blank),
    ):
        value = dvz.DvzVisualDataView()
        if (
            dvz.dvz_visual_data(handle, name.encode(), ctypes.byref(value)) != 0
            or not value.data
            or value.item_count != count
            or value.item_size != array.nbytes // count
            or value.source != 0
            or ctypes.string_at(value.data, array.nbytes) != array.tobytes()
        ):
            raise DatovizV04Unsupported("unexpected retained marker data: " + name)


def _plot_proof(renderer: Renderer, dvz: Any) -> tuple[object, ...]:
    frame = dvz.dvz_panel_resolve_frame(renderer.panel)
    if not frame:
        raise DatovizV04Unsupported("missing marker panel frame")
    try:
        info = dvz.DvzPanelFrameInfo(struct_size=ctypes.sizeof(dvz.DvzPanelFrameInfo))
        if not dvz.dvz_panel_frame_info(frame, ctypes.byref(info)) or not info.has_view2d:
            raise DatovizV04Unsupported("missing marker data view")
        c = renderer.resolved_canvas

        def rect(r: Any) -> tuple[float, float, float, float]:
            return (r.x, r.y, r.width, r.height)

        left, t, w, h = rect(info.plot_rect_px)
        if (
            not info.snapshot_id
            or not info.panel_id
            or not info.view_id
            or not info.figure_id
            or not info.has_valid_visible_x
            or not info.has_valid_visible_y
            or (info.logical_width_px, info.logical_height_px)
            != (c.host_logical_width, c.host_logical_height)
            or (info.framebuffer_width_px, info.framebuffer_height_px)
            != (c.framebuffer_width, c.framebuffer_height)
            or (info.device_scale_x, info.device_scale_y)
            != (float(np.float32(c.device_scale_x)), float(np.float32(c.device_scale_y)))
            or rect(info.grid_clip_rect_px) != (left, t, w, h)
            or not (
                0 <= left < left + w <= info.logical_width_px + 0.001
                and 0 <= t < t + h <= info.logical_height_px + 0.001
            )
        ):
            raise DatovizV04Unsupported("invalid marker layout, clip or screen scale")
        return (
            info.figure_id,
            info.panel_id,
            info.view_id,
            rect(info.panel_rect_px),
            rect(info.plot_rect_px),
            tuple(info.visible_data_x),
            tuple(info.visible_data_y),
            bytes(info.data_to_view),
        )
    finally:
        dvz.dvz_panel_frame_unref(frame)


def verify_stock_capacity(renderer: Renderer, scene: Scene) -> tuple[object, ...]:
    active = renderer.panel_id
    signature: list[tuple[object, ...]] = []
    try:
        for panel_id in renderer._panel_states:
            renderer.activate_panel(panel_id)
            free = _capacity(renderer, 0)
            signature.append((panel_id, free))
            if renderer.stock_reservations is not None:
                total, by_panel = renderer.stock_reservations
                if 256 - free[0] > total or 256 - free[1] > by_panel[panel_id]:
                    raise DatovizV04Unsupported("stock marker realization exceeded its reservation")
            markers = [
                v for v in scene.visuals_for_panel(panel_id) if type(v) is StockMarkerBatchV1
            ]
            if markers:
                api = _live(renderer.dvz)
                if api is None:
                    raise DatovizV04Unsupported("stock marker binding unavailable")
                signature.append(_plot_proof(renderer, api))
                for visual in markers:
                    handle = renderer.visuals[visual.id]
                    # DRAWN here is coordinate-chain eligibility, not a physical draw ID.
                    state = api.DvzCoordAttachState(
                        struct_size=ctypes.sizeof(api.DvzCoordAttachState)
                    )
                    if (
                        not api.dvz_panel_visual_coord_state(
                            renderer.panel, handle, ctypes.byref(state)
                        )
                        or state.status != api.DVZ_COORD_ATTACH_DRAWN
                        or state.flags
                        or state.hidden_items
                    ):
                        raise DatovizV04Unsupported(
                            "missing or unsupported stock marker attachment"
                        )
                    _dense_payload(api, handle, visual, renderer._canvas_px_scale())
    finally:
        renderer.activate_panel(active)
    return tuple(signature)


def realize_stock_scene(renderer: Renderer, scene: Scene, png: bytes) -> bytes:
    # Aligned plots can settle one frame after late axis text and title creation.
    previous = verify_stock_capacity(renderer, scene)
    for _ in range(3):
        current = renderer.capture_png_bytes()
        signature = verify_stock_capacity(renderer, scene)
        if current == png and signature == previous:
            return current
        previous, png = signature, current
    raise DatovizV04Unsupported("unstable stock marker layout or realization")


def add_stock_marker_visual(renderer: Renderer, visual: StockMarkerBatchV1) -> Any:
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
    if not _binding_ok(api, sys.modules.get("datoviz._ctypes")):
        raise DatovizV04Unsupported("unverified stock marker library or facade")
    canvas = renderer.resolved_canvas
    if (
        canvas.canvas_to_host_scale_x != canvas.canvas_to_host_scale_y
        or canvas.device_scale_x != canvas.device_scale_y
    ):
        raise DatovizV04Unsupported("stock marker dimensions require isotropic scaling")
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
