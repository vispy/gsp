"""Native view ownership and offscreen capture execution."""

from __future__ import annotations

import ctypes
import tempfile
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gsp_datoviz.capabilities import (
    datoviz_v04_capture_diagnostics,
    datoviz_v04_capture_ready,
)

from ._state import (
    DatovizV04Unavailable,
    DatovizV04Unsupported,
)
from .capture import (
    _encode_rgba8_png,
)
from ._panel_msaa import realize_panel_msaa
from ._text_batches import flush_native_text_batches
from .native_api import (
    _ctypes_pointer_arg,
    _datoviz_view_kind_value,
    _datoviz_view_size_desc,
    _is_null_handle,
    _require_datoviz_success,
)

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def capture_png_bytes(self: DatovizV04ProtocolRenderer) -> bytes:
    """Render one offscreen frame and return PNG screenshot/export bytes."""
    result = _capture(self, raw=False)
    assert isinstance(result, bytes)
    return result


def capture_rgba8(self: DatovizV04ProtocolRenderer) -> tuple[int, int, bytes]:
    """Read owned, top-down RGBA pixels before any PNG encoding."""
    result = _capture(self, raw=True)
    assert isinstance(result, tuple)
    return result


def _capture(self: DatovizV04ProtocolRenderer, *, raw: bool) -> bytes | tuple[int, int, bytes]:
    if self._closed:
        raise RuntimeError("renderer is closed")
    if self.figure_layers_held:
        raise RuntimeError("figure layer renderer is held after failure; close it")
    if self.frame_draw_allowed is not None and not self.frame_draw_allowed():
        raise RuntimeError("frame capture is blocked during preparation, commit or after close")
    if not datoviz_v04_capture_ready(self.dvz):
        diagnostics = ", ".join(datoviz_v04_capture_diagnostics(self.dvz))
        raise DatovizV04Unavailable(f"Datoviz offscreen PNG capture is unavailable: {diagnostics}")

    flush_native_text_batches(self)  # no-op unless labels were added after the build
    view = self._ensure_offscreen_view()
    # Capture and window views share one native figure. An enabled offscreen
    # view would keep solving that figure at the export size in the app loop.
    # Coordinated figure-layer frames own their suspension policy separately.
    suspend = self.live_view is not None and not self.figure_layers
    setter = getattr(self.dvz, "dvz_view_set_render_enabled", None)
    if suspend and callable(setter):
        _require_datoviz_success(setter(view, True), "capture render resume failed")
    try:
        return _read_frame(self, view, raw=raw)
    finally:
        if suspend and callable(setter):
            _require_datoviz_success(setter(view, False), "capture render suspension failed")
            request = getattr(self.dvz, "dvz_view_request_frame", None)
            if callable(request):
                _require_datoviz_success(
                    request(self.live_view), "live redraw after capture failed"
                )


def _read_frame(
    self: DatovizV04ProtocolRenderer, view: Any, *, raw: bool
) -> bytes | tuple[int, int, bytes]:
    self._render_offscreen_frame()
    checks = getattr(self, "maxn_checks", None)
    if checks:
        from ._axis_scales import verify_committed_major_ticks

        # DESIGN-r2 R3/R8: committed matrix ticks gate every readback.
        verify_committed_major_ticks(self.dvz, checks)
    if getattr(self, "infinite_line_checks", None):
        from .visual_lowering import verify_committed_infinite_lines

        # Infinite-line DESIGN section 5: committed segments gate every readback.
        verify_committed_infinite_lines(self)

    if all(hasattr(self.dvz, name) for name in ("dvz_view_canvas", "dvz_canvas_capture_rgba_into")):
        width = self.resolved_canvas.framebuffer_width
        height = self.resolved_canvas.framebuffer_height
        byte_count = width * height * 4
        rgba = (ctypes.c_uint8 * byte_count)()
        canvas = self.dvz.dvz_view_canvas(view)
        if _is_null_handle(canvas):
            raise DatovizV04Unavailable("Datoviz offscreen canvas lookup failed")
        _require_datoviz_success(
            self.dvz.dvz_canvas_capture_rgba_into(
                canvas,
                width,
                height,
                rgba,
                byte_count,
            ),
            "Datoviz offscreen RGBA capture failed",
        )
        if raw:
            return width, height, bytes(rgba)
        return _encode_rgba8_png(width, height, bytes(rgba))

    if raw:
        raise DatovizV04Unavailable("Direct capture requires Datoviz RGBA readback")

    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as file:
            path = Path(file.name)
        _require_datoviz_success(
            self.dvz.dvz_view_capture_png(view, str(path).encode()),
            "Datoviz offscreen PNG capture failed",
        )
        return path.read_bytes()
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _ensure_offscreen_view(self: DatovizV04ProtocolRenderer) -> Any:
    """Create the lazy offscreen app/view pair used by PNG capture."""
    if self.offscreen_view is not None:
        return self.offscreen_view

    self._ensure_app("offscreen")
    # Preserve logical pixels separately from the framebuffer. The convenience
    # offscreen factory treats its dimensions as framebuffer pixels at scale 1.
    size = _datoviz_view_size_desc(self.dvz, self.resolved_canvas.requested_size)
    if size is not None and all(
        callable(getattr(self.dvz, name, None)) for name in ("dvz_view_desc", "dvz_view")
    ):
        desc = self.dvz.dvz_view_desc(_datoviz_view_kind_value(self.dvz, "offscreen"))
        for field in (
            "policy",
            "width",
            "height",
            "reference_dpi",
            "requested_device_scale",
            "monitor_dpi_x_override",
            "monitor_dpi_y_override",
            "strict_framebuffer_size",
        ):
            setattr(desc, f"size_{field}", getattr(size, field))
        self.offscreen_view = self.dvz.dvz_view(self.app, self.figure, _ctypes_pointer_arg(desc))
    else:
        if self.resolved_canvas.framebuffer_per_canvas_px != 1.0:
            raise DatovizV04Unavailable(
                "scaled offscreen capture requires the public Datoviz view size descriptor"
            )
        self.offscreen_view = self.dvz.dvz_view_offscreen(
            self.app,
            self.figure,
            self.resolved_canvas.framebuffer_width,
            self.resolved_canvas.framebuffer_height,
        )
    if _is_null_handle(self.offscreen_view):
        raise DatovizV04Unavailable("Datoviz offscreen view creation failed")
    realize_panel_msaa(self, self.offscreen_view, "offscreen")
    _validate_consumed_axis_frames(self)
    return self.offscreen_view


def _validate_consumed_axis_frames(self: DatovizV04ProtocolRenderer) -> None:
    from ._consumed_axes import assert_consumed_axes_geometry

    saved = self.panel_id
    try:
        for panel_id in self._panel_states:
            self.activate_panel(panel_id)
            assert_consumed_axes_geometry(self)
    finally:
        self.activate_panel(saved)


_window_numbers = count(1)


def _ensure_live_view(self: DatovizV04ProtocolRenderer) -> Any:
    """Create the lazy interactive app/view pair used by show()."""
    if self._closed:
        raise RuntimeError("renderer is closed")
    flush_native_text_batches(self)  # no-op unless labels were added after the build
    if self.live_view is not None:
        return self.live_view

    self._ensure_app("interactive")
    if self.window_title is None:
        self.window_title = f"Datoviz — Figure {next(_window_numbers)}".encode()
    view_window = getattr(self.dvz, "dvz_view_window", None)
    if view_window is not None:
        self.live_view = view_window(
            self.app,
            self.figure,
            self.resolved_canvas.host_logical_width,
            self.resolved_canvas.host_logical_height,
            self.window_title,
        )
        if _is_null_handle(self.live_view):
            raise DatovizV04Unavailable("Datoviz interactive window view creation failed")
        realize_panel_msaa(self, self.live_view, "live")
        _validate_consumed_axis_frames(self)
        _suspend_live_export_view(self)
        return self.live_view

    view_glfw = getattr(self.dvz, "dvz_view_glfw", None)
    if view_glfw is not None:
        self.live_view = view_glfw(
            self.app,
            self.figure,
            self.resolved_canvas.host_logical_width,
            self.resolved_canvas.host_logical_height,
            self.window_title,
        )
        if _is_null_handle(self.live_view):
            raise DatovizV04Unavailable("Datoviz interactive GLFW view creation failed")
        realize_panel_msaa(self, self.live_view, "live")
        _validate_consumed_axis_frames(self)
        _suspend_live_export_view(self)
        return self.live_view

    view = getattr(self.dvz, "dvz_view", None)
    if view is None:
        raise DatovizV04Unavailable("Datoviz interactive view is unavailable: missing dvz_view")
    self.live_view = view(self.app, self.figure, None)
    if _is_null_handle(self.live_view):
        raise DatovizV04Unavailable("Datoviz interactive view creation failed")
    realize_panel_msaa(self, self.live_view, "live")
    _validate_consumed_axis_frames(self)
    _suspend_live_export_view(self)
    return self.live_view


def _suspend_live_export_view(self: DatovizV04ProtocolRenderer) -> None:
    if self.offscreen_view is not None and not self.figure_layers:
        setter = getattr(self.dvz, "dvz_view_set_render_enabled", None)
        if callable(setter):
            _require_datoviz_success(
                setter(self.offscreen_view, False), "live export view suspension failed"
            )


def _ensure_app(self: DatovizV04ProtocolRenderer, purpose: str) -> Any:
    """Create the lazy Datoviz app shared by live and offscreen views."""
    if self.app is not None:
        return self.app
    app = getattr(self.dvz, "dvz_app", None)
    if app is None:
        raise DatovizV04Unavailable(
            f"Datoviz {purpose} app creation is unavailable: missing dvz_app"
        )
    self.app = app(self.scene)
    if _is_null_handle(self.app):
        raise DatovizV04Unavailable(f"Datoviz {purpose} app creation failed")
    return self.app


def _render_offscreen_frame(self: DatovizV04ProtocolRenderer) -> None:
    view_render_once = getattr(self.dvz, "dvz_view_render_once", None)
    if view_render_once is not None:
        result = view_render_once(self.offscreen_view)
    else:
        app_render_once = getattr(self.dvz, "dvz_app_render_once", None)
        if app_render_once is not None:
            result = app_render_once(self.app)
        else:
            result = self.dvz.dvz_app_run(self.app, 1)
    frame_ready = getattr(self.dvz, "DVZ_CANVAS_FRAME_READY", 0)
    if result not in (0, None, frame_ready):
        raise DatovizV04Unsupported("Datoviz offscreen frame render failed")
