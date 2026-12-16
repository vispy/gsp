"""Native synchronous frame commits and completed resize-resource retirement."""

from __future__ import annotations

from typing import Any
from dataclasses import replace
import math

import numpy as np

from gsp import Scene
from gsp.frames import FrameCoordinator, FrameReason, initial_frame_layout
from gsp.protocol import CanvasSize, ResolvedCanvas, ResolvedLayoutSnapshot, TextAnchorY

from . import frame_data
from ._text_markup import native_formula_box_extent
from .text import _set_text_placement, _text_anchor_y_value

from .native_api import (
    _ctypes_pointer_arg,
    _is_null_handle,
    _require_datoviz_success,
    _resolve_datoviz_canvas_size,
    _resolved_canvas_from_datoviz,
    _set_data_view_payload,
    _set_visual_field,
)


def install(session: Any, scene: Scene, renderer: Any) -> FrameCoordinator:
    d = renderer.dvz
    layout = renderer.authoritative_layout_snapshot() or initial_frame_layout(
        scene, renderer.resolved_canvas
    )
    active = renderer.panel_id
    for panel in layout.panels:
        renderer.activate_panel(panel.panel_id)
        renderer.consumed_layout_snapshot = replace(layout, panels=(panel,))
        renderer._store_active_panel_state()
    renderer.activate_panel(active)
    renderer.set_authoritative_scene_layout_snapshot(layout)
    style_basis = (
        renderer.resolved_canvas.framebuffer_per_canvas_px / renderer.resolved_canvas.device_scale_x
    )

    def current() -> tuple[Scene, int, ResolvedLayoutSnapshot]:
        accepted, _ = session._scene_renderers[scene.id]
        return accepted, session._scene_revisions[scene.id], layout

    initial = renderer.resolved_canvas
    event_target: tuple[float, float, float, float] | None = None

    def resolve(size: CanvasSize) -> ResolvedCanvas:
        resolved = _resolve_datoviz_canvas_size(d, size)
        if (
            resolved.canvas_width_px != resolved.host_logical_width
            or resolved.canvas_height_px != resolved.host_logical_height
        ):
            raise ValueError("frame updates require canvas pixels matching host logical pixels")
        rounding = 0.5 / min(initial.canvas_width_px, initial.canvas_height_px) + 0.5 / min(
            resolved.canvas_width_px, resolved.canvas_height_px
        )
        if not math.isclose(
            resolved.framebuffer_per_canvas_px / resolved.device_scale_x,
            style_basis,
            rel_tol=rounding,
        ):
            raise ValueError(
                "frame updates cannot change the retained pixel-style basis; render a new scene"
            )
        if not _is_null_handle(renderer.live_view):
            observed = _resolved_canvas_from_datoviz(
                renderer.canvas_size, d.dvz_view_resolved_size(renderer.live_view)
            )
            target = event_target or (
                observed.host_logical_width,
                observed.host_logical_height,
                observed.device_scale_x,
                observed.device_scale_y,
            )
            if (
                resolved.host_logical_width,
                resolved.host_logical_height,
                resolved.device_scale_x,
                resolved.device_scale_y,
            ) != target:
                raise ValueError(
                    "hosted frame extent must match the observed window; resize the host first"
                )
        return resolved

    def views() -> tuple[Any, ...]:
        if renderer._closed:
            return ()
        return tuple(
            v for v in (renderer.offscreen_view, renderer.live_view) if not _is_null_handle(v)
        )

    def pause() -> None:
        for view in views():
            _require_datoviz_success(
                d.dvz_view_set_render_enabled(view, False), "frame render suspension failed"
            )

    pending_retirements: list[Any] = []

    def resume() -> None:
        if pending_retirements:
            # Drain the coherent resized frame only after canonical acceptance
            # and producer outcome publication. Keep the frontend guard closed.
            canvas = renderer.resolved_canvas
            for view in views():
                _require_datoviz_success(
                    d.dvz_view_set_render_enabled(view, True), "frame resize drain failed"
                )
                status = d.dvz_view_render_once(view)
                if status != d.DVZ_CANVAS_FRAME_READY:
                    raise RuntimeError("frame resize completion failed")
                pixels = d.dvz_view_capture_rgba(view)
                if pixels is None or pixels.shape[:2] != (
                    canvas.framebuffer_height,
                    canvas.framebuffer_width,
                ):
                    raise RuntimeError("frame resize completed capture failed")
                _require_datoviz_success(
                    d.dvz_view_set_render_enabled(view, False),
                    "frame resize drain suspension failed",
                )
            for field in pending_retirements:
                d.dvz_sampled_field_destroy(field)
            pending_retirements.clear()
        for view in views():
            _require_datoviz_success(
                d.dvz_view_set_render_enabled(view, True), "frame render resume failed"
            )
            d.dvz_view_request_frame(view)

    def hold() -> None:
        renderer.figure_layers_held = True
        pause()

    def cleanup() -> None:
        if renderer.frame_input_cleanup is not None:
            renderer.frame_input_cleanup()
            renderer.frame_input_cleanup = None
        for nav in renderer.live_navigations.values():
            nav.close()
        renderer.live_navigations.clear()
        renderer.live_navigation = None

    prepared: list[Any] = []
    formula_baselines: list[tuple[Any, float]] = []

    def preflight(updated: Scene) -> None:
        nonlocal prepared, formula_baselines
        prepared = []
        formula_baselines = []
        assert updated.canvas_size is not None
        canvas = resolve(updated.canvas_size)
        prepared = frame_data.prepare(updated, current()[0], renderer, canvas)
        if (canvas.device_scale_x, canvas.device_scale_y) != (
            renderer.resolved_canvas.device_scale_x,
            renderer.resolved_canvas.device_scale_y,
        ):
            screen_scale = (canvas.device_scale_x + canvas.device_scale_y) / 2.0
            for record in renderer.retained_formula_baselines:
                box = native_formula_box_extent(
                    d, renderer.scene, record.text, record.size_px * screen_scale, record.style
                )
                if box is None:
                    raise ValueError(
                        "GSP_TEXT_MARKUP_UNSUPPORTED: formula baseline needs native box metrics"
                    )
                formula_baselines.append(
                    (record, _text_anchor_y_value(TextAnchorY.BASELINE, formula_box=box))
                )

    def apply(updated: Scene, canvas: ResolvedCanvas, fresh: ResolvedLayoutSnapshot) -> None:
        nonlocal layout
        old_canvas = renderer.resolved_canvas
        resized = (
            canvas.framebuffer_width,
            canvas.framebuffer_height,
            canvas.canvas_width_px,
            canvas.canvas_height_px,
        ) != (
            old_canvas.framebuffer_width,
            old_canvas.framebuffer_height,
            old_canvas.canvas_width_px,
            old_canvas.canvas_height_px,
        )
        fields = {}
        if resized:
            for layer in updated.figure_layers:
                height, width = layer.image.shape[:2]
                fields[layer.id] = renderer._create_rgba8_sampled_field(layer.image, width, height)
            for view in views():
                _require_datoviz_success(
                    d.dvz_view_resize_scaled(
                        view,
                        canvas.host_logical_width,
                        canvas.host_logical_height,
                        canvas.device_scale_x,
                    ),
                    "frame target resize failed",
                )
        renderer.resolved_canvas = canvas
        renderer.canvas_size = updated.canvas_size
        renderer.width, renderer.height = canvas.framebuffer_width, canvas.framebuffer_height
        for record, anchor in formula_baselines:
            record.placement.text_anchor[1] = anchor
            _set_text_placement(d, record.native_text, record.placement)
        formula_baselines.clear()
        try:
            frame_data.apply(prepared, renderer, coordinator.traffic)
        finally:
            prepared.clear()
        from ._screen_geometry import refresh_screen_geometry

        active = renderer.panel_id
        for panel in fresh.panels:
            renderer.activate_panel(panel.panel_id)
            for visual in updated.visuals_for_panel(panel.panel_id):
                refresh_screen_geometry(renderer, visual)
            p, target = panel.plot_rect_px, fresh.render_target
            bounds = (
                p.x / target.logical_width_px,
                p.y / target.logical_height_px,
                p.width / target.logical_width_px,
                p.height / target.logical_height_px,
            )
            desc = d.dvz_panel_desc()
            desc.x, desc.y, desc.width, desc.height = bounds
            _require_datoviz_success(
                d.dvz_panel_set_desc(renderer.panel, _ctypes_pointer_arg(desc)),
                "frame panel placement failed",
            )
            renderer.panel_bounds = bounds
            renderer.consumed_layout_snapshot = ResolvedLayoutSnapshot(
                fresh.snapshot_id, fresh.render_target, (panel,)
            )
            view2d = updated.primary_view_for_panel(panel.panel_id)
            if view2d is not None:
                renderer.apply_retained_view2d_navigation(view2d)
            renderer._store_active_panel_state()
        renderer.activate_panel(active)
        retired = []
        for layer in updated.figure_layers:
            old_field, visual = renderer.figure_layer_handles[layer.id]
            if resized:
                field = fields[layer.id]
                for name, value in (
                    ("extent_px", [[canvas.canvas_width_px, canvas.canvas_height_px]]),
                ):
                    _require_datoviz_success(
                        d.dvz_visual_set_data(visual, name, np.array(value, np.float32)),
                        "frame layer geometry failed",
                    )
                if not _set_visual_field(d, visual, "field", field):
                    raise RuntimeError("frame layer field binding failed")
                renderer.figure_layer_handles[layer.id] = (field, visual)
                retired.append(old_field)
                coordinator.traffic["layer_replacements"] += 1
            else:
                payload = d.dvz_field_data_view()
                _set_data_view_payload(payload, layer.image)
                payload.bytes_per_row, payload.rows_per_image = (
                    layer.image.shape[1] * 4,
                    layer.image.shape[0],
                )
                _require_datoviz_success(
                    d.dvz_sampled_field_set_data(old_field, payload), "frame layer upload failed"
                )
                coordinator.traffic["layer_uploads"] += 1
        renderer.figure_layers = updated.figure_layers
        renderer.set_authoritative_scene_layout_snapshot(fresh)
        pending_retirements.extend(retired)
        layout = fresh

    def accept(updated: Scene) -> int:
        session._renderer_scenes[id(renderer)] = updated
        session._scene_renderers[scene.id] = (updated, renderer)
        session._scene_revisions[scene.id] += 1
        for nav in renderer.live_navigations.values():
            nav.view = next(v for v in updated.views2d if v.id == nav.view.id)
            nav.controller = replace(
                nav.controller,
                current_view2d_revision=f"view-rev:frame:{session._scene_revisions[scene.id]}",
            )
            nav.adapter.update_view2d_revision(nav.controller.current_view2d_revision)
            nav.adapter.set_layout_snapshot(
                replace(layout, panels=(layout.panel(nav.view.panel_id),))
            )
            nav.layout_snapshot_id = layout.snapshot_id
            nav._panel_rect = layout.panel(nav.view.panel_id).plot_rect_px
            nav.layout_stale = False
        return int(session._scene_revisions[scene.id])

    coordinator = FrameCoordinator(
        current=current,
        resolve=resolve,
        apply=apply,
        accept=accept,
        hold=hold,
        pause=pause,
        resume=resume,
        cleanup=cleanup,
        data_updates=callable(getattr(d, "dvz_visual_set_alpha_mode", None)),
        preflight=preflight,
    )
    renderer.frame_draw_allowed = lambda: coordinator.can_draw
    renderer.frame_close = coordinator.close

    def propose(view: Any) -> bool:
        if not coordinator.can_draw:
            return False
        accepted, _ = session._scene_renderers[scene.id]
        try:
            return (
                session.refresh_frame(
                    scene_id=scene.id,
                    expected_revision=session._scene_revisions[scene.id],
                    source_generation=coordinator.source_generation,
                    views2d=tuple(view if v.id == view.id else v for v in accepted.views2d),
                    reason=FrameReason.NAVIGATION,
                )
                is not None
            )
        except Exception:
            session._diagnostics.append("frame_preparation_failed")
            return False

    def resize(event: Any) -> None:
        nonlocal event_target
        if not coordinator.can_draw or _is_null_handle(renderer.live_view):
            return
        observed = _resolved_canvas_from_datoviz(
            renderer.canvas_size,
            d.dvz_view_resolved_size(renderer.live_view),
        )
        old = renderer.resolved_canvas
        # Input is delivered before the view's cached resolved size is updated.
        # Window/scale payloads carry the new host metrics; derive the scalar
        # profile's physical target instead of reading stale framebuffer fields.
        width = float(getattr(event, "window_width", observed.host_logical_width))
        height = float(getattr(event, "window_height", observed.host_logical_height))
        sx = float(getattr(event, "content_scale_x", observed.device_scale_x))
        sy = float(getattr(event, "content_scale_y", observed.device_scale_y))
        if width <= 0 or height <= 0:
            return
        metrics = (width, height, round(width * sx), round(height * sy), sx, sy)
        if metrics == (
            old.host_logical_width,
            old.host_logical_height,
            old.framebuffer_width,
            old.framebuffer_height,
            old.device_scale_x,
            old.device_scale_y,
        ):
            return
        try:
            if sx != sy:
                raise ValueError("frame updates require uniform device scale")
            size = replace(
                CanvasSize.host_logical_px(width, height),
                reference_dpi=old.requested_size.reference_dpi,
                requested_device_scale=sx,
            )
            event_target = (width, height, sx, sy)
            receipt = session.refresh_frame(
                scene_id=scene.id,
                expected_revision=session._scene_revisions[scene.id],
                source_generation=coordinator.source_generation,
                canvas_size=size,
                reason=FrameReason.RESIZE,
            )
            if receipt is None:
                coordinator.invalidate()
        except Exception:
            if coordinator.can_draw:
                coordinator.invalidate()
            session._diagnostics.append("frame_resize_failed")
        finally:
            event_target = None

    renderer.frame_navigation = propose
    renderer.frame_resize = resize
    return coordinator


def install_input(renderer: Any) -> None:
    from ._state import DVZ_INPUT_EVENT_RESIZE, DVZ_INPUT_EVENT_SCALE
    from .native_api import _enum_value

    if renderer.frame_input_cleanup is not None:
        return
    d = renderer.dvz
    router = d.dvz_view_input(renderer._ensure_live_view())

    def on_input(_router: Any, event_ptr: Any, _user: Any) -> None:
        event = event_ptr.contents
        kind = int(event.type)
        if kind in (
            _enum_value(d, "DvzInputEventType", "DVZ_INPUT_EVENT_RESIZE", DVZ_INPUT_EVENT_RESIZE),
            _enum_value(d, "DvzInputEventType", "DVZ_INPUT_EVENT_SCALE", DVZ_INPUT_EVENT_SCALE),
        ):
            resize_kind = _enum_value(
                d, "DvzInputEventType", "DVZ_INPUT_EVENT_RESIZE", DVZ_INPUT_EVENT_RESIZE
            )
            renderer.frame_resize(
                event.content.resize if kind == resize_kind else event.content.scale
            )

    native_callback = d.DvzInputCallback(on_input)
    token = d.dvz_input_subscribe_event(router, native_callback, None)
    if not token:
        raise RuntimeError("frame resize input subscription failed")

    # Keep the Python callback alive independently of facade implementation.
    def close() -> None:
        _ = native_callback
        d.dvz_input_unsubscribe(router, token)

    renderer.frame_input_cleanup = close
