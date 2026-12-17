"""Opt-in consumed-layout refresh owned by the live adapter session."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math
from typing import Any
from types import SimpleNamespace

from gsp import Scene
from gsp.protocol import (
    CanvasSize,
    RenderTarget,
    ResolvedLayoutSnapshot,
    View2DNavigationInputAdapter,
)

from .navigation import _zoom_bounds
from .native_api import _ctypes_pointer_arg, _require_datoviz_success


def install_live_layout_provider(
    renderer: Any,
    scene: Scene,
    provider: Callable[[Scene], ResolvedLayoutSnapshot],
) -> None:
    """Install a resolver receiving current views and observed host canvas metrics.

    A fixed snapshot keeps its fail-closed resize behavior unless a caller opts
    into this protocol. Resolution never imports another rendering adapter.
    """
    if renderer.authoritative_layout_snapshot() is None:
        raise ValueError("layout_provider requires a consumed layout_snapshot")
    if not callable(provider):
        raise TypeError("layout_provider must be callable")
    for name in ("dvz_panel_set_desc", "dvz_view_resolved_size"):
        if not callable(getattr(renderer.dvz, name, None)):
            raise ValueError(f"live layout refresh requires public {name}")
    dirty = False

    def refresh(event: Any) -> None:
        nonlocal dirty
        from .session import _validate_consumed_layout_scene
        from ._consumed_axes import assert_consumed_axes_geometry, configure_consumed_axes
        from .layout import (
            _consumed_layout_native_panel_bounds,
            _validate_consumed_perspective_aspect,
        )
        from ._titles import refresh_consumed_titles

        navigations = (
            *renderer.live_navigations.values(),
            *renderer.live_view3d_navigations.values(),
        )
        for nav in navigations:
            nav.layout_stale = True
        old = renderer.authoritative_layout_snapshot()
        width, height = float(event.window_width), float(event.window_height)
        sx, sy = float(event.content_scale_x), float(event.content_scale_y)
        # Hosts can emit resize and scale separately. Wait for one coherent pair;
        # never manufacture logical geometry from an incomplete transition.
        if (
            min(width, height, sx, sy) <= 0
            or not math.isclose(sx, sy)
            or round(width * sx) != event.framebuffer_width
            or round(height * sy) != event.framebuffer_height
        ):
            renderer.live_layout_diagnostics = ("live_layout_waiting_for_coherent_host_metrics",)
            return
        target = RenderTarget(
            width,
            height,
            device_scale=sx,
            dpi=(old.render_target.dpi or 96.0) / old.render_target.device_scale * sx,
            pixel_origin=old.render_target.pixel_origin,
            query_coordinate_space=old.render_target.query_coordinate_space,
        )
        if target == old.render_target and not dirty:
            for nav in navigations:
                nav.layout_stale = False
            renderer.live_layout_stale = False
            return
        current2d = {n.view.id: n.view for n in renderer.live_navigations.values()}
        current3d = {n.view3d.id: n.view3d for n in renderer.live_view3d_navigations.values()}
        live_scene = replace(
            scene,
            canvas_size=replace(
                CanvasSize.host_logical_px(width, height),
                reference_dpi=(old.render_target.dpi or 96.0) / old.render_target.device_scale,
                requested_device_scale=sx,
            ),
            views2d=tuple(current2d.get(v.id, v) for v in scene.views2d),
            views3d=tuple(current3d.get(v.id, v) for v in scene.views3d),
        )
        saved_panel = renderer.panel_id
        try:
            fresh = provider(live_scene)
            if not isinstance(fresh, ResolvedLayoutSnapshot):
                raise TypeError("layout_provider must return ResolvedLayoutSnapshot")
            if fresh.render_target != target:
                raise ValueError("layout_provider target does not match observed host metrics")
            if fresh.snapshot_id == old.snapshot_id and fresh != old:
                raise ValueError("layout_provider reused a stale snapshot identity")
            _validate_consumed_layout_scene(live_scene, fresh)
            for panel in fresh.panels:
                _validate_consumed_perspective_aspect(
                    replace(fresh, panels=(panel,)),
                    next((v for v in live_scene.views3d if v.panel_id == panel.panel_id), None),
                )
            # Native updates happen while every navigation/query remains stale.
            # Publish the scene snapshot only after all panels pass readback.
            dirty = True
            for panel in fresh.panels:
                renderer.activate_panel(panel.panel_id)
                one = replace(fresh, panels=(panel,))
                bounds = _consumed_layout_native_panel_bounds(
                    one,
                    outer=renderer.view2d_axis_state is not None,
                )
                desc = renderer.dvz.dvz_panel_desc()
                desc.x, desc.y, desc.width, desc.height = bounds
                _require_datoviz_success(
                    renderer.dvz.dvz_panel_set_desc(renderer.panel, _ctypes_pointer_arg(desc)),
                    "live consumed panel placement failed",
                )
                renderer.consumed_layout_snapshot = one
                renderer.panel_bounds = bounds
                if renderer.view2d_axis_state is not None:
                    configure_consumed_axes(
                        renderer,
                        tuple(
                            g
                            for g in scene.axis_guides
                            if renderer.view is not None and g.view_id == renderer.view.id
                        ),
                    )
                    assert_consumed_axes_geometry(renderer)
                if renderer.view is not None:
                    renderer.apply_datoviz_data_view2d(renderer.view)
                if renderer.view3d is not None:
                    renderer.apply_retained_view3d_navigation(
                        renderer.view3d,
                        layout_snapshot_id=fresh.snapshot_id,
                    )
                renderer._store_active_panel_state()
            refresh_consumed_titles(renderer, scene.panel_text_guides, fresh)
            renderer.set_authoritative_scene_layout_snapshot(fresh)
            canvas_size = live_scene.canvas_size
            assert canvas_size is not None
            renderer.canvas_size = canvas_size
            renderer.resolved_canvas = canvas_size.resolve(
                device_scale=sx,
                output_dpi=canvas_size.reference_dpi * sx,
            )
            renderer.width = renderer.resolved_canvas.framebuffer_width
            renderer.height = renderer.resolved_canvas.framebuffer_height
            from ._screen_geometry import refresh_screen_geometry

            for panel in fresh.panels:
                for visual in scene.visuals_for_panel(panel.panel_id):
                    renderer.activate_panel(panel.panel_id)
                    refresh_screen_geometry(renderer, visual)
            for nav in navigations:
                nav._panel_rect = fresh.panel(
                    nav.view.panel_id if hasattr(nav, "view") else nav.view3d.panel_id
                ).plot_rect_px
                nav.layout_snapshot_id = fresh.snapshot_id
                nav._refresh_panel_rect = False
                if hasattr(nav, "adapter"):
                    zoom_min, zoom_max = _zoom_bounds(renderer)
                    nav.adapter = View2DNavigationInputAdapter(
                        zoom_min=zoom_min,
                        zoom_max=zoom_max,
                        controller_id=nav.controller.id,
                        view2d_revision=nav.controller.current_view2d_revision,
                        layout_snapshot=fresh,
                        panel_id=nav.view.panel_id,
                    )
                if hasattr(nav, "_drag_last_px"):
                    nav._drag_last_px = nav._drag_mode = None
                nav.layout_stale = False
            renderer.live_layout_diagnostics = ()
            renderer.live_layout_stale = False
            dirty = False
        except Exception as error:
            # Exceptions must not escape ctypes callbacks, which would discard
            # them and leave an apparently usable, partly updated renderer.
            renderer.live_layout_diagnostics = (f"live_layout_refresh_failed: {error}",)
        finally:
            renderer.activate_panel(saved_panel)

    pending = False

    def queue(_event: Any) -> None:
        nonlocal pending
        pending = True
        renderer.live_layout_stale = True
        for nav in (
            *renderer.live_navigations.values(),
            *renderer.live_view3d_navigations.values(),
        ):
            nav.layout_stale = True

    def flush() -> bool:
        nonlocal pending
        if not pending or renderer._closed:
            return False
        pending = False
        # Query after native polling/render sizing, rather than borrowing a
        # callback payload or combining independently ordered resize/scale events.
        observed = renderer.dvz.dvz_view_resolved_size(renderer.live_view)
        refresh(
            SimpleNamespace(
                window_width=observed.host_logical_width,
                window_height=observed.host_logical_height,
                framebuffer_width=observed.framebuffer_width,
                framebuffer_height=observed.framebuffer_height,
                content_scale_x=observed.device_scale_x,
                content_scale_y=observed.device_scale_y,
            )
        )
        return not renderer.live_layout_stale

    renderer.live_layout_refresh = queue
    renderer.live_layout_flush = flush
