"""Explicit layout-provider refresh for consumed live Matplotlib canvases."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from gsp import Scene
from gsp.protocol import CanvasSize, RenderTarget, ResolvedLayoutSnapshot

from ._panel_state import (
    _snapshot_for_panel,
    _validate_consumed_layout_scene,
    _assert_consumed_axis_fit,
)
from .protocol_renderer import (
    _assert_consumed_plot_rect_unchanged,
    _place_axes_at_consumed_plot_rect,
    _place_consumed_title_artists,
)


def install_live_layout_provider(
    session: Any,
    result: Any,
    scene: Scene,
    provider: Callable[[Scene], ResolvedLayoutSnapshot],
) -> None:
    """Refresh all panels as one transaction, preserving canonical views."""
    if not result.layout_was_consumed:
        raise ValueError("layout_provider requires a consumed layout_snapshot")
    if not callable(provider):
        raise TypeError("layout_provider must be callable")
    bindings = tuple(
        b
        for b in (*session._view2d_bindings.values(), *session._view3d_bindings.values())
        if b.result is result
    )
    busy = False
    last_metrics = None

    def refresh() -> None:
        nonlocal busy, last_metrics
        if busy:
            return
        canvas = result.figure.canvas
        width, height = canvas.get_width_height()
        scale = float(getattr(canvas, "device_pixel_ratio", 1.0))
        metrics = (width, height, scale)
        if metrics == last_metrics:
            for binding in bindings:
                binding.layout_stale = False
            return
        for binding in bindings:
            binding.layout_stale = True
            binding._drag = None
        old = result.layout_snapshot
        dpi = (old.render_target.dpi or 96.0) / old.render_target.device_scale
        target = RenderTarget(
            width,
            height,
            device_scale=scale,
            dpi=dpi * scale,
            pixel_origin=old.render_target.pixel_origin,
            query_coordinate_space=old.render_target.query_coordinate_space,
        )
        current = {b.view.id: b.view for b in bindings}
        live_scene = replace(
            scene,
            canvas_size=replace(
                CanvasSize.host_logical_px(width, height),
                reference_dpi=dpi,
                requested_device_scale=scale,
            ),
            views2d=tuple(current.get(v.id, v) for v in scene.views2d),
            views3d=tuple(current.get(v.id, v) for v in scene.views3d),
        )
        old_projection = (
            result.panel_view3d_projection_snapshots,
            result.view3d_projection_snapshot,
            result.panel_view_snapshot_ids,
            result.view_snapshot_id,
        )
        busy = True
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
                one = _snapshot_for_panel(fresh, panel.panel_id)
                axes = result.axes_for_panel(panel.panel_id)
                _place_axes_at_consumed_plot_rect(result.figure, axes, one)
                _place_consumed_title_artists(
                    result.figure,
                    axes,
                    tuple(g for g in scene.panel_text_guides if g.panel_id == panel.panel_id),
                    one,
                )
            # Layout acceptance and camera projection/query identities share the
            # same immutable snapshot. The binding update preserves the camera.
            object.__setattr__(result, "layout_snapshot", fresh)
            for binding in bindings:
                if hasattr(binding, "_accept"):
                    binding._accept(binding.view)
            result.figure.canvas.draw()
            for panel in fresh.panels:
                _assert_consumed_plot_rect_unchanged(
                    result.axes_for_panel(panel.panel_id),
                    _snapshot_for_panel(fresh, panel.panel_id),
                )
            _assert_consumed_axis_fit(result, live_scene, fresh)
            for binding in bindings:
                binding.layout_stale = False
            last_metrics = metrics
        except Exception as error:
            object.__setattr__(result, "layout_snapshot", old)
            for name, value in zip(
                (
                    "panel_view3d_projection_snapshots",
                    "view3d_projection_snapshot",
                    "panel_view_snapshot_ids",
                    "view_snapshot_id",
                ),
                old_projection,
                strict=True,
            ):
                object.__setattr__(result, name, value)
            last_metrics = None
            for binding in bindings:
                binding.layout_stale = True
            session._diagnostics.append(f"live_layout_refresh_failed: {error}")
        finally:
            busy = False

    for binding in bindings:
        binding.layout_refresh = refresh
