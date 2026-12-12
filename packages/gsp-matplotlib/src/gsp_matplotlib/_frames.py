"""Matplotlib realization of synchronous figure-frame transactions."""

from __future__ import annotations

from typing import Any
import math

from gsp import Scene
from gsp.frames import FrameCoordinator, FrameReason
from dataclasses import replace
from gsp.protocol import (
    CanvasMetricsSource,
    CanvasSize,
    ResolvedCanvas,
    ResolvedLayoutSnapshot,
    View2D,
)

from ._axes2 import update_extra_guides
from ._figure_layers import update_figure_layers
from . import _frame_data
from ._panel_state import _snapshot_for_panel
from .protocol_renderer import (
    MatplotlibProtocolRenderResult,
    _configure_matplotlib_canvas,
    _place_axes_at_consumed_plot_rect,
)


def resolve_canvas(size: CanvasSize) -> ResolvedCanvas:
    scale = size.requested_device_scale or 1.0
    result = size.resolve(
        output_dpi=size.reference_dpi * scale,
        device_scale=scale,
        metrics_source=CanvasMetricsSource.EXPLICIT,
    )
    if (
        result.canvas_width_px != result.host_logical_width
        or result.canvas_height_px != result.host_logical_height
    ):
        raise ValueError("frame updates require canvas pixels matching host logical pixels")
    return result


def install(session: Any, scene: Scene, result: MatplotlibProtocolRenderResult) -> FrameCoordinator:
    style_basis = (
        result.resolved_canvas.framebuffer_per_canvas_px / result.resolved_canvas.output_dpi
    )

    initial = result.resolved_canvas

    def resolve(size: CanvasSize) -> ResolvedCanvas:
        canvas = resolve_canvas(size)
        rounding = 0.5 / min(initial.canvas_width_px, initial.canvas_height_px) + 0.5 / min(
            canvas.canvas_width_px, canvas.canvas_height_px
        )
        if not math.isclose(
            canvas.framebuffer_per_canvas_px / canvas.output_dpi, style_basis, rel_tol=rounding
        ):
            raise ValueError(
                "frame updates cannot change the retained pixel-style basis; render a new scene"
            )
        return canvas

    def current() -> tuple[Scene, int, ResolvedLayoutSnapshot]:
        accepted, _ = session._scene_results[scene.id]
        return accepted, session._scene_revisions[scene.id], result.layout_snapshot

    prepared: list[Any] = []

    def preflight(updated: Scene) -> None:
        nonlocal prepared
        prepared = []
        assert updated.canvas_size is not None
        prepared = _frame_data.prepare(updated, current()[0], result, resolve(updated.canvas_size))

    def apply(updated: Scene, resolved: ResolvedCanvas, layout: ResolvedLayoutSnapshot) -> None:
        actual = _configure_matplotlib_canvas(
            result.figure,
            canvas_size=updated.canvas_size,
            output_dpi=resolved.output_dpi,
            device_scale=resolved.device_scale_x,
        )
        if actual != resolved:
            raise RuntimeError("Matplotlib frame resolved inconsistent canvas metrics")
        try:
            _frame_data.apply(prepared, coordinator.traffic)
        finally:
            prepared.clear()
        for panel in layout.panels:
            axes = result.axes_for_panel(panel.panel_id)
            _place_axes_at_consumed_plot_rect(
                result.figure, axes, _snapshot_for_panel(layout, panel.panel_id)
            )
            view = updated.primary_view_for_panel(panel.panel_id)
            if isinstance(view, View2D):
                axes.set_xlim(view.x_range, emit=False)
                axes.set_ylim(view.y_range, emit=False)
                update_extra_guides(axes, view)  # ARCH-AXES-2: twins follow (F6)
        update_figure_layers(updated, result)
        coordinator.traffic["layer_uploads"] += len(updated.figure_layers)
        object.__setattr__(result, "resolved_canvas", resolved)
        object.__setattr__(result, "layout_snapshot", layout)
        object.__setattr__(result, "layout_was_consumed", True)
        object.__setattr__(
            result,
            "panel_view_snapshot_ids",
            tuple(
                (panel.panel_id, f"view:{layout.snapshot_id}:{panel.panel_id}")
                for panel in layout.panels
            ),
        )

    def accept(updated: Scene) -> int:
        session._scene_results[scene.id] = (updated, result)
        session._scene_revisions[scene.id] += 1
        for binding in session._view2d_bindings.values():
            if binding.result is result:
                binding.scene = updated
                binding.view = next(v for v in updated.views2d if v.id == binding.view.id)
                binding.revision_index += 1
                binding.view2d_revision = f"view-rev:frame:{session._scene_revisions[scene.id]}"
                binding.view_snapshot_id = (
                    f"view:{result.layout_snapshot_id}:{binding.view.panel_id}"
                )
                binding.layout_stale = False
                binding._canvas_size = tuple(result.figure.canvas.get_width_height())
                binding._device_scale = float(
                    getattr(result.figure.canvas, "device_pixel_ratio", 1.0)
                )
        return int(session._scene_revisions[scene.id])

    def hold() -> None:
        session._held_layer_scenes.add(scene.id)

    def cleanup() -> None:
        if result.frame_resize_callback_id is not None:
            result.figure.canvas.mpl_disconnect(result.frame_resize_callback_id)
            object.__setattr__(result, "frame_resize_callback_id", None)
        for axes, binding in tuple(session._view2d_bindings.items()):
            if binding.result is result:
                binding.close()
                del session._view2d_bindings[axes]

    coordinator = FrameCoordinator(
        current=current,
        resolve=resolve,
        apply=apply,
        accept=accept,
        hold=hold,
        pause=lambda: None,
        resume=lambda: None,
        cleanup=cleanup,
        data_updates=True,
        preflight=preflight,
    )
    draw = result.figure.canvas.draw

    def guarded_draw(*args: Any, **kwargs: Any) -> Any:
        if coordinator.can_draw:
            return draw(*args, **kwargs)
        return None

    setattr(result.figure.canvas, "draw", guarded_draw)
    return coordinator


def install_input(session: Any, scene: Scene, result: MatplotlibProtocolRenderResult) -> None:
    from ._live_view2d import _MatplotlibLiveView2DBinding

    coordinator = session._frame_coordinators[scene.id]

    def propose(view: View2D) -> bool:
        if not coordinator.can_draw:
            return False
        accepted, _ = session._scene_results[scene.id]
        try:
            receipt = session.refresh_frame(
                expected_revision=session._scene_revisions[scene.id],
                source_generation=coordinator.source_generation,
                views2d=tuple(view if v.id == view.id else v for v in accepted.views2d),
                scene_id=scene.id,
                reason=FrameReason.NAVIGATION,
            )
            return receipt is not None
        except Exception:
            session._diagnostics.append("frame_preparation_failed")
            return False

    def resize() -> None:
        if not coordinator.can_draw:
            return
        canvas = result.figure.canvas
        width, height = canvas.get_width_height()
        physical = canvas.get_width_height(physical=True)
        old = result.resolved_canvas
        if physical == (old.framebuffer_width, old.framebuffer_height) and (width, height) == (
            old.host_logical_width,
            old.host_logical_height,
        ):
            return
        scale = float(getattr(canvas, "device_pixel_ratio", 1.0))
        size = replace(
            CanvasSize.host_logical_px(width, height),
            requested_device_scale=scale,
            reference_dpi=old.requested_size.reference_dpi,
        )
        try:
            receipt = session.refresh_frame(
                scene_id=scene.id,
                expected_revision=session._scene_revisions[scene.id],
                source_generation=coordinator.source_generation,
                canvas_size=size,
                reason=FrameReason.RESIZE,
            )
            if receipt is None:
                coordinator.invalidate()
            else:
                canvas.draw_idle()
        except Exception:
            if coordinator.can_draw:
                coordinator.invalidate()
            session._diagnostics.append("frame_resize_failed")

    if result.frame_resize_callback_id is None:
        object.__setattr__(
            result,
            "frame_resize_callback_id",
            result.figure.canvas.mpl_connect("resize_event", lambda event: resize()),
        )
    for view in scene.views2d:
        axes = result.axes_for_panel(view.panel_id)
        if axes in session._view2d_bindings:
            continue
        binding = _MatplotlibLiveView2DBinding(result=result, scene=scene, view=view, axes=axes)
        binding.frame_propose = propose
        binding.frame_resize = resize
        session._view2d_bindings[axes] = binding
    # A GUI backend may already have applied the monitor scale before the
    # subscription existed. Prepare the observed target before returning it.
    resize()
