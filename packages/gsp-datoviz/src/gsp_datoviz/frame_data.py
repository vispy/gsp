"""Preflight native payloads before any coherent-frame mutation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
import numpy as np
from gsp import Scene
from gsp.protocol import (
    ImageVisual,
    MarkerVisual,
    PointVisual,
    PathVisual,
    PrimitiveVisual,
    ResolvedCanvas,
    View2D,
)
from . import path_lines
from ._analytic_marker import prepare_analytic_update
from ._distance_marker import prepare_distance_update
from .colors import _marker_fill_colors, _point_colors, _primitive_colors
from .geometry import (
    _adapt_visual_positions,
    _diameters_from_pixel_diameters,
    _image_positions,
    _positions_3d,
)
from .native_api import (
    _alpha_mode_value,
    _require_datoviz_success,
    _set_data_view_payload,
    _set_visual_data,
    _expand_path_colors,
    _expand_path_widths,
)
from ._state import DVZ_ALPHA_BLENDED, _ScalarVisualData
from gsp.protocol import ScalarColorSlot, VisualFamily
from gsp.protocol.color_mapping import resolve_color_scale


def prepare(scene: Scene, old: Scene, renderer: Any, canvas: ResolvedCanvas) -> list[Any]:
    if getattr(renderer, "calendar_plans", {}):
        raise ValueError("calendar geometry requires complete scene replacement")
    previous = {v.id: v for v in old.visuals}
    plan: list[Any] = []
    for visual in scene.visuals:
        prior = previous[visual.id]
        if visual is prior:
            continue
        if (
            getattr(visual, "coordinate_mapping", None) is not None
            or getattr(prior, "coordinate_mapping", None) is not None
        ):
            raise ValueError("mixed coordinates require full scene replacement")
        if (
            getattr(visual, "infinite_line", None) is not None
            or getattr(prior, "infinite_line", None) is not None
        ):
            raise ValueError("infinite lines require full scene replacement")
        attachment = scene.attachment_for_visual(visual.id)
        native = renderer.visuals.get(visual.id)
        if native is None:
            raise ValueError(f"no retained native visual for {visual.id}")
        attrs: list[tuple[str, Any]] = []
        alpha: bool | None
        payload: Any
        if isinstance(visual, PointVisual):
            assert isinstance(prior, PointVisual)
            if visual.positions is not prior.positions:
                view = scene.primary_view_for_panel(attachment.panel_id)
                positions = _positions_3d(
                    _adapt_visual_positions(
                        visual.id,
                        visual.positions,
                        visual.transform,
                        visual.coordinate_space,
                        view if isinstance(view, View2D) else None,
                        renderer.transform_resources,
                        cpu_map_data_to_view=renderer._cpu_map_data_visuals_to_view,
                    )
                )
                attrs.append(("position", positions))
            alpha = None
            if (
                visual.colors is not prior.colors
                or visual.color_encoding is not prior.color_encoding
            ):
                colors = _point_colors(visual, color_scales=renderer.color_scales)
                attrs.append(("color", colors))
                alpha = bool(np.any(colors[:, 3] < 255))
            if visual.sizes is not prior.sizes:
                scale = 0.5 * (canvas.canvas_to_host_scale_x + canvas.canvas_to_host_scale_y)
                diameters = _diameters_from_pixel_diameters(visual.sizes, len(visual.positions))
                attrs.append(("diameter_px", np.ascontiguousarray(diameters * np.float32(scale))))
            payload = None
        elif isinstance(visual, PathVisual):
            assert isinstance(prior, PathVisual)
            view = scene.primary_view_for_panel(attachment.panel_id)
            view2d = view if isinstance(view, View2D) else None
            path_positions = None
            if visual.positions is not prior.positions:
                path_positions = _positions_3d(
                    _adapt_visual_positions(
                        visual.id,
                        visual.positions,
                        visual.transform,
                        visual.coordinate_space,
                        view2d,
                        renderer.transform_resources,
                        cpu_map_data_to_view=renderer._cpu_map_data_visuals_to_view,
                    )
                )
                attrs.append(("position", path_positions))
            colors = _expand_path_colors(visual, renderer.color_scales)
            if (
                visual.colors is not prior.colors
                or visual.color_encoding is not prior.color_encoding
            ):
                attrs.append(("color", colors))
            if visual.widths is not prior.widths:
                attrs.append(
                    (
                        "stroke_width_px",
                        renderer._scale_canvas_px_array(_expand_path_widths(visual)),
                    )
                )
            alpha = bool(np.any(colors[:, 3] < 255))
            # Paths have no field upload; the payload slot carries the line decision.
            payload = path_lines.decide_update(renderer, visual, path_positions, view2d)
        elif isinstance(visual, PrimitiveVisual):
            assert isinstance(prior, PrimitiveVisual)
            if visual.positions.shape[1] != 2:
                raise ValueError("retained primitive updates require 2D positions")
            if visual.positions is not prior.positions:
                view = scene.primary_view_for_panel(attachment.panel_id)
                attrs.append(
                    (
                        "position",
                        _positions_3d(
                            _adapt_visual_positions(
                                visual.id,
                                visual.positions,
                                visual.transform,
                                visual.coordinate_space,
                                view if isinstance(view, View2D) else None,
                                renderer.transform_resources,
                                cpu_map_data_to_view=renderer._cpu_map_data_visuals_to_view,
                            )
                        ),
                    )
                )
            colors = _primitive_colors(visual, renderer.color_scales)
            if (
                visual.colors is not prior.colors
                or visual.color_encoding is not prior.color_encoding
            ):
                attrs.append(("color", colors))
            alpha = bool(np.any(colors[:, 3] < 255))
            payload = None
        elif isinstance(visual, MarkerVisual) and visual.symbol is not None:
            assert isinstance(prior, MarkerVisual)
            # The payload slot carries the native update that follows the attribute uploads.
            if visual.symbol.kind == "path":
                view = scene.primary_view_for_panel(attachment.panel_id)
                attrs, alpha, payload = prepare_distance_update(
                    renderer, visual, prior, native, view if isinstance(view, View2D) else None
                )
            else:
                payload = prepare_analytic_update(renderer, visual, native)
                alpha = None  # The native batch owns its blending.
        elif isinstance(visual, MarkerVisual):
            assert isinstance(prior, MarkerVisual)
            if visual.positions is not prior.positions:
                view = scene.primary_view_for_panel(attachment.panel_id)
                attrs.append(
                    (
                        "position",
                        _positions_3d(
                            _adapt_visual_positions(
                                visual.id,
                                visual.positions,
                                visual.transform,
                                visual.coordinate_space,
                                view if isinstance(view, View2D) else None,
                                renderer.transform_resources,
                                cpu_map_data_to_view=renderer._cpu_map_data_visuals_to_view,
                            )
                        ),
                    )
                )
            colors = _marker_fill_colors(visual, color_scales=renderer.color_scales)
            if visual.angle is not prior.angle:
                attrs.append(("angle", np.ascontiguousarray(visual.angle_values())))
            if visual.fill_colors is not prior.fill_colors:
                attrs.append(("color", colors))
            if visual.sizes is not prior.sizes:
                attrs.append(
                    (
                        "diameter_px",
                        renderer._scale_canvas_px_array(
                            _diameters_from_pixel_diameters(visual.sizes, len(visual.positions))
                        ),
                    )
                )
            alpha = bool(np.any(colors[:, 3] < 255))
            payload = None
        elif isinstance(visual, ImageVisual):
            assert isinstance(prior, ImageVisual)
            if visual.id not in renderer.sampled_fields:
                raise ValueError(f"no retained sampled field for {visual.id}")
            if visual.extent != prior.extent:
                attrs.append(("position", _image_positions(visual.extent)))
            alpha = bool(np.any(visual.image[..., 3] < 255))
            payload = None
            if visual.image is not prior.image:
                payload = renderer.dvz.dvz_field_data_view()
                _set_data_view_payload(payload, np.asarray(visual.image, dtype=np.uint8))
                payload.bytes_per_row = visual.image.shape[1] * 4
                payload.rows_per_image = visual.image.shape[0]
        else:
            raise TypeError("unsupported frame visual replacement")
        if not callable(getattr(renderer.dvz, "dvz_visual_set_alpha_mode", None)):
            raise ValueError("frame data updates require an alpha-mode setter")
        plan.append((visual, attachment.panel_id, native, attrs, alpha, payload))
    return plan


def apply(plan: list[Any], renderer: Any, counters: dict[str, int]) -> None:
    d = renderer.dvz
    active = renderer.panel_id
    try:
        for visual, panel, native, attrs, alpha, payload in plan:
            renderer.activate_panel(panel)
            serial = None
            if isinstance(visual, PathVisual) and attrs:
                previous = renderer.path_decisions[visual.id]
                serial = path_lines.emitted_serial(d, renderer.panel, native)
                if serial is None:
                    serial = previous.stale_serial
                if previous.native_mode != "stroked":
                    path_lines.reset_mode(d, native)
            many = getattr(d, "dvz_visual_set_data_many", None)
            if attrs and callable(many):
                _require_datoviz_success(many(native, attrs), "frame attribute update failed")
            else:
                for name, array in attrs:
                    _set_visual_data(d, native, name, array)
            if alpha is not None:
                _require_datoviz_success(
                    d.dvz_visual_set_alpha_mode(
                        native,
                        _alpha_mode_value(
                            d,
                            "DVZ_ALPHA_BLENDED" if alpha else "DVZ_ALPHA_OPAQUE",
                            DVZ_ALPHA_BLENDED if alpha else 0,
                        ),
                    ),
                    "frame alpha update failed",
                )
            if isinstance(visual, PointVisual):
                for upload in renderer.retained_view2d_position_uploads:
                    if upload.visual_id == visual.id:
                        upload.positions = visual.positions
                        break
                if visual.color_encoding is not None:
                    encoding = visual.color_encoding
                    renderer.scalar_visuals[visual.id] = _ScalarVisualData(
                        visual_id=visual.id,
                        visual_family=VisualFamily.POINT,
                        item_kind="point",
                        color_slot=ScalarColorSlot.COLOR,
                        values=np.asarray(encoding.values, dtype=np.float64),
                        color_scale=resolve_color_scale(
                            renderer.color_scales, encoding.color_scale_id
                        ),
                        alpha=float(encoding.alpha),
                    )
                counters["point_visual_updates"] += 1
                counters["point_items_uploaded"] += len(visual.positions)
            elif isinstance(visual, PathVisual):
                if attrs:
                    renderer.path_decisions[visual.id] = replace(
                        path_lines.request_mode(d, native, payload), stale_serial=serial
                    )
                for upload in renderer.retained_view2d_position_uploads:
                    if upload.visual_id == visual.id:
                        upload.positions = visual.positions
                        break
                counters["path_visual_updates"] += 1
                counters["path_vertices_uploaded"] += len(visual.positions)
            elif isinstance(visual, PrimitiveVisual):
                for upload in renderer.retained_view2d_position_uploads:
                    if upload.visual_id == visual.id:
                        upload.positions = visual.positions
                        break
                counters["primitive_visual_updates"] += 1
                counters["primitive_vertices_uploaded"] += len(visual.positions)
            elif isinstance(visual, MarkerVisual):
                if payload is not None:
                    payload()
                for upload in renderer.retained_view2d_position_uploads:
                    if upload.visual_id == visual.id:
                        upload.positions = visual.positions
                        break
                counters["marker_visual_updates"] += 1
                counters["marker_items_uploaded"] += len(visual.positions)
            else:
                if payload is not None:
                    _require_datoviz_success(
                        d.dvz_sampled_field_set_data(renderer.sampled_fields[visual.id], payload),
                        "frame image upload failed",
                    )
                    counters["image_texels_uploaded"] += (
                        visual.image.shape[0] * visual.image.shape[1]
                    )
                counters["image_visual_updates"] += 1
    finally:
        renderer.activate_panel(active)
