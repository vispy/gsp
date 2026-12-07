"""Public native operations for full-target RGBA decoration layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from gsp.protocol import FigureImageLayer, FigureLayerPhase
from gsp.protocol.figure_layers import ordered_figure_layers

from ._state import DatovizV04Unsupported

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def figure_layers_ready(dvz: Any) -> bool:
    calls = (
        "dvz_panel_full",
        "dvz_panel_clear_background",
        "dvz_image",
        "dvz_visual_set_data",
        "dvz_visual_set_field",
        "dvz_visual_set_depth_test",
        "dvz_visual_set_alpha_mode",
        "dvz_visual_attach_desc",
        "dvz_panel_add_visual",
        "dvz_sampled_field_desc",
        "dvz_sampled_field",
        "dvz_field_data_view",
        "dvz_sampled_field_set_data",
        "dvz_view_set_render_enabled",
    )
    return all(callable(getattr(dvz, name, None)) for name in calls) and all(
        hasattr(dvz, name) for name in ("DVZ_VISUAL_COORD_VIEW", "DVZ_ALPHA_BLENDED")
    )


def frame_updates_ready(dvz: Any) -> bool:
    return figure_layers_ready(dvz) and all(
        callable(getattr(dvz, name, None))
        for name in (
            "dvz_view_resize_scaled",
            "dvz_panel_set_desc",
            "dvz_panel_desc",
            "dvz_sampled_field_destroy",
            "dvz_view_render_once",
            "dvz_view_capture_rgba",
            "dvz_view_request_frame",
            "dvz_view_resolved_size",
        )
    )


def add_phase(renderer: DatovizV04ProtocolRenderer, phase: FigureLayerPhase) -> None:
    from .native_api import _is_null_handle, _require_datoviz_success, _set_visual_field

    d = renderer.dvz
    for layer in ordered_figure_layers(renderer.figure_layers, phase):
        panel = d.dvz_panel_full(renderer.figure)
        if _is_null_handle(panel):
            raise DatovizV04Unsupported("figure layer panel allocation failed")
        _require_datoviz_success(
            d.dvz_panel_clear_background(panel), "figure layer panel clear failed"
        )
        visual = d.dvz_image(renderer.scene, 0)
        if _is_null_handle(visual):
            raise DatovizV04Unsupported("figure layer image allocation failed")
        _require_datoviz_success(
            d.dvz_visual_set_depth_test(visual, False), "figure layer depth failed"
        )
        _require_datoviz_success(
            d.dvz_visual_set_alpha_mode(visual, d.DVZ_ALPHA_BLENDED), "figure layer blending failed"
        )
        for name, value in (
            ("position_px", [[0, 0, 0]]),
            (
                "extent_px",
                [
                    [
                        renderer.resolved_canvas.canvas_width_px,
                        renderer.resolved_canvas.canvas_height_px,
                    ]
                ],
            ),
            ("anchor", [[-1, -1]]),
        ):
            _require_datoviz_success(
                d.dvz_visual_set_data(visual, name, np.array(value, dtype=np.float32)),
                "figure layer geometry failed",
            )
        height, width = layer.image.shape[:2]
        field = renderer._create_rgba8_sampled_field(layer.image, width, height)
        if not _set_visual_field(d, visual, "field", field):
            raise DatovizV04Unsupported("figure layer field binding failed")
        attachment = d.dvz_visual_attach_desc()
        attachment.coord_space = d.DVZ_VISUAL_COORD_VIEW
        _require_datoviz_success(
            d.dvz_panel_add_visual(panel, visual, attachment), "figure layer attachment failed"
        )
        renderer.figure_layer_handles[layer.id] = (field, visual)


def update_layers(
    renderer: DatovizV04ProtocolRenderer, layers: tuple[FigureImageLayer, ...]
) -> None:
    """Suspend rendering; a partial native failure remains held until close."""
    from .native_api import _require_datoviz_success, _set_data_view_payload

    d = renderer.dvz
    if renderer.figure_layers_held:
        raise RuntimeError("figure layer renderer is held after failure; close it")
    try:
        if renderer.offscreen_view is not None:
            _require_datoviz_success(
                d.dvz_view_set_render_enabled(renderer.offscreen_view, False),
                "figure layer render suspension failed",
            )
        for layer in layers:
            view = d.dvz_field_data_view()
            _set_data_view_payload(view, layer.image)
            view.bytes_per_row = layer.image.shape[1] * 4
            view.rows_per_image = layer.image.shape[0]
            _require_datoviz_success(
                d.dvz_sampled_field_set_data(renderer.figure_layer_handles[layer.id][0], view),
                "figure layer upload failed",
            )
        if renderer.offscreen_view is not None:
            _require_datoviz_success(
                d.dvz_view_set_render_enabled(renderer.offscreen_view, True),
                "figure layer render resume failed",
            )
    except BaseException:
        renderer.figure_layers_held = True
        raise
    renderer.figure_layers = layers
