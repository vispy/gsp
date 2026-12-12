"""Pure preflight followed by bounded retained point/image writes."""

from __future__ import annotations

from typing import Any
import numpy as np
from gsp import Scene
from gsp.protocol import ImageVisual, PointVisual, ResolvedCanvas, View2D
from ._xform import refuse_projected_image_update
from .protocol_renderer import _marker_area_values, _point_colors, _render_positions


def prepare(scene: Scene, old: Scene, result: Any, canvas: ResolvedCanvas) -> list[Any]:
    previous = {v.id: v for v in old.visuals}
    plan: list[Any] = []
    for visual in scene.visuals:
        prior = previous[visual.id]
        if visual is prior:
            continue
        attachment = scene.attachment_for_visual(visual.id)
        axes = result.axes_for_panel(attachment.panel_id)
        artist: Any
        if isinstance(visual, PointVisual):
            artist = next((a for a in axes.collections if a.get_gid() == visual.id), None)
            if artist is None:
                raise ValueError(f"no retained point collection for {visual.id}")
            view = scene.primary_view_for_panel(attachment.panel_id)
            offsets, _ = _render_positions(
                axes,
                visual,
                visual.positions,
                view if isinstance(view, View2D) else None,
                {item.id: item for item in scene.transforms},
            )
            colors = _point_colors(visual, color_scales={c.id: c for c in scene.color_scales})
            sizes = _marker_area_values(axes, visual.sizes, len(visual.positions))
            before = result.resolved_canvas
            old_basis = before.framebuffer_per_canvas_px / before.output_dpi
            new_basis = canvas.framebuffer_per_canvas_px / canvas.output_dpi
            sizes = sizes * np.float32((new_basis / old_basis) ** 2)
            plan.append((visual, prior, artist, offsets, colors, sizes))
        elif isinstance(visual, ImageVisual):
            refuse_projected_image_update(scene, attachment.panel_id, visual.id)
            artist = next((a for a in axes.images if a.get_gid() == visual.id), None)
            if artist is None:
                raise ValueError(f"no retained image artist for {visual.id}")
            plan.append((visual, prior, artist))
        else:
            raise TypeError("unsupported frame visual replacement")
    return plan


def apply(plan: list[Any], counters: dict[str, int]) -> None:
    for item in plan:
        visual, prior, artist, *data = item
        if isinstance(visual, PointVisual):
            offsets, colors, sizes = data
            if visual.positions is not prior.positions:
                artist.set_offsets(offsets)
            if (
                visual.colors is not prior.colors
                or visual.color_encoding is not prior.color_encoding
            ):
                artist.set_facecolor(colors)
                artist.set_edgecolor(colors)
            if visual.sizes is not prior.sizes:
                artist.set_sizes(sizes)
            counters["point_visual_updates"] += 1
            counters["point_items_uploaded"] += len(visual.positions)
        else:
            if visual.image is not prior.image:
                artist.set_data(visual.image)
                counters["image_texels_uploaded"] += visual.image.shape[0] * visual.image.shape[1]
            if visual.extent != prior.extent:
                artist.set_extent(visual.extent)
            counters["image_visual_updates"] += 1
