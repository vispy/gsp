"""Resolve a retained rectangle by isolated Agg coverage, with pointer-space DATA inverse."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import PathPatch

from gsp._rectangle_query import RectangleFrame, check_rectangle_request
from gsp.protocol import QueryStatus, PixelOrigin


@dataclass(frozen=True, slots=True)
class ReferenceRectangleState:
    frame: RectangleFrame
    patches: tuple[PathPatch, ...]
    signature: tuple[Any, ...]


def _signature(axes, patches):
    figure = axes.figure

    def signature(p):
        path = p.get_path()
        clip = p.get_clip_box()
        if (
            p.get_clip_path() is not None
            or p.get_path_effects()
            or p.get_agg_filter()
            or not p.get_transform().is_affine
        ):
            raise ValueError("unqualified rectangle path transform or clip")
        return (
            p.get_gid(),
            p.get_visible(),
            p.get_linewidth(),
            p.get_joinstyle(),
            p.get_capstyle(),
            p.get_linestyle(),
            p.get_snap(),
            p.get_antialiased(),
            p.get_clip_on(),
            p.get_zorder(),
            p.get_alpha(),
            tuple(p.get_edgecolor()),
            tuple(p.get_facecolor()),
            p.get_hatch(),
            p.get_sketch_params(),
            path.vertices.tobytes(),
            path.codes.tobytes(),
            p.get_transform().get_matrix().tobytes(),
            tuple(clip.bounds) if clip is not None else None,
        )

    return (
        figure.dpi,
        tuple(figure.bbox.bounds),
        tuple(axes.bbox.bounds),
        axes.transData.get_matrix().tobytes(),
        tuple(id(p) for p in axes.get_children()),
        tuple(signature(p) for p in patches),
    )


def bind_rectangles(scene, result, layout):
    frame = RectangleFrame.from_scene(scene, layout)
    if frame is None:
        return None
    axes = result.axes_for_panel(frame.panel_id)
    patches = tuple(
        sorted(
            (p for p in axes.patches if type(p) is PathPatch and p.get_gid() is not None),
            key=lambda p: p.get_zorder(),
        )
    )
    if len(patches) != len(frame.operations):
        raise ValueError("incomplete rectangle paint table")
    for patch, (_, v, run) in zip(patches, frame.operations, strict=True):
        if patch.get_gid() != v.id or not np.array_equal(
            patch.get_path().vertices, v.positions[5 * run : 5 * run + 5]
        ):
            raise ValueError("rectangle paint order disagrees with source")
    return ReferenceRectangleState(frame, patches, _signature(axes, patches))


def query_rectangles(result, scene, request, capabilities, state):
    frame = None if state is None else state.frame
    layout = result.layout_snapshot
    decision = check_rectangle_request(scene, layout, frame, request, capabilities)
    if decision is not None and decision.status not in (
        QueryStatus.OUTSIDE_PANEL,
        QueryStatus.MISS,
    ):
        return decision
    axes = result.axes_for_panel(frame.panel_id)
    fig = axes.figure

    def stale():
        try:
            return fig.stale or _signature(axes, state.patches) != state.signature
        except (ValueError, TypeError, AttributeError):
            return True

    if stale():
        return frame.result(request, QueryStatus.STALE, "rectangle painter state changed")
    if decision is not None:
        return decision
    target = layout.render_target
    width, height = target.framebuffer_width_px, target.framebuffer_height_px
    x, y = (v * target.device_scale for v in request.coordinate)
    top = y if target.pixel_origin is PixelOrigin.TOP_LEFT else height - y
    # Select the half-open cell in the caller's original coordinate system.
    # The continuous inverse below retains the original, unsnapped pointer.
    col = math.floor(x)
    row = (
        math.floor(y) if target.pixel_origin is PixelOrigin.TOP_LEFT else height - 1 - math.floor(y)
    )
    if not (0 <= col < width and 0 <= row < height):
        return frame.result(request, QueryStatus.MISS)
    mask = RendererAgg(width, height, fig.dpi)
    for i in reversed(range(len(state.patches))):
        patch = state.patches[i]
        mask.clear()
        patch.draw(mask)
        if not np.asarray(mask.buffer_rgba())[row, col, 3]:
            continue
        coords = patch.get_transform().transform(patch.get_path().vertices)
        cx, cy = col + 0.5, height - row - 0.5
        distances = [
            abs(cy - a[1]) if a[1] == b[1] else abs(cx - a[0])
            for a, b in zip(coords[:-1], coords[1:], strict=True)
        ]
        data = axes.transData.inverted().transform((x, height - top))
        if stale():
            return frame.result(
                request, QueryStatus.STALE, "rectangle painter changed during selection"
            )
        return frame.hit(scene, request, i, distances.index(min(distances)), data)
    if stale():
        return frame.result(
            request, QueryStatus.STALE, "rectangle painter changed during selection"
        )
    return frame.result(request, QueryStatus.MISS)
