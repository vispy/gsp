"""ARCH-POLAR-1 P6 in the Matplotlib reference: PolarAxisGuide on a projected polar view.

The reference keeps the X4 Cartesian axes (axis off, tight projected box, no Matplotlib polar
axes) and draws the guide itself from the core float64 layout reference
(``gsp.protocol.polar_guides``), so the result follows the native ``DvzPolarAxes`` rules rather
than Matplotlib's ``PolarAxes`` square sector padding:

1. ``reserve_polar_guide`` runs the measured-label reserve solver on the guide-fitted axes box
   and shrinks it by the reserve bands, before the fixed-aspect fit;
2. after the fit, ``draw_polar_guide`` lays out ticks and labels on the final plot box and draws
   rays and rings (below the data, z -10) and the spine (above, z 999) as DATA-interpolated
   lines through the projection, plus the angle and radius labels;
3. ``lift_titles_above_polar_guide`` keeps the panel titles their pad above the guide's top
   overflow, as Matplotlib's ``PolarAxes`` keeps its title above the top angle label.

Defaults are Matplotlib's polar defaults (10 pt labels, 3.5 pt pad, 0.8 pt black spine, 0.8 pt
``#b0b0b0`` grid, no tick marks). Labels are measured with Matplotlib's text engine. Positions
stay in DATA units; producer arrays and records are never modified.
"""

from __future__ import annotations

from typing import Any

import matplotlib
import matplotlib.lines
import matplotlib.text
import matplotlib.transforms
import numpy as np
from gsp.protocol import (
    AxisDimension,
    LogicalPixelRect,
    PolarAxisGuide,
    PolarGuideLayout,
    PolarGuideMetrics,
    RenderTarget,
    View2D,
    polar_guide_layout,
    polar_overflow_reserve,
    resolve_polar_guide_layout,
)

from ._xform import ProjectionTransform
from .guides import _px_to_points, matplotlib_dashes, unscaled_dashes

GRID_ZORDER = -10.0
SPINE_ZORDER = 999.0
LABEL_ZORDER = 1000.0
GUIDE_GID = "gsp-polar-guide"


def _px_per_point(axes: Any) -> float:
    return 1.0 / _px_to_points(axes, 1.0)


def _metrics(axes: Any, guide: PolarAxisGuide) -> PolarGuideMetrics:
    rc = matplotlib.rcParams
    style = guide.style
    per_pt = _px_per_point(axes)
    font = style.tick_label_font_size_px
    if font is None:
        font = float(matplotlib.font_manager.FontProperties(size=rc["xtick.labelsize"]).get_size())
        font *= per_pt
    gap = style.tick_label_padding_px
    if gap is None:
        gap = float(rc["xtick.major.pad"]) * per_pt
    spine = style.spine_width_px
    if spine is None:
        spine = float(rc["axes.linewidth"]) * per_pt
    return PolarGuideMetrics(font_size_px=font, tick_gap_px=gap, spine_width_px=spine)


def _canvas_scale(axes: Any, target: RenderTarget) -> tuple[float, float]:
    figure = axes.figure
    return (
        float(figure.bbox.width) / target.logical_width_px,
        float(figure.bbox.height) / target.logical_height_px,
    )


def _measure(axes: Any, metrics: PolarGuideMetrics, target: RenderTarget) -> Any:
    figure = axes.figure
    renderer = figure.canvas.get_renderer()
    sx, sy = _canvas_scale(axes, target)
    probe = matplotlib.text.Text(0.0, 0.0, "", fontsize=_px_to_points(axes, metrics.font_size_px))
    probe.set_figure(figure)
    cache: dict[str, tuple[float, float]] = {}

    def measure(text: str) -> tuple[float, float]:
        if text not in cache:
            probe.set_text(text)
            extent = probe.get_window_extent(renderer)
            cache[text] = (float(extent.width) / sx, float(extent.height) / sy)
        return cache[text]

    return measure


def _axes_rect(axes: Any, target: RenderTarget, *, original: bool) -> LogicalPixelRect:
    pos = axes.get_position(original=original)
    width, height = target.logical_width_px, target.logical_height_px
    return LogicalPixelRect(
        float(pos.x0) * width,
        (1.0 - float(pos.y1)) * height,
        float(pos.width) * width,
        float(pos.height) * height,
    )


def active_plot_rect(axes: Any, target: RenderTarget) -> LogicalPixelRect:
    """The drawn plot box in float logical px (the layout snapshot stores rounded pixels)."""
    return _axes_rect(axes, target, original=False)


def reserve_polar_guide(
    axes: Any, view: View2D, guide: PolarAxisGuide, target: RenderTarget
) -> tuple[float, float, float, float]:
    """Shrink the axes box by the measured-label reserve bands; return the bands (px)."""
    metrics = _metrics(axes, guide)
    available = _axes_rect(axes, target, original=True)
    _, _, reserve = resolve_polar_guide_layout(
        view, guide, available, _measure(axes, metrics, target), metrics
    )
    left, top, right, bottom = reserve
    width, height = target.logical_width_px, target.logical_height_px
    inner_w = max(available.width - left - right, 1.0)
    inner_h = max(available.height - top - bottom, 1.0)
    axes.set_position(
        (
            (available.x + left) / width,
            1.0 - (available.y + top + inner_h) / height,
            inner_w / width,
            inner_h / height,
        ),
        which="both",
    )
    return reserve


def draw_polar_guide(
    axes: Any, view: View2D, guide: PolarAxisGuide, target: RenderTarget
) -> PolarGuideLayout:
    """Lay the guide out on the final plot box and draw grid, spine and labels."""
    metrics = _metrics(axes, guide)
    plot = _axes_rect(axes, target, original=False)
    layout = polar_guide_layout(view, guide, plot, _measure(axes, metrics, target), metrics)
    rc = matplotlib.rcParams
    style = guide.style
    transform = ProjectionTransform(view, data=True) + axes.transData
    grid_kwargs: dict[str, Any] = dict(
        color=style.grid_rgba if style.grid_rgba is not None else rc["grid.color"],
        linewidth=(
            _px_to_points(axes, style.grid_width_px)
            if style.grid_width_px is not None
            else rc["grid.linewidth"]
        ),
        zorder=GRID_ZORDER,
    )
    with unscaled_dashes():
        for line in (*layout.rays, *layout.rings):
            artist = _line(axes, line, transform, **grid_kwargs)
            if style.grid_dash is not None:
                artist.set_linestyle(matplotlib_dashes(axes, style.grid_dash))
                artist.set_dash_capstyle("butt")
    spine_kwargs: dict[str, Any] = dict(
        color=style.spine_rgba if style.spine_rgba is not None else rc["axes.edgecolor"],
        linewidth=_px_to_points(axes, metrics.spine_width_px),
        zorder=SPINE_ZORDER,
    )
    for line in layout.spine:
        _line(axes, line, transform, **spine_kwargs)
    _draw_labels(axes, layout, metrics, target)
    return layout


def lift_titles_above_polar_guide(axes: Any, layout: PolarGuideLayout) -> float:
    """Raise the panel titles by the guide's top overflow; return it (logical px).

    Matplotlib places a title its pad above the axes box. The guide labels sit outside that
    box, in the reserve band, so the pad is measured from the top of the measured labels
    instead. The offset is rebuilt from Matplotlib's own title transform, so repeating the
    call does not stack it.
    """
    overflow = polar_overflow_reserve(layout)[1]
    lift = matplotlib.transforms.ScaledTranslation(
        0.0, _px_to_points(axes, overflow) / 72.0, axes.figure.dpi_scale_trans
    )
    for title in (axes.title, axes._left_title, axes._right_title):
        title.set_transform(axes.transAxes + axes.titleOffsetTrans + lift)
    return overflow


def _line(axes: Any, data: np.ndarray, transform: Any, **kwargs: Any) -> Any:
    artist = matplotlib.lines.Line2D(
        np.array(data[:, 0], dtype=np.float64),
        np.array(data[:, 1], dtype=np.float64),
        transform=transform,
        clip_on=False,
        solid_capstyle="butt",
        **kwargs,
    )
    artist.set_gid(GUIDE_GID)
    axes.add_line(artist)
    return artist


def _draw_labels(
    axes: Any, layout: PolarGuideLayout, metrics: PolarGuideMetrics, target: RenderTarget
) -> None:
    rc = matplotlib.rcParams
    width, height = target.logical_width_px, target.logical_height_px
    size = _px_to_points(axes, metrics.font_size_px)
    for label in layout.labels:
        color = rc["xtick.color"] if label.dimension is AxisDimension.X else rc["ytick.color"]
        text = axes.text(
            label.center[0] / width,
            1.0 - label.center[1] / height,
            label.text,
            transform=axes.figure.transFigure,
            ha="center",
            va="center",
            fontsize=size,
            color=color,
            clip_on=False,
            zorder=LABEL_ZORDER,
        )
        text.set_gid(GUIDE_GID)


__all__ = [
    "GRID_ZORDER",
    "active_plot_rect",
    "GUIDE_GID",
    "SPINE_ZORDER",
    "draw_polar_guide",
    "lift_titles_above_polar_guide",
    "reserve_polar_guide",
]
