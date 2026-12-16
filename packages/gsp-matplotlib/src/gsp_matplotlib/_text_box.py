"""Reference rendering of ``TextVisual`` boxes and arrows."""

from __future__ import annotations

from gsp.protocol import FontRole, TextVisual
from gsp.protocol.text_box import decoration_strokes
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import text_to_path
from matplotlib.transforms import Affine2D, Transform
import numpy as np
import numpy.typing as npt

from .guides import _px_to_points

_FAMILIES = {FontRole.SANS: "sans-serif", FontRole.SERIF: "serif", FontRole.MONOSPACE: "monospace"}


def text_widths_px(visual: TextVisual) -> list[float]:
    """Unhinted advance width of every plain item, in canvas pixels."""
    family = _FAMILIES.get(visual.font_role)
    return [
        float(
            text_to_path.get_text_width_height_descent(
                text, FontProperties(family=family, size=float(size)), False
            )[0]
        )
        for text, size in zip(visual.texts, visual.font_size_values(), strict=True)
    ]


def render_text_decoration(
    axes: Axes,
    visual: TextVisual,
    anchors: npt.NDArray[np.float64],
    anchor_transform: Transform,
) -> LineCollection:
    """Add the box and arrow below the glyphs; call before adding the text artists."""
    strokes = decoration_strokes(visual, text_widths_px(visual))
    point = _px_to_points(axes, 1.0)
    figure = axes.get_figure(root=True)
    assert figure is not None
    collection = LineCollection(
        list(strokes.offsets_px * point),
        colors=strokes.rgba / 255.0,
        linewidths=strokes.widths_px * point,
        capstyle="butt",
        offsets=np.asarray(anchors[:1], dtype=np.float64),
        offset_transform=anchor_transform,
        zorder=visual.z_order,
    )
    # Points to display pixels at the figure's current DPI; no per-bar pixel snapping.
    collection.set_transform(Affine2D().scale(1.0 / 72.0) + figure.dpi_scale_trans)
    collection.set_snap(False)
    collection.set_gid(visual.id)
    axes.add_collection(collection, autolim=False)
    return collection
