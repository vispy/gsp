"""Data-anchored screen-space strokes (``segmentvisual.pixel_offset.v1``)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from gsp.protocol import SegmentVisual, StrokeCap
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.transforms import Affine2D, Transform

from .guides import _px_to_points


def render_anchored_strokes(
    axes: Axes,
    visual: SegmentVisual,
    anchors: npt.NDArray[np.float64],
    anchor_transform: Transform,
) -> LineCollection:
    """Paint pixel strokes at resolved anchors; only the anchors follow the view."""
    offsets = visual.offset_values()
    if offsets is None:
        raise ValueError("anchored strokes require start_offsets_px and end_offsets_px")
    point = _px_to_points(axes, 1.0)
    figure = axes.get_figure(root=True)
    assert figure is not None
    collection = LineCollection(
        list(offsets * point),
        colors=_rgba(visual),
        linewidths=visual.width_values().astype(np.float64) * point,
        capstyle="projecting" if visual.cap is StrokeCap.SQUARE else "butt",
        offsets=anchors,
        offset_transform=anchor_transform,
    )
    # Points to display pixels at the figure's current DPI.
    collection.set_transform(Affine2D().scale(1.0 / 72.0) + figure.dpi_scale_trans)
    collection.set_gid(visual.id)
    axes.add_collection(collection, autolim=False)
    return collection


def _rgba(visual: SegmentVisual) -> npt.NDArray[np.float64]:
    colors = np.asarray(visual.colors, dtype=np.float64)
    return colors / 255.0 if visual.colors.dtype == np.dtype(np.uint8) else colors
