"""GSP-VIS-023: retained paths and rectangular spans in mixed 2D coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .layout import LogicalPixelRect
    from .panels import View2D
    from .visuals import PathVisual, PrimitiveVisual


MIXED_COORDINATE_QUERY_CAPABILITY = "query.mixed_coordinates.v1"


class CoordinateChannel(str, Enum):
    DATA = "data"
    PLOT_FRACTION = "plot-fraction"


@dataclass(frozen=True, slots=True)
class CoordinateMapping2D:
    """Exactly one DATA channel and one plot fraction channel, in source order."""

    x: CoordinateChannel
    y: CoordinateChannel

    def __post_init__(self) -> None:
        for name in ("x", "y"):
            value = getattr(self, name)
            if type(value) is str:
                value = CoordinateChannel(value)
                object.__setattr__(self, name, value)
            if type(value) is not CoordinateChannel:
                raise TypeError("coordinate channels must be CoordinateChannel or plain strings")
        if self.x is self.y:
            raise ValueError(
                "mixed coordinates require exactly one DATA and one plot-fraction channel"
            )

    @property
    def data_axis(self) -> int:
        return 0 if self.x is CoordinateChannel.DATA else 1

    @property
    def fraction_axis(self) -> int:
        return 1 - self.data_axis

    def to_dict(self) -> dict[str, str]:
        return {"schema": "gsp.coordinate_mapping_2d.v1", "x": self.x.value, "y": self.y.value}

    @classmethod
    def from_dict(cls, data: Any) -> CoordinateMapping2D:
        if type(data) is not dict or set(data) != {"schema", "x", "y"}:
            raise ValueError("coordinate mapping requires exactly schema, x and y")
        if type(data["schema"]) is not str or data["schema"] != "gsp.coordinate_mapping_2d.v1":
            raise ValueError("unsupported coordinate mapping schema")
        return cls(data["x"], data["y"])


def validate_mixed_visual(visual: PathVisual | PrimitiveVisual) -> None:
    """Validate the bounded family profile without inspecting backend state."""
    from .visuals import CoordinateSpace, PathVisual, PrimitiveTopology, PrimitiveVisual

    mapping = visual.coordinate_mapping
    if mapping is None:
        return
    if type(mapping) is not CoordinateMapping2D:
        raise TypeError("coordinate_mapping must be CoordinateMapping2D")
    if visual.coordinate_space is not CoordinateSpace.DATA or visual.positions.shape[1] != 2:
        raise ValueError("mixed coordinates require DATA and N x 2 positions")
    if visual.transform is not None:
        raise ValueError("mixed coordinates do not support an extra visual transform")
    if type(visual) is PathVisual:
        return
    if type(visual) is not PrimitiveVisual:
        raise ValueError("mixed coordinates support only paths and rectangular triangle-list spans")
    if (
        visual.topology is not PrimitiveTopology.TRIANGLE_LIST
        or visual.indices is not None
        or visual.color_encoding is not None
        or visual.positions.shape != (6, 2)
    ):
        raise ValueError(
            "mixed spans require six unindexed uniformly colored triangle-list vertices"
        )
    colors = np.asarray(visual.colors)
    if colors.shape != (4,) and not np.all(colors == colors[0]):
        raise ValueError("mixed spans require uniform direct color")
    points = [tuple(row) for row in visual.positions]
    xs, ys = set(visual.positions[:, 0]), set(visual.positions[:, 1])
    if len(xs) != 2 or len(ys) != 2 or set(points) != {(x, y) for x in xs for y in ys}:
        raise ValueError(
            "mixed span vertices must cover exactly four axis-aligned rectangle corners"
        )
    first, second = set(points[:3]), set(points[3:])
    shared = first & second
    if len(first) != 3 or len(second) != 3 or len(shared) != 2:
        raise ValueError("mixed span triangles require distinct faces sharing one diagonal")
    a, b = tuple(shared)
    if a[0] == b[0] or a[1] == b[1]:
        raise ValueError("mixed span triangles must share a diagonal, not an outer edge")


def validate_mixed_view(visual: PathVisual | PrimitiveVisual, view: object) -> None:
    from .panels import View2D

    if visual.coordinate_mapping is None:
        return
    if type(view) is not View2D or view.projected:
        raise ValueError("mixed coordinates require a primary Cartesian View2D")
    scale = (view.x_scale, view.y_scale)[visual.coordinate_mapping.data_axis]
    data = visual.positions[:, visual.coordinate_mapping.data_axis]
    if any(not scale.accepts_limit(float(value)) for value in data):
        raise ValueError("mixed DATA coordinates must be within the effective scale domain")


def mixed_coordinate_capabilities(
    visual: PathVisual | PrimitiveVisual,
    view: View2D,
    *,
    query: bool = False,
) -> tuple[str, ...]:
    from .visuals import PathVisual, PrimitiveVisual

    if type(visual) not in (PathVisual, PrimitiveVisual):
        raise TypeError("mixed capabilities require a PathVisual or PrimitiveVisual")
    if visual.coordinate_mapping is None:
        return ()
    validate_mixed_visual(visual)
    validate_mixed_view(visual, view)
    scale = (view.x_scale, view.y_scale)[visual.coordinate_mapping.data_axis]
    family = "pathvisual" if type(visual) is PathVisual else "primitivevisual.span"
    result = (f"{family}.mixed_coordinates.{scale.kind.value}.v1",)
    return result + ((MIXED_COORDINATE_QUERY_CAPABILITY,) if query else ())


def _context(
    mapping: CoordinateMapping2D, positions: Any, view: View2D, plot: LogicalPixelRect
) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float64]], View2D]:
    from .layout import LogicalPixelRect
    from .panels import View2D, fixed_aspect_view_limits

    if type(mapping) is not CoordinateMapping2D or type(view) is not View2D or view.projected:
        raise ValueError("mixed resolution requires a typed mapping and primary Cartesian View2D")
    if not isinstance(plot, LogicalPixelRect) or plot.width <= 0 or plot.height <= 0:
        raise ValueError("mixed resolution requires a nonempty resolved plot rectangle")
    if type(positions) in (tuple, list):
        for row in positions:
            if type(row) not in (tuple, list, np.ndarray):
                raise ValueError("mixed positions require real numeric coordinates")
            if any(
                isinstance(value, (bool, np.bool_, complex, np.complexfloating)) for value in row
            ):
                raise ValueError("mixed positions require real numeric coordinates")
    raw = np.asarray(positions)
    if raw.dtype.kind not in "iuf":
        raise ValueError("mixed positions require real numeric coordinates")
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.asarray(raw, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("mixed positions require finite N x 2 coordinates")
    return points, fixed_aspect_view_limits(view, plot)


def mixed_to_plot_pixels(
    mapping: CoordinateMapping2D,
    positions: Any,
    view: View2D,
    plot: LogicalPixelRect,
) -> npt.NDArray[np.float64]:
    """Project original mixed coordinates into an already resolved top-left plot box.

    The fraction dimension bypasses its underlying scale and source domain. This is
    a pure projection oracle, not a hit test or a substitute for native navigation.
    """
    points, effective = _context(mapping, positions, view, plot)
    fractions = points.copy()
    axis = mapping.data_axis
    scale = (effective.x_scale, effective.y_scale)[axis]
    if any(not scale.accepts_limit(float(value)) for value in points[:, axis]):
        raise ValueError("mixed DATA coordinates must be within the effective scale domain")
    low, high = (effective.scaled_x_range, effective.scaled_y_range)[axis]
    fractions[:, axis] = (scale.forward(points[:, axis]) - low) / (high - low)
    result = np.column_stack(
        (plot.x + fractions[:, 0] * plot.width, plot.y + (1 - fractions[:, 1]) * plot.height)
    )
    if not np.all(np.isfinite(result)):
        raise ValueError("mixed projection exceeds finite pixel representation")
    return result


def mixed_from_plot_pixels(
    mapping: CoordinateMapping2D,
    pixels: Any,
    view: View2D,
    plot: LogicalPixelRect,
) -> npt.NDArray[np.float64]:
    """Invert a real queried point; caller establishes hit, clipping and freshness."""
    points, effective = _context(mapping, pixels, view, plot)
    result = np.column_stack(
        ((points[:, 0] - plot.x) / plot.width, 1 - (points[:, 1] - plot.y) / plot.height)
    )
    axis = mapping.data_axis
    low, high = (effective.scaled_x_range, effective.scaled_y_range)[axis]
    scale = (effective.x_scale, effective.y_scale)[axis]
    result[:, axis] = scale.inverse(low + result[:, axis] * (high - low))
    if not np.all(np.isfinite(result)):
        raise ValueError("mixed inverse exceeds finite source representation")
    return result
