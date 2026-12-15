"""Infinite straight lines (Matplotlib's AxLine) on linear 2D views.

A ``PathVisual`` with ``infinite_line`` set holds, as its two positions, the segment the producer
read from Matplotlib for the source view (the witness). Renderers that recompute the line per
view use ``infinite_line_segment``; others draw the witness segment, which is exact for the source
view. Static offscreen scope: no pan, zoom or resize claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

INFINITE_LINE_CAPABILITY = "visual.infinite-line-v1"


class InfiniteLineSpace(str, Enum):
    DATA = "data"
    PLOT_FRACTION = "plot-fraction"


class InfiniteLineCase(str, Enum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    GENERAL = "general"


@dataclass(frozen=True, slots=True)
class InfiniteLineSpec:
    """Anchor and second point in ``space``, or anchor and a slope in scaled data units."""

    anchor: tuple[float, float]
    space: InfiniteLineSpace = InfiniteLineSpace.DATA
    through: tuple[float, float] | None = None
    slope: float | None = None

    def __post_init__(self) -> None:
        if type(self.space) is str:
            object.__setattr__(self, "space", InfiniteLineSpace(self.space))
        if type(self.space) is not InfiniteLineSpace:
            raise TypeError("infinite line space must be an InfiniteLineSpace")
        object.__setattr__(self, "anchor", _point(self.anchor, "anchor"))
        if (self.through is None) == (self.slope is None):
            raise ValueError("an infinite line needs exactly one of through and slope")
        if self.through is not None:
            object.__setattr__(self, "through", _point(self.through, "through"))
            if self.through == self.anchor:
                raise ValueError("an infinite line cannot pass through two identical points")
        else:
            slope = float(self.slope)  # type: ignore[arg-type]
            if math.isnan(slope):
                raise ValueError("infinite line slope must not be NaN")
            object.__setattr__(self, "slope", slope)


def _point(value: tuple[float, float], name: str) -> tuple[float, float]:
    x, y = (float(v) for v in value)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"infinite line {name} must be finite")
    return (x, y)


def infinite_line_segment(
    spec: InfiniteLineSpec, view_x: tuple[float, float], view_y: tuple[float, float]
) -> tuple[InfiniteLineCase, tuple[float, float], tuple[float, float]]:
    """Matplotlib 3.11 ``AxLine.get_transform`` segment for linear view limits (viewLim order).

    PLOT_FRACTION anchors map as ``lo + f * (hi - lo)``; Matplotlib composes affine matrices
    instead, so that space agrees within rounding, not bit for bit. Raises ValueError for a
    non-finite start or stop.
    """
    vx0, vx1 = (float(v) for v in view_x)
    vy0, vy1 = (float(v) for v in view_y)
    pts = [list(spec.anchor)] + ([list(spec.through)] if spec.through is not None else [])
    if spec.space is InfiniteLineSpace.PLOT_FRACTION:
        for p in pts:
            p[0] = vx0 + p[0] * (vx1 - vx0)
            p[1] = vy0 + p[1] * (vy1 - vy0)
    x1, y1 = pts[0]
    if spec.through is not None:
        dx, dy = pts[1][0] - x1, pts[1][1] - y1
        if dx == 0:
            if dy == 0:
                raise ValueError("an infinite line cannot pass through two identical points")
            slope = math.inf
        else:
            slope = dy / dx
    else:
        slope = float(spec.slope)  # type: ignore[arg-type]
    if slope == 0:
        case, start, stop = InfiniteLineCase.HORIZONTAL, (vx0, y1), (vx1, y1)
    elif math.isinf(slope):
        case, start, stop = InfiniteLineCase.VERTICAL, (x1, vy0), (x1, vy1)
    else:
        _, start, stop, _ = sorted(
            [
                (vx0, y1 + (vx0 - x1) * slope),
                (vx1, y1 + (vx1 - x1) * slope),
                (x1 + (vy0 - y1) / slope, vy0),
                (x1 + (vy1 - y1) / slope, vy1),
            ]
        )
        case = InfiniteLineCase.GENERAL
    if not all(math.isfinite(v) for v in (*start, *stop)):
        raise ValueError("infinite line endpoints are not finite for this view")
    return case, start, stop


def segment_tolerance(
    spec: InfiniteLineSpec,
    view_x: tuple[float, float],
    view_y: tuple[float, float],
    start: tuple[float, float],
    stop: tuple[float, float],
) -> tuple[float, float]:
    """Per-axis bound on a non-boundary coordinate (A1(c), slope-aware for PLOT_FRACTION).

    DATA anchors use Matplotlib's operation order and must be bit-equal: bound 0. PLOT_FRACTION:
    8 eps max(|lo|, |hi|, |mapped anchor|) on each axis, plus the other axis' bound carried
    through the slope, since a mapped anchor error on one axis moves the other coordinate.
    """
    if spec.space is InfiniteLineSpace.DATA:
        return (0.0, 0.0)
    eps = 2.0**-52
    mx = view_x[0] + spec.anchor[0] * (view_x[1] - view_x[0])
    my = view_y[0] + spec.anchor[1] * (view_y[1] - view_y[0])
    ex = 8 * eps * max(abs(view_x[0]), abs(view_x[1]), abs(mx))
    ey = 8 * eps * max(abs(view_y[0]), abs(view_y[1]), abs(my))
    dx = stop[0] - start[0]
    slope = (stop[1] - start[1]) / dx if dx != 0 else math.inf
    if slope == 0 or math.isinf(slope):
        return (ex, ey)
    return (ex + ey / abs(slope), ey + abs(slope) * ex)


def segment_matches(
    spec: InfiniteLineSpec,
    view_x: tuple[float, float],
    view_y: tuple[float, float],
    witness: tuple[tuple[float, float], tuple[float, float]],
    got: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[bool, float]:
    """A1: boundary coordinates bit-equal, others within ``segment_tolerance``.

    A mismatch fails closed (the provider draws nothing). PLOT_FRACTION anchors on a view edge
    with a near-degenerate slope are ill-conditioned: Matplotlib's affine round-off can move the
    anchor across the edge and change which intersections are kept, so they refuse.

    Returns (matches, worst ratio of the error to its bound; 0 when all are bit-equal).
    """
    bound = segment_tolerance(spec, view_x, view_y, *witness)
    limits = (tuple(view_x), tuple(view_y))
    worst = 0.0
    for e in range(2):
        for k in range(2):
            want, have = float(witness[e][k]), float(got[e][k])
            if want == have:
                continue
            if want in limits[k]:
                return False, math.inf  # A1(b): a view-limit coordinate is bit-equal
            if bound[k] == 0:
                return False, math.inf
            ratio = abs(want - have) / bound[k]
            worst = max(worst, ratio)
            if ratio > 1:
                return False, ratio
    return True, worst


def validate_infinite_line_view(visual: object, view: object, attachment: object) -> None:
    """An infinite line needs a primary linear Cartesian View2D whose limits give its witness."""
    from .panels import View2D
    from .scales import AxisScaleKind

    spec = getattr(visual, "infinite_line", None)
    if spec is None:
        return
    if type(view) is not View2D or view.projected:
        raise ValueError("an infinite line requires a primary Cartesian View2D")
    if (
        view.x_scale.kind is not AxisScaleKind.LINEAR
        or view.y_scale.kind is not AxisScaleKind.LINEAR
    ):
        raise ValueError("an infinite line requires linear x and y scales")
    if (
        getattr(attachment, "x_domain_id", None) is not None
        or getattr(attachment, "y_domain_id", None) is not None
    ):
        raise ValueError("an infinite line requires the primary domains")
    positions = visual.positions  # type: ignore[attr-defined]
    witness = (
        (float(positions[0][0]), float(positions[0][1])),
        (float(positions[1][0]), float(positions[1][1])),
    )
    vx = (float(view.x_range[0]), float(view.x_range[1]))
    vy = (float(view.y_range[0]), float(view.y_range[1]))
    _, start, stop = infinite_line_segment(spec, vx, vy)
    ok, worst = segment_matches(spec, vx, vy, witness, (start, stop))
    if not ok:
        raise ValueError(
            f"infinite line witness does not match its view (worst {worst:.3g} of the bound)"
        )


def infinite_line_capabilities(visual: object) -> tuple[str, ...]:
    return (INFINITE_LINE_CAPABILITY,) if getattr(visual, "infinite_line", None) is not None else ()


__all__ = [
    "infinite_line_capabilities",
    "validate_infinite_line_view",
    "INFINITE_LINE_CAPABILITY",
    "InfiniteLineCase",
    "InfiniteLineSpace",
    "InfiniteLineSpec",
    "infinite_line_segment",
    "segment_matches",
    "segment_tolerance",
]
