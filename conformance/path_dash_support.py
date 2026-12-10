"""GSP-VIS-022 dash scenes and a CPU reference of dash positions.

The reference is a test oracle only. Adapters must never use it to split strokes:
GSP-VIS-022 dashing is realized by the renderer along the drawn stroke.
"""

from __future__ import annotations

import math

import numpy as np
from gsp import Scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    StrokeCap,
    StrokeDash,
    View2D,
    VisualAttachment,
)

CANVAS = (240, 60)


def dash_on_intervals(dash: StrokeDash, length: float) -> list[tuple[float, float]]:
    """On intervals ``[a, b)`` along one subpath of arc ``length`` (butt caps).

    Implements the GSP-VIS-022 rule: arc ``s`` is on iff ``(s + offset) % period``
    falls in an on interval of the normalized pattern.
    """
    edges = np.concatenate([[0.0], np.cumsum(dash.pattern)])
    period = float(edges[-1])
    intervals: list[tuple[float, float]] = []
    cycle = -dash.offset
    while cycle < length:
        for k in range(0, len(dash.pattern), 2):
            a, b = cycle + edges[k], cycle + edges[k + 1]
            a, b = max(a, 0.0), min(b, length)
            if b > a:
                intervals.append((a, b))
        cycle += period
    return intervals


def coverage_row(dash: StrokeDash, length: float, pixels: int) -> np.ndarray:
    """Fraction of each one-pixel column ``[i, i + 1)`` inside an on interval."""
    row = np.zeros(pixels)
    for a, b in dash_on_intervals(dash, length):
        for i in range(int(math.floor(a)), min(pixels, int(math.ceil(b)))):
            row[i] += max(0.0, min(b, i + 1) - max(a, i))
    return row


def on_runs(row: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int]]:
    """Half-open column runs where ``row`` exceeds ``threshold``."""
    edges = np.diff(np.r_[0, (np.asarray(row) > threshold).astype(np.int8), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def red_ink(rgba: np.ndarray) -> np.ndarray:
    """Coverage of opaque red over a white or grey background, in ``[0, 1]``."""
    rgba = np.asarray(rgba, dtype=np.float64)
    return np.clip((rgba[..., 0] - rgba[..., 1]) / 255.0, 0.0, 1.0)


def locate_solid_line(ink: np.ndarray) -> tuple[int, float, float]:
    """Row, start column and length (ink sum) of the darkest horizontal butt-capped line."""
    sums = ink.sum(axis=1)
    rows = np.flatnonzero(sums >= 0.99 * sums.max())
    row = int(rows[len(rows) // 2])  # The stroke's middle row.
    (start, _), *_ = on_runs(ink[row], 0.0)
    return row, start + 1.0 - float(ink[row, start]), float(ink[row].sum())


def expected_runs(
    dash: StrokeDash, start: float, length: float, width: int
) -> list[tuple[int, int]]:
    """Reference on-column runs for a dashed line beginning at sub-pixel ``start``."""
    row = np.zeros(width)
    shifted = coverage_row(dash, length, width)
    whole = int(math.floor(start))
    fraction = start - whole
    # Shift the per-pixel coverage by the line's sub-pixel start.
    row[whole : whole + len(shifted)] += (1 - fraction) * shifted[: width - whole]
    row[whole + 1 : whole + 1 + len(shifted)] += fraction * shifted[: width - whole - 1]
    return on_runs(row)


def horizontal_dash_scene(
    dash: StrokeDash | None,
    *,
    subpaths: int = 1,
    width_px: float = 4.0,
    cap: StrokeCap = StrokeCap.BUTT,
) -> Scene:
    """Opaque red horizontal NDC subpaths, nominally from canvas x = 20 to 220 px.

    Subpaths are stacked vertically 20 px apart from the canvas centre row down.
    Measure red ink (``red_ink``): adapters may draw frames or guides in grey.
    """
    w, h = CANVAS
    x0, x1 = 20.0 / w * 2 - 1, 220.0 / w * 2 - 1
    rows = [h / 2 + 20 * i for i in range(subpaths)]
    positions = np.array(
        [p for row in rows for p in ((x0, 1 - row / h * 2), (x1, 1 - row / h * 2))],
        dtype=np.float64,
    )
    visual = PathVisual(
        "visual:dashed",
        positions,
        (2,) * subpaths,
        np.tile(np.array([[255, 0, 0, 255]], dtype=np.uint8), (subpaths, 1)),
        width_px,
        cap=cap,
        coordinate_space=CoordinateSpace.NDC,
        dash=dash,
    )
    return Scene(
        "scene:dash",
        (Panel("panel:main"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=(visual,),
        attachments=(VisualAttachment("visual:dashed", "panel:main"),),
        canvas_size=CanvasSize.pixel_exact(w, h),
    )


def dashed_guides_scene(
    *,
    path_dash: StrokeDash | None = None,
    grid_dash: StrokeDash | None = None,
    spine_dash: StrokeDash | None = None,
    tick_dash: StrokeDash | None = None,
) -> Scene:
    """One View2D with a DATA sine path, visible grid, spines and ticks on x and y."""
    x = np.linspace(0.0, 10.0, 200)
    view = View2D("view:main", "panel:main", x_range=(0.0, 10.0), y_range=(-1.5, 1.5))
    visual = PathVisual(
        "visual:sine",
        np.stack([x, np.sin(x)], axis=1),
        (len(x),),
        np.asarray([[31, 119, 180, 255]], dtype=np.uint8),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
        dash=path_dash,
    )
    style = AxisGuideStyle(grid_dash=grid_dash, spine_dash=spine_dash, tick_dash=tick_dash)
    guides = (
        AxisGuide(
            "guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, grid_visible=True, style=style
        ),
        AxisGuide(
            "guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, grid_visible=True, style=style
        ),
    )
    return Scene(
        "scene:dashed-guides",
        (Panel("panel:main"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=(visual,),
        views2d=(view,),
        attachments=(VisualAttachment(visual.id, "panel:main", view.id),),
        axis_guides=guides,
        canvas_size=CanvasSize.pixel_exact(480, 360),
    )
