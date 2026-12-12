"""Shared fixtures for extra-axis grids in painter order (GSP-SCENE-037 with ARCH-AXES-2).

One View2D panel with a host Axes, a log twin Y domain (right side) and a top secondary X
guide (``u = 2 x + 100``). Every guide has explicit major ticks and an opaque grid colour:

- host x grid (red) at x = 2.5 and 7.5, host y grid (green) at y = 0.5, 1.5 and 2.5;
- twin y grid (magenta) at twin values 10 and 100 (log over [1, 1000]);
- secondary x grid (cyan) at u = 103 and 113, so x = 1.5 and 6.5 through the converter.

Data: an opaque blue host bar over x in [0, 5], an opaque orange twin bar over x in [5, 10]
(full twin range) and a large opaque purple twin point at (6.5, 100), where the secondary and
twin grid lines cross. The variants put the host Axes before or after its twin, as a producer
lowering whole Matplotlib Axes in draw order would, and test ties and null placements.

The oracle is a painter model of the GSP contract only: visuals in ascending ``z_order`` then
attachment order; a grid with ``grid_z_order = g`` after every visual with ``z_order <= g`` and
before the others; a null grid below every visual; at one value x, then y, then the extra
axes in native add order (twin domains, then secondary guides). It predicts the top colour at
sample pixels on every grid line, at line crossings and across the point.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from gsp.protocol import (
    AxisConverter,
    AxisDimension,
    AxisDomain,
    AxisGuide,
    AxisGuideStyle,
    AxisScale,
    AxisSide,
    CanvasSize,
    ConverterStep,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PointVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    TickSpec,
    TickSpecKind,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene

PANEL = "panel:grid"
VIEW = "view:grid"
X_RANGE = (0.0, 10.0)
Y_RANGE = (0.0, 3.0)
TWIN = "domain:y2"
TWIN_RANGE = (1.0, 1000.0)
SECONDARY = AxisConverter((ConverterStep.affine(2.0, 100.0),))
CANVAS = (640, 480)
GRID_WIDTH_PX = 4.0
POINT_SIZE_PX = 44.0
POINT = (6.5, 100.0)  # x, twin y

BLUE = (0, 0, 255)
ORANGE = (255, 140, 0)
PURPLE = (110, 0, 150)
RED = (255, 0, 0)
GREEN = (0, 170, 0)
MAGENTA = (255, 0, 255)
CYAN = (0, 210, 210)
WHITE = (255, 255, 255)
PALETTE = {
    "host:bar": BLUE,
    "twin:bar": ORANGE,
    "twin:point": PURPLE,
    "guide:x": RED,
    "guide:y": GREEN,
    "guide:y2": MAGENTA,
    "guide:x2": CYAN,
    "none": WHITE,
}
# The minor-only fixture reuses the bar colours: "low" is blue, "high" orange.

# Grid lines: guide id -> (dimension, positions in the guide's own units).
TICKS = {
    "guide:x": (AxisDimension.X, (2.5, 7.5)),
    "guide:y": (AxisDimension.Y, (0.5, 1.5, 2.5)),
    "guide:y2": (AxisDimension.Y, (10.0, 100.0)),
    "guide:x2": (AxisDimension.X, (103.0, 113.0)),
}
GRID_ORDER = ("guide:x", "guide:y", "guide:y2", "guide:x2")  # x, y, then native add order

# Variant -> (z_order of host bar, twin bar, twin point; grid_z_order per guide).
VARIANTS: dict[str, tuple[tuple[int, int, int], dict[str, int | None]]] = {
    # The twin Axes draws after its host: host grids between host and twin data.
    "host_first": ((0, 1, 1), {"guide:x": 0, "guide:y": 0, "guide:y2": 1, "guide:x2": None}),
    # The twin Axes draws first (twin zorder below the host).
    "twin_first": ((1, 0, 0), {"guide:x": 1, "guide:y": 1, "guide:y2": 0, "guide:x2": 1}),
    # Every grid at one value over all data: x, y, twin, secondary at each crossing.
    "tie": ((0, 0, 0), {"guide:x": 0, "guide:y": 0, "guide:y2": 0, "guide:x2": 0}),
    # Every grid null: below all data.
    "null": ((0, 1, 1), {"guide:x": None, "guide:y": None, "guide:y2": None, "guide:x2": None}),
    # Explicit cuts below, between and above the data, with gaps.
    "cuts": ((0, 2, 5), {"guide:x": -3, "guide:y": 2, "guide:y2": 1, "guide:x2": 4}),
}


def _rect(visual_id: str, x: tuple[float, float], y: tuple[float, float], rgb) -> PrimitiveVisual:
    (x0, x1), (y0, y1) = x, y
    positions = np.asarray(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]], dtype=np.float64
    )
    colors = np.tile(np.asarray((*rgb, 255), dtype=np.uint8), (6, 1))
    return PrimitiveVisual(
        visual_id,
        PrimitiveTopology.TRIANGLE_LIST,
        positions,
        colors,
        coordinate_space=CoordinateSpace.DATA,
    )


def _style(rgb) -> AxisGuideStyle:
    return AxisGuideStyle(
        grid_rgba=(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0),
        grid_width_px=GRID_WIDTH_PX,
    )


def grid_view(**overrides: Any) -> View2D:
    fields: dict[str, Any] = dict(id=VIEW, panel_id=PANEL, x_range=X_RANGE, y_range=Y_RANGE)
    fields.update(overrides)
    return View2D(**fields)


def grid_domain() -> AxisDomain:
    return AxisDomain(TWIN, VIEW, AxisDimension.Y, TWIN_RANGE, scale=AxisScale.log())


def grid_guides(
    cuts: dict[str, int | None], *, extra_grids: bool = True, host_grids: bool = True
) -> tuple[AxisGuide, ...]:
    def ticks(guide_id: str) -> TickSpec:
        return TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=TICKS[guide_id][1])

    def grid(guide_id: str, on: bool) -> dict[str, Any]:
        return dict(
            grid_visible=on,
            grid_z_order=cuts.get(guide_id),
            style=_style(PALETTE[guide_id]),
            tick_spec=ticks(guide_id),
        )

    return (
        AxisGuide("guide:x", VIEW, AxisDimension.X, AxisSide.BOTTOM, **grid("guide:x", host_grids)),
        AxisGuide("guide:y", VIEW, AxisDimension.Y, AxisSide.LEFT, **grid("guide:y", host_grids)),
        AxisGuide(
            "guide:y2",
            VIEW,
            AxisDimension.Y,
            AxisSide.RIGHT,
            label_text="twin",
            domain_id=TWIN,
            **grid("guide:y2", extra_grids),
        ),
        AxisGuide(
            "guide:x2",
            VIEW,
            AxisDimension.X,
            AxisSide.TOP,
            label_text="secondary",
            converter=SECONDARY,
            **grid("guide:x2", extra_grids),
        ),
    )


OTHER_PANEL = "panel:other"
OTHER_VIEW = "view:other"


def grid_scene(
    variant: str,
    *,
    extra_grids: bool = True,
    host_grids: bool = True,
    view: View2D | None = None,
    other_panel: bool = False,
) -> Scene:
    """The fixture scene of one variant (``other_panel`` adds an unrelated right panel)."""
    (z_host, z_twin, z_point), cuts = VARIANTS[variant]
    view = view or grid_view()
    visuals = (
        _rect("host:bar", (0.0, 5.0), Y_RANGE, BLUE),
        _rect("twin:bar", (5.0, 10.0), TWIN_RANGE, ORANGE),
        PointVisual(
            id="twin:point",
            positions=np.asarray([POINT], dtype=np.float64),
            colors=np.asarray([(*PURPLE, 255)], dtype=np.uint8),
            sizes=POINT_SIZE_PX,
            coordinate_space=CoordinateSpace.DATA,
        ),
    )
    attachments = [
        VisualAttachment("host:bar", PANEL, VIEW, z_order=z_host),
        VisualAttachment("twin:bar", PANEL, VIEW, z_order=z_twin, y_domain_id=TWIN),
        VisualAttachment("twin:point", PANEL, VIEW, z_order=z_point, y_domain_id=TWIN),
    ]
    panels = [Panel(PANEL)]
    placements = [PanelPlacement(PANEL, NormalizedRenderTargetRect(0, 0, 1, 1))]
    views = [view]
    guides = list(grid_guides(cuts, extra_grids=extra_grids, host_grids=host_grids))
    if other_panel:
        placements = [
            PanelPlacement(PANEL, NormalizedRenderTargetRect(0, 0, 0.62, 1)),
            PanelPlacement(OTHER_PANEL, NormalizedRenderTargetRect(0.62, 0, 0.38, 1)),
        ]
        panels.append(Panel(OTHER_PANEL))
        other = View2D(OTHER_VIEW, OTHER_PANEL, x_range=(0.0, 1.0), y_range=(0.0, 1.0))
        views.append(other)
        visuals = (*visuals, _rect("other:bar", (0.0, 1.0), (0.0, 0.5), BLUE))
        attachments.append(VisualAttachment("other:bar", OTHER_PANEL, OTHER_VIEW))
        for dimension, side, guide_id in (
            (AxisDimension.X, AxisSide.BOTTOM, "other:x"),
            (AxisDimension.Y, AxisSide.LEFT, "other:y"),
        ):
            guides.append(
                AxisGuide(
                    guide_id,
                    OTHER_VIEW,
                    dimension,
                    side,
                    grid_visible=True,
                    grid_z_order=0,
                    style=_style(GREEN),
                    tick_spec=TickSpec(kind=TickSpecKind.EXPLICIT, explicit_values=(0.3, 0.7)),
                )
            )
    return Scene(
        f"scene:axes2-grid-{variant}",
        tuple(panels),
        ExplicitPanelLayoutV1(tuple(placements)),
        visuals=visuals,
        views2d=tuple(views),
        attachments=tuple(attachments),
        axis_domains=(grid_domain(),),
        axis_guides=tuple(guides),
        canvas_size=CanvasSize.pixel_exact(*CANVAS),
    )


# ---------------------------------------------------------------------------------------------
# Painter model
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlotRect:
    """Plot rectangle in image pixels (origin top-left)."""

    x: float
    y: float
    width: float
    height: float


def _twin_fraction(value: float, twin_range: tuple[float, float]) -> float:
    lo, hi = (math.log10(v) for v in twin_range)
    return (math.log10(value) - lo) / (hi - lo)


def line_fractions(
    view: View2D, twin_range: tuple[float, float] = TWIN_RANGE
) -> dict[str, list[float]]:
    """Plot fraction of every grid line (x from the left, y from the bottom), in view."""
    out: dict[str, list[float]] = {}
    for guide_id, (dimension, values) in TICKS.items():
        fractions = []
        for value in values:
            if guide_id == "guide:x2":
                value = float(SECONDARY.inverse(np.asarray([value]))[0])
            if guide_id == "guide:y2":
                f = _twin_fraction(value, twin_range)
            elif dimension is AxisDimension.X:
                f = (value - view.x_range[0]) / (view.x_range[1] - view.x_range[0])
            else:
                f = (value - view.y_range[0]) / (view.y_range[1] - view.y_range[0])
            if 0.02 < f < 0.98:
                fractions.append(f)
        out[guide_id] = fractions
    return out


def paint_sequence(variant: str, *, extra_grids: bool = True) -> list[str]:
    """Bottom-to-top painter order of the fixture items under the GSP contract."""
    (z_host, z_twin, z_point), cuts = VARIANTS[variant]
    data = [("host:bar", z_host), ("twin:bar", z_twin), ("twin:point", z_point)]
    data = [item for _, item in sorted(enumerate(data), key=lambda p: (p[1][1], p[0]))]
    grids = [g for g in GRID_ORDER if extra_grids or g in ("guide:x", "guide:y")]
    placed = sorted(
        (g for g in grids if cuts[g] is not None),
        key=lambda g: (cuts[g], GRID_ORDER.index(g)),
    )
    out = [g for g in grids if cuts[g] is None]
    for name, z in data:
        out += [g for g in placed if cuts[g] < z and g not in out]  # type: ignore[operator]
        out.append(name)
    out += [g for g in placed if g not in out]
    return out


def buried_free_grids(variant: str) -> set[str]:
    """Grids drawn after some visual (the bars cover the plot, so the others never show)."""
    sequence = paint_sequence(variant)
    first = min(sequence.index(name) for name in ("host:bar", "twin:bar"))
    return {name for name in sequence[first:] if name.startswith("guide:")}


@dataclass(frozen=True)
class Sample:
    x: float  # image px
    y: float
    expected: str  # item id of the top colour ("none": plot face)
    note: str


def expected_samples(
    variant: str,
    plot: PlotRect,
    *,
    view: View2D | None = None,
    twin_range: tuple[float, float] = TWIN_RANGE,
    extra_grids: bool = True,
) -> list[Sample]:
    """Sample pixels on every grid line, at crossings and across the point, with the top item."""
    view = view or grid_view()
    fractions = line_fractions(view, twin_range)
    sequence = paint_sequence(variant, extra_grids=extra_grids)
    order = {name: i for i, name in enumerate(sequence)}
    half = GRID_WIDTH_PX / 2.0
    margin = half + 3.0

    def px(fx: float, fy: float) -> tuple[float, float]:
        return plot.x + fx * plot.width, plot.y + (1.0 - fy) * plot.height

    def data_x(x: float) -> float:
        return plot.x + (x - view.x_range[0]) / (view.x_range[1] - view.x_range[0]) * plot.width

    def data_y(y: float) -> float:
        f = (y - view.y_range[0]) / (view.y_range[1] - view.y_range[0])
        return plot.y + (1.0 - f) * plot.height

    def twin_y(y: float) -> float:
        return plot.y + (1.0 - _twin_fraction(y, twin_range)) * plot.height

    point_x, point_y = data_x(POINT[0]), twin_y(POINT[1])
    radius = POINT_SIZE_PX / 2.0
    bars = (
        ("host:bar", data_x(0.0), data_x(5.0), data_y(Y_RANGE[1]), data_y(Y_RANGE[0])),
        ("twin:bar", data_x(5.0), data_x(10.0), twin_y(TWIN_RANGE[1]), twin_y(TWIN_RANGE[0])),
    )
    lines = {g: [(TICKS[g][0], px(f, f)) for f in fractions[g]] for g in sequence if g in fractions}

    def covering(x: float, y: float) -> list[str] | None:
        items: list[str] = []
        for name, x0, x1, top, bottom in bars:
            inside_x, inside_y = x0 < x < x1, top < y < bottom
            if (inside_y and min(abs(x - x0), abs(x - x1)) < 3.0) or (
                inside_x and min(abs(y - top), abs(y - bottom)) < 3.0
            ):
                return None  # bar edge: antialiased
            if inside_x and inside_y:
                items.append(name)
        d = math.hypot(x - point_x, y - point_y)
        if abs(d - radius) < 4.0:
            return None
        if d < radius:
            items.append("twin:point")
        for guide_id, positions in lines.items():
            for dimension, (lx, ly) in positions:
                dist = abs(x - lx) if dimension is AxisDimension.X else abs(y - ly)
                if half - 1.0 < dist < margin:
                    return None  # line edge: antialiased
                if dist <= half - 1.0:
                    items.append(guide_id)
        return items

    samples: list[Sample] = []
    probe = np.linspace(0.03, 0.97, 48)
    for guide_id, positions in lines.items():
        for dimension, (lx, ly) in positions:
            for f in probe:
                x, y = (lx, px(0.0, f)[1]) if dimension is AxisDimension.X else (px(f, 0.0)[0], ly)
                items = covering(x, y)
                if items is None:
                    continue
                top = max(items, key=order.__getitem__) if items else "none"
                samples.append(Sample(x, y, top, f"{guide_id}@{f:.3f}"))
    # Crossings of vertical and horizontal lines.
    for gv, positions_v in lines.items():
        for dv, (vx, _) in positions_v:
            if dv is not AxisDimension.X:
                continue
            for gh, positions_h in lines.items():
                for dh, (_, hy) in positions_h:
                    if dh is not AxisDimension.Y:
                        continue
                    items = covering(vx, hy)
                    if items is None:
                        continue
                    top = max(items, key=order.__getitem__)
                    samples.append(Sample(vx, hy, top, f"cross:{gv}x{gh}"))
    return samples


def classify(rgb) -> str:
    """Nearest fixture colour, or "?" when nothing is close."""
    rgb = np.asarray(rgb[:3], dtype=float)
    best, dist = "?", 1e9
    for name, ref in PALETTE.items():
        d = float(np.linalg.norm(rgb - np.asarray(ref, dtype=float)))
        if d < dist:
            best, dist = name, d
    return best if dist < 60.0 else "?"


def check_samples(image: np.ndarray, samples: list[Sample]) -> list[str]:
    """Mismatches between the image (RGB rows top-down) and the painter model."""
    bad = []
    for s in samples:
        got = classify(image[int(s.y), int(s.x)])
        if got != s.expected and not (s.expected == "none" and got == "?"):
            bad.append(f"{s.note} at ({s.x:.0f},{s.y:.0f}): {got} != {s.expected}")
    return bad


def measured_line_offsets(
    image: np.ndarray,
    plot: PlotRect,
    variant: str,
    *,
    view: View2D | None = None,
    twin_range: tuple[float, float] = TWIN_RANGE,
) -> dict[str, list[float]]:
    """Measured minus expected position (px) of each grid line where it is on top."""
    view = view or grid_view()
    samples = expected_samples(variant, plot, view=view, twin_range=twin_range)
    fractions = line_fractions(view, twin_range)
    out: dict[str, list[float]] = {}
    for guide_id, values in fractions.items():
        dimension = TICKS[guide_id][0]
        rgb = np.asarray(PALETTE[guide_id], dtype=float)
        for f in values:
            centre = (
                plot.x + f * plot.width
                if dimension is AxisDimension.X
                else plot.y + (1.0 - f) * plot.height
            )
            spots = [
                s
                for s in samples
                if s.expected == guide_id
                and not s.note.startswith("cross:")
                and abs((s.x if dimension is AxisDimension.X else s.y) - centre) < 1.0
            ]
            for s in spots[:6]:
                lo = int(round(centre)) - 8
                idx = np.arange(lo, lo + 17)
                if dimension is AxisDimension.X:
                    strip = image[int(s.y), idx, :3].astype(float)
                else:
                    strip = image[idx, int(s.x), :3].astype(float)
                weight = np.clip(1.0 - np.linalg.norm(strip - rgb, axis=1) / 120.0, 0.0, 1.0)
                if weight.sum() > 0:
                    found = float((weight * (idx + 0.5)).sum() / weight.sum())
                    out.setdefault(guide_id, []).append(found - centre)
    return out


def extra_line_mask(
    shape: tuple[int, int],
    plot: PlotRect,
    *,
    view: View2D | None = None,
    twin_range: tuple[float, float] = TWIN_RANGE,
    pad: float = 4.0,
) -> np.ndarray:
    """Pixels within ``pad`` px of an extra (twin or secondary) grid line, inside the plot."""
    view = view or grid_view()
    mask = np.zeros(shape, dtype=bool)
    fractions = line_fractions(view, twin_range)
    x0, y0 = int(plot.x) - 1, int(plot.y) - 1
    x1, y1 = int(plot.x + plot.width) + 2, int(plot.y + plot.height) + 2
    for guide_id in ("guide:y2", "guide:x2"):
        for f in fractions[guide_id]:
            if TICKS[guide_id][0] is AxisDimension.X:
                c = plot.x + f * plot.width
                mask[
                    y0:y1, int(c - GRID_WIDTH_PX / 2 - pad) : int(c + GRID_WIDTH_PX / 2 + pad) + 1
                ] = True
            else:
                c = plot.y + (1.0 - f) * plot.height
                mask[
                    int(c - GRID_WIDTH_PX / 2 - pad) : int(c + GRID_WIDTH_PX / 2 + pad) + 1, x0:x1
                ] = True
    return mask


# ---------------------------------------------------------------------------------------------
# Primary minor-only grid (GSP-SCENE-036 lines without the major grid) at a cut
# ---------------------------------------------------------------------------------------------

MINOR_VALUES = (1.0, 4.0, 6.0, 9.0)


def minor_only_scene(cut: int | None) -> Scene:
    """Primary x guide with minor grid lines only (red) over a low (z 0) and high (z 1) bar."""
    from gsp.protocol import MinorTickSpec

    view = grid_view()
    visuals = (
        _rect("low", X_RANGE, (0.0, 1.5), BLUE),
        _rect("high", X_RANGE, (1.5, 3.0), ORANGE),
    )
    style = AxisGuideStyle(minor_grid_rgba=(1.0, 0.0, 0.0, 1.0), minor_grid_width_px=GRID_WIDTH_PX)
    guides = (
        AxisGuide(
            "guide:x",
            VIEW,
            AxisDimension.X,
            AxisSide.BOTTOM,
            grid_visible=False,
            minor_grid_visible=True,
            grid_z_order=cut,
            style=style,
            tick_spec=TickSpec(
                kind=TickSpecKind.EXPLICIT,
                explicit_values=(2.5, 7.5),
                minor=MinorTickSpec.explicit(MINOR_VALUES),
            ),
        ),
        AxisGuide("guide:y", VIEW, AxisDimension.Y, AxisSide.LEFT),
    )
    return Scene(
        f"scene:minor-only-{cut}",
        (Panel(PANEL),),
        ExplicitPanelLayoutV1((PanelPlacement(PANEL, NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        visuals=visuals,
        views2d=(view,),
        attachments=(
            VisualAttachment("low", PANEL, VIEW, z_order=0),
            VisualAttachment("high", PANEL, VIEW, z_order=1),
        ),
        axis_guides=guides,
        canvas_size=CanvasSize.pixel_exact(*CANVAS),
    )


def minor_only_report(image: np.ndarray, plot: PlotRect) -> dict[str, Any]:
    """Top colour on each minor line over the low and the high bar, and line offsets (px)."""
    out: dict[str, Any] = {"low": [], "high": [], "offsets": []}
    for value in MINOR_VALUES:
        centre = plot.x + (value - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * plot.width
        for band, fy in (("low", 0.25), ("high", 0.75)):
            y = int(plot.y + (1.0 - fy) * plot.height)
            out[band].append(classify(image[y, int(centre)]))
            lo = int(round(centre)) - 8
            idx = np.arange(lo, lo + 17)
            strip = image[y, idx, :3].astype(float)
            weight = np.clip(1.0 - np.linalg.norm(strip - np.asarray(RED), axis=1) / 120.0, 0, 1)
            if weight.sum() > 0:
                out["offsets"].append(float((weight * (idx + 0.5)).sum() / weight.sum()) - centre)
    return out


# Expected top item on the minor lines per cut: (over the low bar, over the high bar).
MINOR_EXPECTED = {
    None: ("host:bar", "twin:bar"),
    0: ("guide:x", "twin:bar"),
    1: ("guide:x", "guide:x"),
}
