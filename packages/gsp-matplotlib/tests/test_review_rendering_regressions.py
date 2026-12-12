"""Behavior regressions for review-found Matplotlib rendering defects.

These tests inspect real raster pixels and real Matplotlib artist extents rather than
renderer kwargs: triangle seams, filled CROSS markers, automatic-layout guide containment
and consumed-layout plot-rectangle stability.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from conformance.p038_support import resolved_single_panel_fixture

import gsp
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    ColorbarGuide,
    ColorbarGuideStyle,
    ColorbarOrientation,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    LinearNormalize,
    LogicalPixelRect,
    MarkerShape,
    MarkerVisual,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PixelOrigin,
    PointVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    RenderTarget,
    View2D,
    VisualAttachment,
)
from gsp_matplotlib.protocol_renderer import render_protocol_scene_with_layout
from gsp_matplotlib.session import MatplotlibSession

_TOLERANCE_PX = 1.0


def _raster(figure: matplotlib.figure.Figure) -> np.ndarray:
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


def _pixel(image: np.ndarray, x: float, y: float) -> np.ndarray:
    """Return the RGBA pixel at Matplotlib display coordinates (origin bottom-left)."""
    height = image.shape[0]
    return image[height - 1 - int(np.floor(y)), int(np.floor(x))]


def _is_red(pixel: np.ndarray) -> bool:
    return bool(pixel[0] >= 250 and pixel[1] <= 5 and pixel[2] <= 5)


def _is_white(pixel: np.ndarray) -> bool:
    return bool(np.all(pixel[:3] >= 250))


# --------------------------------------------------------------------------------------
# (1) Neighboring opaque triangles must not show a background seam.
# --------------------------------------------------------------------------------------


def _jittered_triangle_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return a 6x6 vertex grid whose interior vertices are irregular (non pixel-aligned)."""
    n = 6
    axis = np.linspace(-0.8, 0.8, n)
    xs, ys = np.meshgrid(axis, axis)
    rng = np.random.RandomState(7)
    jitter = rng.uniform(-0.03, 0.03, size=(n, n, 2))
    jitter[0, :, :] = 0.0
    jitter[-1, :, :] = 0.0
    jitter[:, 0, :] = 0.0
    jitter[:, -1, :] = 0.0
    positions = np.stack([xs + jitter[..., 0], ys + jitter[..., 1]], axis=-1).reshape(-1, 2)
    triangles: list[int] = []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col
            b = a + 1
            c = a + n
            d = c + 1
            # Alternate the diagonal so shared edges take many orientations.
            if (row + col) % 2 == 0:
                triangles.extend((a, b, d, a, d, c))
            else:
                triangles.extend((a, b, c, b, d, c))
    return positions.astype(np.float32), np.asarray(triangles, dtype=np.uint32)


@pytest.mark.parametrize("size_px", [(200, 200), (237, 191)])
def test_opaque_neighboring_triangles_have_no_background_seam(size_px: tuple[int, int]) -> None:
    positions, indices = _jittered_triangle_grid()
    visual = PrimitiveVisual(
        id="visual:seam-triangles",
        topology=PrimitiveTopology.TRIANGLE_LIST,
        positions=positions,
        colors=np.array([255, 0, 0, 255], dtype=np.uint8),
        indices=indices,
    )
    view = View2D(id="view:seam", panel_id="panel:seam")
    result = render_protocol_scene_with_layout(
        visuals=(visual,),
        view=view,
        canvas_size=CanvasSize.pixel_exact(*size_px),
        panel_id=view.panel_id,
    )
    try:
        result.axes.set_axis_off()
        image = _raster(result.figure)
        transform = result.axes.transAxes
        # Strictly inside the mesh outline (vertices span [-0.8, 0.8] in plot NDC).
        lo, hi = (-0.7 + 1.0) / 2.0, (0.7 + 1.0) / 2.0
        x0, y0 = transform.transform((lo, lo))
        x1, y1 = transform.transform((hi, hi))
        checked = 0
        seam_pixels: list[tuple[int, int, tuple[int, ...]]] = []
        for y in range(int(np.ceil(y0)), int(np.floor(y1)) + 1):
            for x in range(int(np.ceil(x0)), int(np.floor(x1)) + 1):
                checked += 1
                pixel = _pixel(image, x, y)
                if not _is_red(pixel):
                    seam_pixels.append((x, y, tuple(int(v) for v in pixel)))
        assert checked > 5000
        assert seam_pixels == [], (
            f"{len(seam_pixels)} non-opaque interior pixels, e.g. {seam_pixels[:5]}"
        )
    finally:
        plt.close(result.figure)


# --------------------------------------------------------------------------------------
# (2) CROSS is a filled plus with finite arm width, honoring fill and stroke.
# --------------------------------------------------------------------------------------

_CROSS_DIAMETER_PX = 60.0


def _render_cross(
    *,
    fill: tuple[int, int, int, int],
    stroke: tuple[int, int, int, int],
    stroke_width: float,
) -> tuple[np.ndarray, tuple[float, float], plt.Figure]:
    visual = MarkerVisual(
        id="visual:cross",
        positions=np.array([[0.0, 0.0]], dtype=np.float32),
        shape=MarkerShape.CROSS,
        fill_colors=np.array([fill], dtype=np.uint8),
        sizes=_CROSS_DIAMETER_PX,
        stroke_color=np.array(stroke, dtype=np.uint8),
        stroke_width=stroke_width,
    )
    view = View2D(id="view:cross", panel_id="panel:cross")
    result = render_protocol_scene_with_layout(
        visuals=(visual,),
        view=view,
        canvas_size=CanvasSize.pixel_exact(200, 200),
        panel_id=view.panel_id,
    )
    result.axes.set_axis_off()
    image = _raster(result.figure)
    center = result.axes.transAxes.transform((0.5, 0.5))
    return image, (float(center[0]), float(center[1])), result.figure


def test_cross_marker_is_a_filled_plus_with_finite_arm_width() -> None:
    image, (cx, cy), figure = _render_cross(
        fill=(255, 0, 0, 255), stroke=(0, 0, 0, 0), stroke_width=1.0
    )
    try:
        d = _CROSS_DIAMETER_PX
        # Centre and both arm interiors are filled (a line-only '+' would leave the
        # off-axis arm samples white).
        assert _is_red(_pixel(image, cx, cy))
        for dx, dy in ((0.40, 0.08), (0.40, -0.08), (-0.40, 0.08), (0.08, 0.40), (-0.08, -0.40)):
            assert _is_red(_pixel(image, cx + dx * d, cy + dy * d)), (dx, dy)
        # Finite width: the notches between arms and the bounding-box corners stay empty.
        for dx, dy in ((0.35, 0.35), (-0.35, 0.35), (0.35, -0.35), (0.30, 0.25), (-0.30, -0.25)):
            assert _is_white(_pixel(image, cx + dx * d, cy + dy * d)), (dx, dy)
        # Fill area of a plus whose arms are 0.28 of the diameter (Datoviz marker.frag
        # shape 4): (2 * 0.28 - 0.28^2) d^2 = 0.4816 d^2, minus partially covered edges.
        red = int(np.count_nonzero((image[..., 0] >= 250) & (image[..., 1] <= 5)))
        assert 0.40 * d * d <= red <= 0.56 * d * d
        # Measure the arm away from its junction. Agg snaps boundaries to pixels;
        # allow two partially covered edge pixels around the 0.28 d arm width.
        column = image[:, int(np.floor(cx + 0.40 * d))]
        filled_width = np.count_nonzero((column[:, 0] >= 250) & (column[:, 1] <= 5))
        assert abs(filled_width - 0.28 * d) <= 2.0
        assert _is_white(_pixel(image, cx + 0.40 * d, cy + 0.20 * d))
    finally:
        plt.close(figure)


def test_cross_marker_keeps_distinct_fill_and_stroke() -> None:
    image, (cx, cy), figure = _render_cross(
        fill=(255, 0, 0, 255), stroke=(0, 0, 255, 255), stroke_width=4.0
    )
    try:
        d = _CROSS_DIAMETER_PX
        assert _is_red(_pixel(image, cx, cy))
        blue = (image[..., 2] >= 200) & (image[..., 0] <= 40) & (image[..., 1] <= 40)
        assert int(np.count_nonzero(blue)) > 4 * d  # an outline, not nothing
        # Stroke is on the outline: along the arm, the outer edge (arm half-width = 0.14 d)
        # is blue while the arm centreline stays fill-coloured.
        column = [
            _pixel(image, cx + 0.40 * d, cy + dy) for dy in np.arange(-0.25 * d, 0.25 * d, 1.0)
        ]
        assert any(p[2] >= 200 and p[0] <= 40 for p in column)
        assert any(_is_red(p) for p in column)
        # The stroke does not fill the notch between arms.
        assert _is_white(_pixel(image, cx + 0.35 * d, cy + 0.35 * d))
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("shape", "outer"),
    [
        (MarkerShape.DISC, 40.0),
        (MarkerShape.SQUARE, 40.0),
        (MarkerShape.DIAMOND, 40.0),
        (MarkerShape.THIN_DIAMOND, 40.0),
    ],
)
def test_marker_stroke_lies_inside_the_outline(shape: MarkerShape, outer: float) -> None:
    """GSP-VIS-008: ``sizes`` is the outer extent; a transparent fill stays hollow."""
    visual = MarkerVisual(
        id="visual:hollow",
        positions=np.array([[0.0, 0.0]], dtype=np.float32),
        shape=shape,
        fill_colors=np.array([[0, 0, 0, 0]], dtype=np.uint8),
        sizes=outer,
        stroke_color=np.array([255, 0, 0, 255], dtype=np.uint8),
        stroke_width=8.0,
    )
    view = View2D(id="view:hollow", panel_id="panel:hollow")
    result = render_protocol_scene_with_layout(
        visuals=(visual,),
        view=view,
        canvas_size=CanvasSize.pixel_exact(200, 200),
        panel_id=view.panel_id,
    )
    result.axes.set_axis_off()
    image = _raster(result.figure)
    try:
        red = (image[..., 0] >= 200) & (image[..., 1] <= 80) & (image[..., 2] <= 80)
        rows, columns = np.flatnonzero(red.any(1)), np.flatnonzero(red.any(0))
        # Outer painted extent equals ``sizes`` (antialiasing: one pixel either way).
        width = 0.6 * outer if shape is MarkerShape.THIN_DIAMOND else outer
        assert abs((columns.max() - columns.min() + 1) - width) <= 2.0
        assert abs((rows.max() - rows.min() + 1) - outer) <= 2.0
        # Hollow centre: the transparent fill leaves the background visible.
        center = result.axes.transAxes.transform((0.5, 0.5))
        assert _is_white(_pixel(image, float(center[0]), float(center[1])))
    finally:
        plt.close(result.figure)


def _render_marker_control(visual: MarkerVisual) -> tuple[np.ndarray, np.ndarray]:
    view = View2D(id="view:stroke", panel_id="panel:stroke")
    result = render_protocol_scene_with_layout(
        visuals=(visual,),
        view=view,
        canvas_size=CanvasSize.pixel_exact(200, 200),
        panel_id=view.panel_id,
    )
    try:
        result.axes.set_axis_off()
        return _raster(result.figure), result.axes.transAxes.transform((0.5, 0.5))
    finally:
        plt.close(result.figure)


@pytest.mark.parametrize(
    ("shape", "diameter", "width"),
    [
        (MarkerShape.THIN_DIAMOND, 10.0, 6.0),
        (MarkerShape.THIN_DIAMOND, 40.0, 11.0),
        (MarkerShape.DIAMOND, 40.0, 15.0),
        (MarkerShape.SQUARE, 40.0, 20.0),
        (MarkerShape.DISC, 40.0, 44.0),
    ],
)
def test_saturated_marker_paints_outer_path_once(shape, diameter, width):
    from dataclasses import replace

    # A translucent stroke makes any second pass or leaking blue fill visible.
    stroke = np.array([255, 0, 0, 128], dtype=np.uint8)
    visual = MarkerVisual(
        id="visual:saturated",
        positions=np.zeros((1, 2), dtype=np.float32),
        shape=shape,
        sizes=diameter,
        angle=0.25,
        fill_colors=np.array([[0, 0, 255, 255]], dtype=np.uint8),
        stroke_color=stroke,
        stroke_width=width,
    )
    reference = replace(visual, stroke_width=0.0, fill_colors=stroke[None, :])
    image, _ = _render_marker_control(visual)
    assert np.min(image[..., 1]) < 150
    np.testing.assert_array_equal(image, _render_marker_control(reference)[0])


@pytest.mark.parametrize("saturated_last", [False, True])
def test_mixed_saturated_markers_keep_painter_order(saturated_last):
    # Both items share their centre. The larger square still has a blue interior.
    shapes = (MarkerShape.THIN_DIAMOND, MarkerShape.SQUARE)
    sizes = np.array([20.0, 60.0], dtype=np.float32)
    visual = MarkerVisual(
        id="visual:mixed",
        positions=np.zeros((2, 2), dtype=np.float32),
        shape=shapes[::-1] if saturated_last else shapes,
        sizes=sizes[::-1] if saturated_last else sizes,
        fill_colors=np.tile(np.array([0, 0, 255, 255], dtype=np.uint8), (2, 1)),
        stroke_color=np.array([255, 0, 0, 255], dtype=np.uint8),
        stroke_width=12.0,
    )
    image, (cx, cy) = _render_marker_control(visual)
    expected = [255, 0, 0] if saturated_last else [0, 0, 255]
    np.testing.assert_array_equal(_pixel(image, cx, cy)[:3], expected)
    np.testing.assert_array_equal(_pixel(image, cx + 15, cy)[:3], [0, 0, 255])


# --------------------------------------------------------------------------------------
# (3) Automatic layout keeps complete guides inside panel/figure bounds.
# --------------------------------------------------------------------------------------


def _scale() -> ColorScale:
    return ColorScale(
        id="scale:review",
        colormap=ColorMapRef(ColorMapId.VIRIDIS),
        normalize=LinearNormalize(vmin=0.0, vmax=1000.0),
    )


def _assert_inside_panel(
    figure: matplotlib.figure.Figure,
    panel_rect: LogicalPixelRect,
    origin: PixelOrigin,
    logical_size: tuple[float, float],
    boxes: dict[str, matplotlib.transforms.Bbox],
) -> None:
    sx = figure.bbox.width / logical_size[0]
    sy = figure.bbox.height / logical_size[1]
    left = panel_rect.x * sx
    right = (panel_rect.x + panel_rect.width) * sx
    if origin is PixelOrigin.TOP_LEFT:
        top = figure.bbox.height - panel_rect.y * sy
        bottom = figure.bbox.height - (panel_rect.y + panel_rect.height) * sy
    else:
        bottom = panel_rect.y * sy
        top = (panel_rect.y + panel_rect.height) * sy
    for name, box in boxes.items():
        assert box.x0 >= left - _TOLERANCE_PX, (name, "left", box.x0, left)
        assert box.x1 <= right + _TOLERANCE_PX, (name, "right", box.x1, right)
        assert box.y0 >= bottom - _TOLERANCE_PX, (name, "bottom", box.y0, bottom)
        assert box.y1 <= top + _TOLERANCE_PX, (name, "top", box.y1, top)
        assert box.x0 >= -_TOLERANCE_PX and box.x1 <= figure.bbox.width + _TOLERANCE_PX, name
        assert box.y0 >= -_TOLERANCE_PX and box.y1 <= figure.bbox.height + _TOLERANCE_PX, name


@pytest.mark.parametrize("size_px", [(320, 240), (640, 480), (900, 400)])
@pytest.mark.parametrize(
    "orientation", [ColorbarOrientation.VERTICAL, ColorbarOrientation.HORIZONTAL]
)
def test_automatic_layout_keeps_complete_colorbar_inside_panel(
    size_px: tuple[int, int], orientation: ColorbarOrientation
) -> None:
    scale = _scale()
    view = View2D(id="view:cbar", panel_id="panel:cbar")
    guide = ColorbarGuide(
        id="guide:cbar",
        panel_id=view.panel_id,
        color_scale_id=scale.id,
        orientation=orientation,
        label="Long colorbar label (units)",
        ticks=(0.0, 250.0, 500.0, 750.0, 1000.0),
        tick_labels=("zero", "250.0", "500.0", "750.0", "one thousand"),
        style=ColorbarGuideStyle(),
    )
    axis_guides = (
        AxisGuide("guide:cbar-x", view.id, AxisDimension.X, AxisSide.BOTTOM, label_text="X axis"),
        AxisGuide("guide:cbar-y", view.id, AxisDimension.Y, AxisSide.LEFT, label_text="Y axis"),
    )
    result = render_protocol_scene_with_layout(
        visuals=(),
        view=view,
        axis_guides=axis_guides,
        colorbar_guides=(guide,),
        color_scales={scale.id: scale},
        canvas_size=CanvasSize.pixel_exact(*size_px),
        panel_id=view.panel_id,
    )
    try:
        figure = result.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        (cax,) = [axes for axes in figure.axes if axes.get_gid() == guide.id]
        label = cax.yaxis.label if orientation is ColorbarOrientation.VERTICAL else cax.xaxis.label
        assert label.get_text() == guide.label
        tick_axis = cax.yaxis if orientation is ColorbarOrientation.VERTICAL else cax.xaxis
        tick_texts = [t.get_text() for t in tick_axis.get_ticklabels() if t.get_text()]
        assert "one thousand" in tick_texts

        boxes = {
            "plot": result.axes.get_tightbbox(renderer),
            "colorbar": cax.get_tightbbox(renderer),
            "colorbar-label": label.get_window_extent(renderer),
        }
        for tick_label in tick_axis.get_ticklabels():
            if tick_label.get_text():
                boxes[f"tick:{tick_label.get_text()}"] = tick_label.get_window_extent(renderer)
        snapshot = result.layout_snapshot
        _assert_inside_panel(
            figure,
            snapshot.only_panel().panel_rect_px,
            snapshot.render_target.pixel_origin,
            (snapshot.render_target.logical_width_px, snapshot.render_target.logical_height_px),
            boxes,
        )
        # The colorbar must not overlap the plot area it annotates.
        plot_box = result.axes.get_window_extent(renderer)
        ramp_box = cax.get_window_extent(renderer)
        assert (
            ramp_box.x0 >= plot_box.x1 - _TOLERANCE_PX or ramp_box.y1 <= plot_box.y0 + _TOLERANCE_PX
        )
    finally:
        plt.close(result.figure)


@pytest.mark.parametrize("size_px", [(400, 300), (800, 600)])
def test_automatic_multi_panel_axis_labels_stay_inside_their_panels(
    size_px: tuple[int, int],
) -> None:
    panel_ids = ("panel:tl", "panel:tr", "panel:bl", "panel:br")
    panels = tuple(Panel(panel_id) for panel_id in panel_ids)
    rects = (
        NormalizedRenderTargetRect(0.0, 0.0, 0.5, 0.5),
        NormalizedRenderTargetRect(0.5, 0.0, 0.5, 0.5),
        NormalizedRenderTargetRect(0.0, 0.5, 0.5, 0.5),
        NormalizedRenderTargetRect(0.5, 0.5, 0.5, 0.5),
    )
    views = tuple(
        View2D(id=f"view:{name}", panel_id=panel_id)
        for name, panel_id in zip(("tl", "tr", "bl", "br"), panel_ids, strict=True)
    )
    visuals = tuple(
        PointVisual(
            id=f"visual:{view.id}",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
            sizes=8.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for view in views
    )
    guides = tuple(
        guide
        for view in views
        for guide in (
            AxisGuide(
                f"guide:{view.id}:x",
                view.id,
                AxisDimension.X,
                AxisSide.BOTTOM,
                label_text="horizontal axis",
            ),
            AxisGuide(
                f"guide:{view.id}:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                label_text="value",
            ),
        )
    )
    scene = gsp.Scene(
        id="scene:review-multi",
        panels=panels,
        panel_layout=ExplicitPanelLayoutV1(
            tuple(PanelPlacement(pid, rect) for pid, rect in zip(panel_ids, rects, strict=True))
        ),
        visuals=visuals,
        views2d=views,
        attachments=tuple(
            VisualAttachment(visual.id, view.panel_id, view.id)
            for visual, view in zip(visuals, views, strict=True)
        ),
        axis_guides=guides,
        canvas_size=CanvasSize.pixel_exact(*size_px),
    )
    session = MatplotlibSession(request=SessionRequest())
    try:
        result = session.render(scene)
        figure = result.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        snapshot = result.layout_snapshot
        for panel_id in panel_ids:
            axes = result.axes_for_panel(panel_id)
            boxes = {
                "plot": axes.get_tightbbox(renderer),
                "xlabel": axes.xaxis.label.get_window_extent(renderer),
                "ylabel": axes.yaxis.label.get_window_extent(renderer),
            }
            assert axes.get_xlabel() == "horizontal axis"
            assert axes.get_ylabel() == "value"
            _assert_inside_panel(
                figure,
                snapshot.panel(panel_id).panel_rect_px,
                snapshot.render_target.pixel_origin,
                (
                    snapshot.render_target.logical_width_px,
                    snapshot.render_target.logical_height_px,
                ),
                boxes,
            )
    finally:
        session.close()


# --------------------------------------------------------------------------------------
# (3b) A supplied (consumed) layout is authoritative and never silently adjusted.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("origin", [PixelOrigin.TOP_LEFT, PixelOrigin.BOTTOM_LEFT])
def test_consumed_layout_plot_rect_is_not_changed_by_overflowing_guides(
    origin: PixelOrigin,
) -> None:
    view = View2D(id="view:consumed-stable", panel_id="panel:consumed-stable")
    plot_rect = LogicalPixelRect(24, 18, 752, 564)  # leaves almost no room for guides
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:consumed-stable",
        render_target=RenderTarget(800, 600, pixel_origin=origin),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=plot_rect,
        view_id=view.id,
    )
    guides = (
        AxisGuide(
            "guide:consumed-stable-x",
            view.id,
            AxisDimension.X,
            AxisSide.BOTTOM,
            label_text="An overflowing horizontal axis label",
        ),
        AxisGuide(
            "guide:consumed-stable-y",
            view.id,
            AxisDimension.Y,
            AxisSide.LEFT,
            label_text="An overflowing vertical axis label",
        ),
    )
    result = render_protocol_scene_with_layout(
        visuals=(), view=view, axis_guides=guides, layout_snapshot=layout
    )
    try:
        assert result.layout_was_consumed
        assert result.layout_snapshot is layout
        assert result.layout_snapshot.only_panel().plot_rect_px == plot_rect

        def _extent() -> tuple[float, float, float, float]:
            box = result.axes.get_window_extent()
            return (box.x0, box.y0, box.width, box.height)

        expected_bottom = 600.0 - 18.0 - 564.0 if origin is PixelOrigin.TOP_LEFT else 18.0
        expected = (24.0, expected_bottom, 752.0, 564.0)
        assert _extent() == pytest.approx(expected)
        # Later draws (e.g. save/refresh) must not run an adapter-side re-layout either.
        result.figure.canvas.draw()
        result.figure.canvas.draw()
        assert _extent() == pytest.approx(expected)
        assert result.layout_snapshot.only_panel().plot_rect_px == plot_rect
    finally:
        plt.close(result.figure)


# --------------------------------------------------------------------------------------
# (4) Translucent uniform 2D triangle meshes apply alpha once, including shared edges,
#     while genuinely overlapping triangles still blend once per covering layer.
# --------------------------------------------------------------------------------------

# The scientific-grid uncertainty band color.
_BAND_RGBA = (35, 110, 225, 100)
_BLEND_TOLERANCE = 3.0


def _over_white(color: tuple[int, int, int, int], layers: int) -> np.ndarray:
    alpha = color[3] / 255.0
    rgb = np.full(3, 255.0)
    for _ in range(layers):
        rgb = alpha * np.asarray(color[:3], dtype=np.float64) + (1.0 - alpha) * rgb
    return rgb


def _render_triangles(
    positions: list[tuple[float, float]] | np.ndarray,
    *,
    topology: PrimitiveTopology = PrimitiveTopology.TRIANGLE_LIST,
    indices: np.ndarray | None = None,
    color: tuple[int, int, int, int] | np.ndarray = _BAND_RGBA,
    size_px: tuple[int, int] = (200, 200),
) -> tuple[np.ndarray, matplotlib.transforms.Transform, plt.Figure]:
    visual = PrimitiveVisual(
        id="visual:translucent-triangles",
        topology=topology,
        positions=np.asarray(positions, dtype=np.float32),
        colors=np.array(color, dtype=np.uint8),
        indices=indices,
    )
    view = View2D(id="view:translucent", panel_id="panel:translucent")
    result = render_protocol_scene_with_layout(
        visuals=(visual,),
        view=view,
        canvas_size=CanvasSize.pixel_exact(*size_px),
        panel_id=view.panel_id,
    )
    result.axes.set_axis_off()
    image = _raster(result.figure)
    return image, result.axes.transAxes, result.figure


def _ndc_to_display(transform: matplotlib.transforms.Transform, x: float, y: float) -> np.ndarray:
    return np.asarray(transform.transform(((x + 1.0) / 2.0, (y + 1.0) / 2.0)), dtype=np.float64)


def _assert_box_blend(
    image: np.ndarray,
    transform: matplotlib.transforms.Transform,
    ndc_box: tuple[float, float, float, float],
    expected: np.ndarray,
    *,
    inset_px: int = 2,
) -> int:
    """Assert every pixel strictly inside an NDC box has the expected RGB; return count."""
    x0, y0 = _ndc_to_display(transform, ndc_box[0], ndc_box[1])
    x1, y1 = _ndc_to_display(transform, ndc_box[2], ndc_box[3])
    bad: list[tuple[int, int, tuple[int, ...]]] = []
    checked = 0
    for y in range(int(np.ceil(y0)) + inset_px, int(np.floor(y1)) - inset_px + 1):
        for x in range(int(np.ceil(x0)) + inset_px, int(np.floor(x1)) - inset_px + 1):
            checked += 1
            pixel = _pixel(image, x, y)
            if np.any(np.abs(pixel[:3].astype(np.float64) - expected) > _BLEND_TOLERANCE):
                bad.append((x, y, tuple(int(v) for v in pixel)))
    assert checked > 0
    assert bad == [], (
        f"{len(bad)}/{checked} pixels differ from {expected.round(1).tolist()}, e.g. {bad[:5]}"
    )
    return checked


def _square_triangles(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """Two triangles sharing the (x0, y0)-(x1, y1) diagonal, vertices repeated."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]


def test_translucent_square_shared_diagonal_applies_alpha_once() -> None:
    image, transform, figure = _render_triangles(_square_triangles(-0.6, -0.6, 0.6, 0.6))
    try:
        single = _over_white(_BAND_RGBA, 1)
        assert _assert_box_blend(image, transform, (-0.6, -0.6, 0.6, 0.6), single) > 5000
        # The diagonal itself, sampled explicitly, carries no darker stripe.
        for t in np.linspace(-0.5, 0.5, 21):
            x, y = _ndc_to_display(transform, float(t), float(t))
            pixel = _pixel(image, x, y)
            assert np.all(np.abs(pixel[:3].astype(np.float64) - single) <= _BLEND_TOLERANCE), (
                t,
                pixel,
            )
    finally:
        plt.close(figure)


def _band_columns() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(-0.8, 0.8, 13)
    lower = -0.25 + 0.2 * np.sin(2.5 * xs)
    upper = lower + 0.35 + 0.05 * np.cos(3.0 * xs)
    return xs, lower, upper


@pytest.mark.parametrize(
    "topology", [PrimitiveTopology.TRIANGLE_LIST, PrimitiveTopology.TRIANGLE_STRIP]
)
@pytest.mark.parametrize("size_px", [(200, 200), (237, 191)])
def test_translucent_band_interior_applies_alpha_once(
    topology: PrimitiveTopology, size_px: tuple[int, int]
) -> None:
    xs, lower, upper = _band_columns()
    positions: list[tuple[float, float]] = []
    if topology is PrimitiveTopology.TRIANGLE_STRIP:
        for x, lo, hi in zip(xs, lower, upper, strict=True):
            positions.extend(((x, lo), (x, hi)))
    else:
        for k in range(xs.shape[0] - 1):
            a, b = (xs[k], lower[k]), (xs[k + 1], lower[k + 1])
            c, d = (xs[k + 1], upper[k + 1]), (xs[k], upper[k])
            positions.extend((a, b, c, a, c, d))
    image, transform, figure = _render_triangles(positions, topology=topology, size_px=size_px)
    try:
        single = _over_white(_BAND_RGBA, 1)
        inverse = transform.inverted()
        left = _ndc_to_display(transform, float(xs[0]), 0.0)[0]
        right = _ndc_to_display(transform, float(xs[-1]), 0.0)[0]
        bad: list[tuple[int, int, tuple[int, ...]]] = []
        checked = 0
        for x in range(int(np.ceil(left)) + 2, int(np.floor(right)) - 1):
            ndc_x = float(inverse.transform((x, 0.0))[0]) * 2.0 - 1.0
            lo = float(np.interp(ndc_x, xs, lower))
            hi = float(np.interp(ndc_x, xs, upper))
            y_lo = _ndc_to_display(transform, ndc_x, lo)[1]
            y_hi = _ndc_to_display(transform, ndc_x, hi)[1]
            for y in range(int(np.ceil(y_lo)) + 2, int(np.floor(y_hi)) - 1):
                checked += 1
                pixel = _pixel(image, x, y)
                if np.any(np.abs(pixel[:3].astype(np.float64) - single) > _BLEND_TOLERANCE):
                    bad.append((x, y, tuple(int(v) for v in pixel)))
        assert checked > 1000
        assert bad == [], f"{len(bad)}/{checked} interior pixels are not single-blended: {bad[:5]}"
        # Outside the band stays background.
        x, y = _ndc_to_display(transform, 0.0, 0.85)
        assert _is_white(_pixel(image, x, y))
    finally:
        plt.close(figure)


def test_translucent_irregular_grid_interior_applies_alpha_once() -> None:
    positions, indices = _jittered_triangle_grid()
    image, transform, figure = _render_triangles(positions, indices=indices, size_px=(237, 191))
    try:
        single = _over_white(_BAND_RGBA, 1)
        assert _assert_box_blend(image, transform, (-0.7, -0.7, 0.7, 0.7), single) > 5000
    finally:
        plt.close(figure)


def test_disconnected_overlapping_translucent_squares_still_double_blend() -> None:
    positions = _square_triangles(-0.6, -0.6, 0.2, 0.2) + _square_triangles(-0.2, -0.2, 0.6, 0.6)
    image, transform, figure = _render_triangles(positions)
    try:
        single = _over_white(_BAND_RGBA, 1)
        double = _over_white(_BAND_RGBA, 2)
        assert np.max(np.abs(single - double)) > 20.0  # distinguishable levels
        # Overlap blends twice and uniformly, including where both diagonals cross.
        assert _assert_box_blend(image, transform, (-0.2, -0.2, 0.2, 0.2), double) > 200
        # Each square's own diagonal, outside the overlap, is blended once.
        _assert_box_blend(image, transform, (-0.45, -0.45, -0.35, -0.35), single, inset_px=0)
        _assert_box_blend(image, transform, (0.35, 0.35, 0.45, 0.45), single, inset_px=0)
        _assert_box_blend(image, transform, (-0.6, -0.6, -0.2, 0.2), single)
        _assert_box_blend(image, transform, (0.2, -0.2, 0.6, 0.6), single)
    finally:
        plt.close(figure)


def test_duplicated_translucent_triangles_still_double_blend() -> None:
    square = _square_triangles(-0.6, -0.6, 0.6, 0.6)
    image, transform, figure = _render_triangles(square + square)
    try:
        double = _over_white(_BAND_RGBA, 2)
        # Same-side shared edges are not merged: both layers remain (off-diagonal check).
        _assert_box_blend(image, transform, (-0.55, 0.1, -0.1, 0.55), double)
        _assert_box_blend(image, transform, (0.1, -0.55, 0.55, -0.1), double)
    finally:
        plt.close(figure)


def test_self_overlapping_translucent_fan_still_double_blends() -> None:
    # A connected, edge-manifold fan winding twice around its center: every internal
    # edge is shared on opposite sides, but the component covers the center region twice.
    directions = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    ring = [
        (directions[k % 4][0] * (0.5 + 0.04 * k), directions[k % 4][1] * (0.5 + 0.04 * k))
        for k in range(9)
    ]
    positions = [p for k in range(8) for p in ((0.0, 0.0), ring[k], ring[k + 1])]
    image, transform, figure = _render_triangles(positions)
    try:
        double = _over_white(_BAND_RGBA, 2)
        _assert_box_blend(image, transform, (0.08, 0.08, 0.2, 0.2), double)
        _assert_box_blend(image, transform, (-0.2, -0.2, -0.08, -0.08), double)
    finally:
        plt.close(figure)


def _triangle_collection(figure: plt.Figure) -> matplotlib.collections.Collection:
    (collection,) = [
        c
        for axes in figure.axes
        for c in axes.collections
        if c.get_gid() == "visual:translucent-triangles"
    ]
    return collection


def test_opaque_square_keeps_seam_free_per_triangle_rendering() -> None:
    image, transform, figure = _render_triangles(
        _square_triangles(-0.6, -0.6, 0.6, 0.6), color=(255, 0, 0, 255)
    )
    try:
        _assert_box_blend(image, transform, (-0.6, -0.6, 0.6, 0.6), np.array([255.0, 0.0, 0.0]))
        assert len(_triangle_collection(figure).get_paths()) == 2
    finally:
        plt.close(figure)


def test_varied_color_translucent_triangles_keep_their_own_colors() -> None:
    red, blue = (255, 0, 0, 100), (0, 0, 255, 100)
    colors = np.array([red, red, red, blue, blue, blue], dtype=np.uint8)
    image, transform, figure = _render_triangles(
        _square_triangles(-0.6, -0.6, 0.6, 0.6),
        color=colors,
    )
    try:
        # Not regrouped: each triangle keeps its color (checked away from the diagonal).
        assert len(_triangle_collection(figure).get_paths()) == 2
        _assert_box_blend(image, transform, (0.1, -0.55, 0.55, -0.1), _over_white(red, 1))
        _assert_box_blend(image, transform, (-0.55, 0.1, -0.1, 0.55), _over_white(blue, 1))
    finally:
        plt.close(figure)
