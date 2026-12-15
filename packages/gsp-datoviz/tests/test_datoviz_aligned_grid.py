"""GSP-VIEW-011: Datoviz realizes aligned panel grids with native aligned reserves."""

from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    LAYOUT_ALIGNED_RESERVES_CAPABILITY,
    AlignedPanelGridV1,
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    GridPlotMargins,
    LegendEntry,
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    NormalizedRenderTargetRect,
    Panel,
    PanelGridCell,
    PanelPlacement,
    PathVisual,
    TextVisual,
    TickDirection,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_datoviz._aligned_grid import (
    ALIGNED_GRID_ADAPTATION,
    ALIGNED_GRID_NATIVE_API,
    ALIGNED_GRID_NATIVE_CONSTANTS,
    aligned_grid_ready,
    require_aligned_grid_api,
)
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.guides import tick_direction_ready
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def _fake_dvz(**missing: bool) -> SimpleNamespace:
    names = {name: (lambda *args: 0) for name in ALIGNED_GRID_NATIVE_API}
    names.update({name: 1 for name in ALIGNED_GRID_NATIVE_CONSTANTS})
    for name in missing:
        names.pop(name)
    return SimpleNamespace(**names)


def test_probe_needs_every_contract_symbol():
    assert aligned_grid_ready(_fake_dvz())
    assert not aligned_grid_ready(None)
    assert not aligned_grid_ready(_fake_dvz(dvz_grid_set_align=True))
    assert not aligned_grid_ready(_fake_dvz(dvz_panel_set_plot_aspect=True))


def test_layout_with_grids_is_refused_without_the_native_solver():
    layout = _layout(_grid())
    with pytest.raises(DatovizV04Unsupported, match="GSP_LAYOUT_ALIGNED_GRID_UNSUPPORTED"):
        require_aligned_grid_api(_fake_dvz(dvz_grid_set_align=True), layout)
    require_aligned_grid_api(_fake_dvz(dvz_grid_set_align=True), layout.without_aligned_grids())


def test_capability_follows_the_runtime_api():

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    expected = aligned_grid_ready(datoviz)
    assert caps.supports_extension(LAYOUT_ALIGNED_RESERVES_CAPABILITY) == expected
    assert not gsp_capability_snapshot_from_datoviz(
        None, dvz=_fake_dvz(dvz_grid_set_align=True)
    ).supports_extension(LAYOUT_ALIGNED_RESERVES_CAPABILITY)


def _grid(**kw) -> AlignedPanelGridV1:
    return AlignedPanelGridV1(
        2, 1, (PanelGridCell("panel:a", 0, 0), PanelGridCell("panel:b", 1, 0)), **kw
    )


def _layout(*grids: AlignedPanelGridV1) -> ExplicitPanelLayoutV1:
    return ExplicitPanelLayoutV1(
        (
            PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 0.5)),
            PanelPlacement("panel:b", NormalizedRenderTargetRect(0.0, 0.5, 1.0, 0.5)),
        ),
        aligned_grids=grids,
    )


def _scene(
    grid: AlignedPanelGridV1 | None,
    *,
    y_ranges=((0.0, 1.0), (0.0, 123456.0)),
    labels=(True, True),
    y_labels=(True, True),
    y_titles=("value", "value"),
    legend: bool = False,
    extra_visuals=(),
    y_style: AxisGuideStyle | None = None,
    x_style: AxisGuideStyle | None = None,
) -> Scene:
    views, guides, visuals, attachments = [], [], [], []
    for index, (name, y_range) in enumerate(zip(("a", "b"), y_ranges)):
        view = View2D(f"view:{name}", f"panel:{name}", x_range=(0.0, 1.0), y_range=y_range)
        views.append(view)
        guides += [
            AxisGuide(
                f"guide:{name}:x",
                view.id,
                AxisDimension.X,
                AxisSide.BOTTOM,
                tick_labels_visible=labels[index],
                style=x_style or AxisGuideStyle(),
            ),
            AxisGuide(
                f"guide:{name}:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                label_text=y_titles[index],
                tick_labels_visible=y_labels[index],
                style=y_style or AxisGuideStyle(),
            ),
        ]
        line = PathVisual(
            f"visual:{name}",
            np.asarray([[0.0, y_range[0]], [1.0, y_range[1]]]),
            (2,),
            np.asarray([[0, 0, 255, 255]], dtype=np.uint8),
            2.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        visuals.append(line)
        attachments.append(VisualAttachment(line.id, view.panel_id, view.id))
    for visual, panel in extra_visuals:
        visuals.append(visual)
        view_id = None if visual.coordinate_space is CoordinateSpace.NDC else f"view:{panel[-1]}"
        attachments.append(VisualAttachment(visual.id, panel, view_id))
    legends = ()
    if legend:
        legends = (
            LegendGuide(
                "legend:a",
                "panel:a",
                (
                    LegendEntry(
                        "line a",
                        LegendHandle(LegendHandleKind.LINE, rgba=(0, 0, 1, 1), width_px=2.0),
                        ("visual:a",),
                    ),
                ),
            ),
        )
    layout = _layout(grid) if grid is not None else _layout()
    return Scene(
        "scene:aligned",
        (Panel("panel:a"), Panel("panel:b")),
        layout,
        visuals=tuple(visuals),
        views2d=tuple(views),
        attachments=tuple(attachments),
        axis_guides=tuple(guides),
        legend_guides=legends,
        canvas_size=CanvasSize.pixel_exact(480, 360),
    )


def _plot_rects(session) -> dict[str, tuple[float, float, float, float]]:
    renderer = session._renderers[-1]
    dvz = renderer.dvz
    out = {}
    for panel_id in renderer._panel_states:
        renderer.activate_panel(panel_id)
        snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
        info = dvz.DvzPanelFrameInfo()
        assert dvz.dvz_panel_frame_info(snapshot, ctypes.byref(info))
        rect = info.plot_rect_px
        out[panel_id] = (float(rect.x), float(rect.y), float(rect.width), float(rect.height))
        dvz.dvz_panel_frame_unref(snapshot)
    return out


def _render(scene: Scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    handle = session.render(scene)
    handle.capture_png_bytes()
    return session


def _require_native():
    import datoviz

    if not aligned_grid_ready(datoviz):
        pytest.skip("Datoviz wheel lacks aligned grid reserves")


@native
def test_plots_share_column_edges_with_unequal_tick_label_widths():
    _require_native()
    session = _render(_scene(_grid()))
    try:
        rects = _plot_rects(session)
        a, b = rects["panel:a"], rects["panel:b"]
        assert abs(a[0] - b[0]) < 0.5 and abs(a[2] - b[2]) < 0.5
        assert ALIGNED_GRID_ADAPTATION in session.diagnostics
    finally:
        session.close()
    # Per-panel reserves differ when one panel has no y label; the grid aligns them.
    for grid, aligned in ((None, False), (_grid(), True)):
        session = _render(_scene(grid, y_titles=("value", None)))
        try:
            rects = _plot_rects(session)
            same = abs(rects["panel:a"][0] - rects["panel:b"][0]) < 0.5
            assert same is aligned
        finally:
            session.close()


@pytest.mark.parametrize("device_scale", [1, 2])
def test_script_set_margins_bound_only_outer_edges(device_scale):
    from gsp_datoviz._aligned_grid import _grid_margins_px, _min_reserve_px

    renderer = SimpleNamespace(
        width=480 * device_scale,
        height=360 * device_scale,
        resolved_canvas=SimpleNamespace(host_logical_width=480, host_logical_height=360),
        _native_theme_scale=lambda: 1.0,
    )
    grid = _grid(min_plot_margins=GridPlotMargins(left=0.3, right=0.1, top=0.2, bottom=0.25))
    left, right, top, bottom = _grid_margins_px(renderer, grid)
    upper = _min_reserve_px(renderer, grid, grid.cells[0])
    lower = _min_reserve_px(renderer, grid, grid.cells[1])
    # Both rows touch the left and right edges; only the upper the top, the lower the bottom.
    assert upper == pytest.approx((144.0 - left, 48.0 - right, 72.0 - top, 0.0))
    assert lower == pytest.approx((144.0 - left, 48.0 - right, 0.0, 90.0 - bottom))
    # A bound inside the outer padding adds nothing.
    tiny = _grid(min_plot_margins=GridPlotMargins(left=0.001))
    assert _min_reserve_px(renderer, tiny, tiny.cells[0])[0] == 0.0


@native
def test_offset_grid_and_script_margins_keep_their_logical_rectangles_at_hidpi():
    from dataclasses import replace

    _require_native()
    grid = _grid(
        region=NormalizedRenderTargetRect(0.1, 0.15, 0.65, 0.7),
        min_plot_margins=GridPlotMargins(left=0.25, top=0.2, bottom=0.1),
    )
    scene = _scene(grid)
    rectangles = []
    for scale in (1, 2):
        session = _render(
            replace(
                scene,
                canvas_size=CanvasSize.host_logical_px(480, 360).with_requested_device_scale(scale),
            )
        )
        try:
            rectangles.append(_plot_rects(session))
        finally:
            session.close()
    for panel in rectangles[0]:
        assert rectangles[1][panel] == pytest.approx(rectangles[0][panel], abs=0.01)


@native
def test_script_set_margins_are_a_lower_bound_for_plot_edges():
    _require_native()
    free = _render(_scene(_grid()))
    try:
        measured = _plot_rects(free)
    finally:
        free.close()
    margins = GridPlotMargins(left=0.4, right=0.2, top=0.15, bottom=0.2)
    bound = _render(_scene(_grid(min_plot_margins=margins)))
    try:
        rects = _plot_rects(bound)
    finally:
        bound.close()
    a, b = rects["panel:a"], rects["panel:b"]
    # The script-set edges hold where they exceed the measured guide bands ...
    assert measured["panel:a"][0] < 0.4 * 480 - 10
    for x, _, w, _ in (a, b):
        assert x == pytest.approx(0.4 * 480, abs=1.0)
        assert x + w == pytest.approx(0.8 * 480, abs=1.0)
    assert a[1] == pytest.approx(0.15 * 360, abs=1.0)
    assert b[1] + b[3] == pytest.approx(0.8 * 360, abs=1.0)
    # ... the columns stay aligned, and the inner row boundary is not bounded.
    assert abs(a[0] - b[0]) < 0.5
    assert b[1] - (a[1] + a[3]) == pytest.approx(
        measured["panel:b"][1] - (measured["panel:a"][1] + measured["panel:a"][3]), abs=1.0
    )
    # A bound smaller than the measured band leaves the measured edge (lower bound only).
    small = _render(_scene(_grid(min_plot_margins=GridPlotMargins(left=0.02))))
    try:
        assert _plot_rects(small)["panel:a"][0] == pytest.approx(measured["panel:a"][0], abs=0.5)
    finally:
        small.close()


@native
def test_zero_gap_hidden_inner_labels_leave_one_spine_width():
    _require_native()
    # No end tick labels and inward ticks on the shared edge: only the upper x spine
    # separates the plots.
    inward = AxisGuideStyle(tick_direction=TickDirection.IN)
    session = _render(
        _scene(_grid(), labels=(False, True), y_labels=(False, False), x_style=inward)
    )
    try:
        rects = _plot_rects(session)
        a, b = rects["panel:a"], rects["panel:b"]
        gap = b[1] - (a[1] + a[3])
        # The upper panel's x spine sits on the shared edge: plots are one spine apart.
        assert 0.5 <= gap <= 3.0
    finally:
        session.close()


@native
def test_zero_gap_outward_ticks_take_their_length():
    import datoviz

    _require_native()
    if not tick_direction_ready(datoviz):
        pytest.skip("Datoviz wheel draws every tick inward")
    # Matplotlib lets ganged outward ticks overlap the next plot; native aligned bands
    # reserve the outward tick extent (a held-preview limitation of GSP-VIEW-011).
    session = _render(_scene(_grid(), labels=(False, True), y_labels=(False, False)))
    try:
        rects = _plot_rects(session)
        a, b = rects["panel:a"], rects["panel:b"]
        assert 3.0 < b[1] - (a[1] + a[3]) <= 10.0
    finally:
        session.close()


@native
def test_legend_is_placed_against_the_solved_plot_rectangle():
    _require_native()
    session = _render(_scene(_grid(), legend=True))
    try:
        renderer = session._renderers[-1]
        box = renderer.legend_handles["legend:a"]["box"]
        rects = _plot_rects(session)
        renderer.activate_panel("panel:a")
        dvz = renderer.dvz
        snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
        info = dvz.DvzPanelFrameInfo()
        dvz.dvz_panel_frame_info(snapshot, ctypes.byref(info))
        panel_x = float(info.panel_rect_px.x)
        dvz.dvz_panel_frame_unref(snapshot)
        plot_x, _, plot_w, _ = rects["panel:a"]
        # Upper right: the box ends inside the final plot rectangle, near its right edge.
        right = panel_x + box.x + box.width
        assert plot_x + plot_w - 40.0 < right <= plot_x + plot_w
    finally:
        session.close()


@native
def test_legend_at_device_scale_two_stays_in_the_logical_plot_rectangle():
    # Before the first frame Datoviz resolves panels at framebuffer size with unit
    # device scale; the legend is placed after one emitted frame instead.
    from dataclasses import replace

    scene = _scene(None, legend=True)
    scene = replace(scene, canvas_size=scene.canvas_size.with_requested_device_scale(2.0))
    session = _render(scene)
    try:
        renderer = session._renderers[-1]
        box = renderer.legend_handles["legend:a"]["box"]
        plot_x, plot_y, plot_w, plot_h = _plot_rects(session)["panel:a"]
        assert plot_w < 480.0  # logical px, not the 960 px framebuffer
        assert box.x + box.width <= plot_x + plot_w
        assert box.y >= 0.0 and box.y + box.height <= 360.0
    finally:
        session.close()


@native
def test_ndc_text_is_refused_on_an_aligned_panel():
    _require_native()
    text = TextVisual("visual:ndc", ("ndc",), np.asarray([[0.0, 0.0]]), CoordinateSpace.NDC)
    with pytest.raises(DatovizV04Unsupported, match="GSP_LAYOUT_ALIGNED_GRID_UNSUPPORTED"):
        _render(_scene(_grid(), extra_visuals=((text, "panel:a"),))).close()


@native
def test_explicit_tick_label_size_widens_the_measured_band():
    _require_native()
    plain = _render(_scene(_grid()))
    try:
        base = _plot_rects(plain)["panel:a"][0]
    finally:
        plain.close()
    big = _render(_scene(_grid(), y_style=AxisGuideStyle(tick_label_font_size_px=30.0)))
    try:
        wide = _plot_rects(big)["panel:a"][0]
    finally:
        big.close()
    assert wide > base + 10.0


@native
def test_single_panel_grid_paints_its_outer_padding_with_the_scene_background():
    """named_colors: a 1x1 aligned grid with script-set margins leaves no dark border."""
    import io

    from gsp.backends import SessionRequest
    from gsp.protocol import CanvasSize
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    view = View2D("view:a", "panel:a", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    grid = AlignedPanelGridV1(
        1,
        1,
        (PanelGridCell("panel:a", 0, 0),),
        min_plot_margins=GridPlotMargins(left=0.05, right=0.05, top=0.05, bottom=0.05),
    )
    layout = ExplicitPanelLayoutV1(
        (PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),),
        aligned_grids=(grid,),
    )
    scene = Scene(
        "scene:single",
        (Panel("panel:a"),),
        layout,
        views2d=(view,),
        axis_guides=(
            AxisGuide("g:x", view.id, AxisDimension.X, AxisSide.BOTTOM, visible=False),
            AxisGuide("g:y", view.id, AxisDimension.Y, AxisSide.LEFT, visible=False),
        ),
        canvas_size=CanvasSize.pixel_exact(300, 200),
    )
    session = DatovizSession(request=SessionRequest())
    try:
        png = session.render(scene).capture_png_bytes()
    finally:
        session.close()
    image = Image.open(io.BytesIO(bytes(png))).convert("RGB")
    for point in ((1, 1), (1, 100), (150, 1), (298, 198)):
        assert min(image.getpixel(point)) > 240, point


def test_navigation_floors_measured_bands_and_end_labels_without_losing_authored_margins():
    from gsp_datoviz._aligned_grid import hold_navigation_reserve, restore_navigation_reserve

    class Reserve:
        def __init__(self, left=0, right=0, top=0, bottom=0):
            self.left_px, self.right_px = left, right
            self.top_px, self.bottom_px = top, bottom

    applied = []

    def minimum(panel, out):
        out.left_px = 90
        return True

    def natural(panel, band, end):
        band.left_px, band.bottom_px = 72, 38
        end.right_px = 8
        return True

    dvz = SimpleNamespace(
        DvzPanelReserve=Reserve,
        dvz_panel_get_min_reserve=minimum,
        dvz_panel_natural_reserve=natural,
        dvz_panel_set_min_reserve=lambda panel, value: applied.append((panel, vars(value))),
    )
    renderer = SimpleNamespace(
        dvz=dvz, _aligned_panel_ids={"p"}, _panel_states={"p": SimpleNamespace(panel=7)}
    )
    assert hold_navigation_reserve(renderer, "other") is None
    original = hold_navigation_reserve(renderer, "p")
    restore_navigation_reserve(renderer, "p", original)
    assert applied == [(7, vars(Reserve(90, 8, 0, 38))), (7, vars(Reserve(90)))]
    del dvz.dvz_panel_get_min_reserve
    assert hold_navigation_reserve(renderer, "p") is None
    assert len(applied) == 2


def test_navigation_measurement_is_opt_in_for_aligned_panels_on_capable_bindings():
    from gsp_datoviz._aligned_grid import set_navigation_reserve

    changes = []
    dvz = SimpleNamespace()
    renderer = SimpleNamespace(
        dvz=dvz, _aligned_panel_ids={"p"}, _panel_states={"p": SimpleNamespace(panel=7)}
    )
    assert not set_navigation_reserve(renderer, "p", True)

    def toggle(panel, enabled):
        changes.append((panel, enabled))
        return 0

    dvz.dvz_panel_set_navigation_reserve = toggle
    assert not set_navigation_reserve(renderer, "other", True)
    assert set_navigation_reserve(renderer, "p", True)
    assert set_navigation_reserve(renderer, "p", False)
    assert changes == [(7, True), (7, False)]
