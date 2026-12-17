"""Conformance tests for the Matplotlib protocol point/image slice."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from conformance.p038_support import resolved_single_panel_fixture

from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    Camera3D,
    CanvasSize,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ColorbarGuide,
    ColorbarGuideStyle,
    CoordinateSpace,
    DepthMode,
    DirectionalLight3D,
    ExplicitPanelLayoutV1,
    FontRole,
    ImageColormap,
    ImageOrigin,
    ImageVisual,
    LogicalPixelRect,
    MeshColorMode,
    MeshNormalGeneration,
    MeshNormalMode,
    MeshShading,
    MeshUVMode,
    MeshVisual,
    MarkerShape,
    MarkerVisual,
    LinearNormalize,
    OrthographicProjection3D,
    NormalizedRenderTargetRect,
    PanelPlacement,
    PanByAction,
    PanelTextGuide,
    PanelTextRole,
    PathVisual,
    PerspectiveProjection3D,
    PixelOrigin,
    PixelVisual,
    PointVisual,
    QueryCoordinateSpace,
    QueryRequest,
    QueryScope,
    QueryStatus,
    ScalarColorEncoding,
    ScalarColorSlot,
    SegmentVisual,
    RenderTarget,
    StrokeCap,
    StrokeJoin,
    TextAnchorX,
    TextAnchorY,
    TextVisual,
    View2D,
    View3D,
    View3DDiagnosticCode,
    View2DNavigationController,
    VectorCap,
    VectorVisual,
    VisualTransformBinding,
)
from gsp_matplotlib.color_mapping import map_scalar_values
from gsp_matplotlib.layout_query import query_resolved_layout_guides
from gsp_matplotlib.layout import resolve_matplotlib_layout_snapshot
from gsp_matplotlib.navigation import apply_view2d_navigation_action
from gsp_matplotlib.protocol_query import QueryVisualEntry, query_visuals
from gsp.protocol.visuals import ImageInterpolation
from gsp_matplotlib.protocol_renderer import (
    _marker_areas_from_pixel_diameters,
    _marker_path,
    render_colorbar_guide,
    render_image_visual,
    render_marker_visual,
    render_mesh_visual,
    render_path_visual,
    render_point_visual,
    render_protocol_scene_with_layout,
    render_segment_visual,
    render_text_visual,
)


def test_render_point_visual_creates_path_collection():
    """Protocol points render as a Matplotlib PathCollection."""
    fig, ax = plt.subplots()
    try:
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[-0.5, 0.25], [0.5, -0.25]], dtype=np.float32),
            colors=np.array([[255, 0, 0, 255], [0, 0, 255, 128]], dtype=np.uint8),
            sizes=np.array([16.0, 36.0], dtype=np.float32),
        )

        artist = render_point_visual(ax, visual)

        np.testing.assert_allclose(artist.get_offsets(), [[0.25, 0.625], [0.75, 0.375]])
        assert artist.get_offset_transform() == ax.transAxes
        np.testing.assert_allclose(
            artist.get_sizes(), _marker_areas_from_pixel_diameters(ax, visual.sizes)
        )
        np.testing.assert_allclose(artist.get_facecolors()[0], np.array([1.0, 0.0, 0.0, 1.0]))
        assert artist.get_gid() == "visual:points"
    finally:
        plt.close(fig)


def test_render_protocol_scene_with_layout_reports_snapshot_id():
    view = View2D(
        id="view:main",
        panel_id="panel:main",
        x_range=(-1.0, 1.0),
        y_range=(-1.0, 1.0),
    )
    point = PointVisual(
        id="visual:points",
        positions=np.array([[0.0, 0.0]], dtype=np.float32),
        colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
        sizes=np.array([16.0], dtype=np.float32),
    )
    axis_guides = (
        AxisGuide(
            id="guide:x",
            view_id=view.id,
            dimension=AxisDimension.X,
            side=AxisSide.BOTTOM,
            label_text="x",
        ),
        AxisGuide(
            id="guide:y",
            view_id=view.id,
            dimension=AxisDimension.Y,
            side=AxisSide.LEFT,
            label_text="y",
        ),
    )
    title = PanelTextGuide(
        id="guide:title",
        panel_id=view.panel_id,
        role=PanelTextRole.TITLE,
        text="Scene layout",
    )

    result = render_protocol_scene_with_layout(
        visuals=(point,),
        view=view,
        axis_guides=axis_guides,
        panel_text_guides=(title,),
        snapshot_id="layout:scene",
        device_scale=2.0,
    )
    try:
        assert result.layout_snapshot_id == "layout:scene"
        assert result.layout_snapshot.render_target.device_scale == 2.0
        assert result.layout_snapshot.only_panel().view_id == view.id
        assert result.layout_snapshot.only_panel().plot_rect_px.width > 0.0
        assert result.layout_snapshot.only_panel().title_boxes[0].guide_id == title.id

        title_rect = result.layout_snapshot.only_panel().title_boxes[0].rect_px
        query = query_resolved_layout_guides(
            QueryRequest(
                id="query:title",
                panel_id=view.panel_id,
                coordinate=(
                    title_rect.x + title_rect.width / 2.0,
                    title_rect.y + title_rect.height / 2.0,
                ),
                coordinate_space=QueryCoordinateSpace.PANEL,
                scope=QueryScope.GUIDES,
                layout_snapshot_id=result.layout_snapshot_id,
            ),
            result.layout_snapshot,
        )
        assert query.status == QueryStatus.HIT
        assert query.layout_snapshot_id == result.layout_snapshot_id
    finally:
        plt.close(result.figure)


def test_matplotlib_produced_layout_round_trip_preserves_plot_and_title_geometry():
    view = View2D(id="view:roundtrip", panel_id="panel:roundtrip")
    point = PointVisual(
        id="visual:roundtrip",
        positions=np.array([[0.0, 0.0]], dtype=np.float32),
        colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
        sizes=12.0,
    )
    guides = (
        AxisGuide(
            id="guide:roundtrip:x",
            view_id=view.id,
            dimension=AxisDimension.X,
            side=AxisSide.BOTTOM,
            label_text="x",
        ),
        AxisGuide(
            id="guide:roundtrip:y",
            view_id=view.id,
            dimension=AxisDimension.Y,
            side=AxisSide.LEFT,
            label_text="y",
        ),
    )
    title = PanelTextGuide(
        id="guide:roundtrip:title",
        panel_id=view.panel_id,
        role=PanelTextRole.TITLE,
        text="Round trip",
    )
    produced = render_protocol_scene_with_layout(
        visuals=(point,),
        view=view,
        axis_guides=guides,
        panel_text_guides=(title,),
        canvas_size=CanvasSize.pixel_exact(640, 480),
        snapshot_id="layout:roundtrip",
    )
    consumed = render_protocol_scene_with_layout(
        visuals=(point,),
        view=view,
        axis_guides=guides,
        panel_text_guides=(title,),
        layout_snapshot=produced.layout_snapshot,
    )
    try:
        assert consumed.layout_snapshot is produced.layout_snapshot
        resolved = resolve_matplotlib_layout_snapshot(
            consumed.figure,
            consumed.axes,
            snapshot_id="layout:roundtrip:observed",
            view=view,
            axis_guides=guides,
            panel_text_guides=(title,),
        )
        assert resolved.only_panel().plot_rect_px == pytest.approx(
            produced.layout_snapshot.only_panel().plot_rect_px
        )
        assert resolved.only_panel().title_boxes[0].rect_px == pytest.approx(
            produced.layout_snapshot.only_panel().title_boxes[0].rect_px, abs=0.75
        )
        np.testing.assert_allclose(
            consumed.axes.collections[0].get_sizes(),
            produced.axes.collections[0].get_sizes(),
        )
    finally:
        plt.close(produced.figure)
        plt.close(consumed.figure)


def test_matplotlib_consumed_inset_plot_overrides_native_subplot_margins():
    view3d = View3D(
        id="view:inset",
        panel_id="panel:inset",
        camera=Camera3D(
            eye=(0.0, 0.0, 2.0),
            target=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
        ),
        projection=PerspectiveProjection3D(
            fov_y_degrees=45.0,
            near_far=(0.1, 10.0),
        ),
    )
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:inset",
        render_target=RenderTarget(
            logical_width_px=800,
            logical_height_px=600,
            pixel_origin=PixelOrigin.TOP_LEFT,
        ),
        panel_rect_px=LogicalPixelRect(40, 30, 720, 540),
        plot_rect_px=LogicalPixelRect(200, 150, 400, 200),
        view_id=view3d.id,
        grid_clip_rect_px=LogicalPixelRect(200, 150, 400, 200),
    )
    pixel = PixelVisual(
        id="visual:inset",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        colors=np.array([255, 255, 255, 255], dtype=np.uint8),
        pixel_size_px=9.0,
    )
    result = render_protocol_scene_with_layout(
        visuals=(pixel,),
        view3d=view3d,
        layout_snapshot=layout,
    )
    try:
        bbox = result.axes.get_window_extent()
        assert (bbox.x0, bbox.y0, bbox.width, bbox.height) == pytest.approx(
            (200.0, 250.0, 400.0, 200.0)
        )
        assert result.view3d_projection_snapshot is not None
        assert result.view3d_projection_snapshot.aspect_ratio == pytest.approx(2.0)
        assert result.axes.collections[0].get_sizes()[0] == pytest.approx(
            (9.0 * 72.0 / result.figure.dpi) ** 2
        )
    finally:
        plt.close(result.figure)


def test_matplotlib_consumed_scale_two_preserves_logical_and_physical_geometry():
    view = View2D(id="view:scale-two", panel_id="panel:scale-two")
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:scale-two",
        render_target=RenderTarget(800, 600, device_scale=2.0, pixel_origin=PixelOrigin.TOP_LEFT),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 50, 400, 200),
        view_id=view.id,
    )

    result = render_protocol_scene_with_layout(visuals=(), view=view, layout_snapshot=layout)
    try:
        canvas = result.resolved_canvas
        assert (canvas.canvas_width_px, canvas.canvas_height_px) == (800, 600)
        assert (canvas.host_logical_width, canvas.host_logical_height) == (800, 600)
        assert (canvas.framebuffer_width, canvas.framebuffer_height) == (1600, 1200)
        assert canvas.output_dpi == 192
        assert result.figure.dpi == 192
        assert result.figure.canvas.get_width_height() == (1600, 1200)
        bbox = result.axes.get_window_extent()
        assert (bbox.x0, bbox.y0, bbox.width, bbox.height) == pytest.approx(
            (200.0, 700.0, 800.0, 400.0)
        )
    finally:
        plt.close(result.figure)


def test_matplotlib_consumed_axis_guide_cannot_shrink_plot():
    view = View2D(id="view:consumed-axis", panel_id="panel:consumed-axis")
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:consumed-axis",
        render_target=RenderTarget(800, 600),
        panel_rect_px=LogicalPixelRect(40, 30, 720, 540),
        plot_rect_px=LogicalPixelRect(200, 150, 400, 200),
        view_id=view.id,
    )
    guide = AxisGuide(
        id="guide:consumed-axis",
        view_id=view.id,
        dimension=AxisDimension.X,
        side=AxisSide.BOTTOM,
        label_text="x",
    )

    result = render_protocol_scene_with_layout(
        visuals=(), view=view, axis_guides=(guide,), layout_snapshot=layout
    )
    try:
        bbox = result.axes.get_window_extent()
        assert (bbox.x0, bbox.y0, bbox.width, bbox.height) == pytest.approx(
            (200.0, 250.0, 400.0, 200.0)
        )
    finally:
        plt.close(result.figure)


def test_matplotlib_consumed_colorbar_rejects_before_artist_mutation():
    view = View2D(id="view:consumed-colorbar", panel_id="panel:consumed-colorbar")
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:consumed-colorbar",
        render_target=RenderTarget(800, 600),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 100, 600, 400),
        view_id=view.id,
    )
    guide = ColorbarGuide(
        id="guide:consumed-colorbar",
        panel_id=view.panel_id,
        color_scale_id="scale:consumed-colorbar",
    )

    with pytest.raises(ValueError, match="ColorbarGuide"):
        render_protocol_scene_with_layout(
            visuals=(),
            view=view,
            colorbar_guides=(guide,),
            layout_snapshot=layout,
        )


def test_matplotlib_consumed_title_requires_resolved_title_box():
    view = View2D(id="view:consumed-title", panel_id="panel:consumed-title")
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:consumed-title",
        render_target=RenderTarget(800, 600),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 100, 600, 400),
        view_id=view.id,
    )
    title = PanelTextGuide(
        id="guide:consumed-title",
        panel_id=view.panel_id,
        role=PanelTextRole.TITLE,
        text="No resolved box",
    )

    with pytest.raises(ValueError, match="matching resolved title geometry"):
        render_protocol_scene_with_layout(
            visuals=(),
            view=view,
            panel_text_guides=(title,),
            layout_snapshot=layout,
        )


@pytest.mark.parametrize(
    ("origin", "expected_display_bottom"),
    [
        (PixelOrigin.TOP_LEFT, 350.0),
        (PixelOrigin.BOTTOM_LEFT, 50.0),
    ],
)
def test_matplotlib_consumed_plot_placement_honors_pixel_origin(
    origin: PixelOrigin, expected_display_bottom: float
):
    view = View2D(id=f"view:origin:{origin.value}", panel_id="panel:origin")
    layout = resolved_single_panel_fixture(
        snapshot_id=f"layout:origin:{origin.value}",
        render_target=RenderTarget(800, 600, pixel_origin=origin),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 50, 400, 200),
        view_id=view.id,
    )
    result = render_protocol_scene_with_layout(
        visuals=(),
        view=view,
        layout_snapshot=layout,
    )
    try:
        bbox = result.axes.get_window_extent()
        assert (bbox.x0, bbox.y0, bbox.width, bbox.height) == pytest.approx(
            (100.0, expected_display_bottom, 400.0, 200.0)
        )
    finally:
        plt.close(result.figure)


def test_matplotlib_producer_honors_inset_outer_panel_allocation():
    view = View2D(id="view:producer-inset", panel_id="panel:producer-inset")
    result = render_protocol_scene_with_layout(
        visuals=(),
        view=view,
        canvas_size=CanvasSize.pixel_exact(800, 600),
        panel_id=view.panel_id,
        panel_layout=ExplicitPanelLayoutV1(
            (
                PanelPlacement(
                    view.panel_id,
                    NormalizedRenderTargetRect(0.1, 0.2, 0.5, 0.6),
                ),
            )
        ),
        snapshot_id="layout:producer-inset",
    )
    try:
        assert result.layout_snapshot.only_panel().panel_rect_px == LogicalPixelRect(
            80.0, 120.0, 400.0, 360.0
        )
        plot = result.layout_snapshot.only_panel().plot_rect_px
        panel = result.layout_snapshot.only_panel().panel_rect_px
        assert panel.x <= plot.x <= plot.x + plot.width <= panel.x + panel.width
        assert panel.y <= plot.y <= plot.y + plot.height <= panel.y + panel.height
    finally:
        plt.close(result.figure)


def test_matplotlib_scaled_display_keeps_inset_plot_inside_logical_panel():
    fig = plt.figure(figsize=(6.4, 4.8), dpi=200)
    setattr(fig, "_original_dpi", 100.0)
    result = render_protocol_scene_with_layout(
        visuals=(),
        figure=fig,
        panel_layout=ExplicitPanelLayoutV1(
            (
                PanelPlacement(
                    "panel:default",
                    NormalizedRenderTargetRect(0.1, 0.1, 0.8, 0.8),
                ),
            )
        ),
        device_scale=2.0,
    )
    try:
        snapshot = result.layout_snapshot
        panel = snapshot.only_panel().panel_rect_px
        plot = snapshot.only_panel().plot_rect_px

        assert snapshot.render_target.logical_width_px == 640
        assert snapshot.render_target.logical_height_px == 480
        assert snapshot.render_target.device_scale == 2
        assert panel == LogicalPixelRect(64, 48, 512, 384)
        assert panel.x <= plot.x <= plot.x + plot.width <= panel.x + panel.width
        assert panel.y <= plot.y <= plot.y + plot.height <= panel.y + panel.height
    finally:
        plt.close(result.figure)


def test_consumed_plot_size_does_not_scale_screen_space_visual_sizes():
    view = View2D(id="view:size-invariance", panel_id="panel:size-invariance")
    rgba = np.array([[255, 255, 255, 255]], dtype=np.uint8)
    visuals = (
        MarkerVisual(
            id="visual:size-marker",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            shape=MarkerShape.DISC,
            fill_colors=rgba,
            sizes=12.0,
            stroke_width=2.0,
        ),
        PixelVisual(
            id="visual:size-pixel",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            colors=rgba,
            pixel_size_px=8.0,
            coordinate_space=CoordinateSpace.NDC,
        ),
        TextVisual(
            id="visual:size-text",
            texts=("size",),
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            coordinate_space=CoordinateSpace.NDC,
            font_size_px=16.0,
        ),
        SegmentVisual(
            id="visual:size-line",
            start_positions=np.array([[-0.5, 0.0]], dtype=np.float32),
            end_positions=np.array([[0.5, 0.0]], dtype=np.float32),
            colors=rgba,
            widths=5.0,
        ),
        VectorVisual(
            id="visual:size-vector",
            positions=np.array([[-0.5, -0.5]], dtype=np.float32),
            vectors=np.array([[1.0, 0.0]], dtype=np.float32),
            colors=rgba,
            widths_px=7.0,
            start_cap=VectorCap.NONE,
            end_cap=VectorCap.NONE,
            coordinate_space=CoordinateSpace.NDC,
        ),
    )
    target = RenderTarget(800, 600)
    layouts = (
        resolved_single_panel_fixture(
            snapshot_id="layout:size-full",
            render_target=target,
            panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
            plot_rect_px=LogicalPixelRect(0, 0, 800, 600),
            view_id=view.id,
        ),
        resolved_single_panel_fixture(
            snapshot_id="layout:size-inset",
            render_target=target,
            panel_rect_px=LogicalPixelRect(40, 30, 720, 540),
            plot_rect_px=LogicalPixelRect(200, 150, 400, 200),
            view_id=view.id,
        ),
    )
    results = tuple(
        render_protocol_scene_with_layout(
            visuals=visuals,
            view=view,
            layout_snapshot=layout,
        )
        for layout in layouts
    )
    try:
        observed = []
        for result in results:
            collections = {}
            for artist in result.axes.collections:
                collections.setdefault(artist.get_gid(), artist)
            observed.append(
                np.concatenate(
                    (
                        collections["visual:size-marker"].get_sizes(),
                        collections["visual:size-marker"].get_linewidths(),
                        collections["visual:size-pixel"].get_sizes(),
                        np.array([result.axes.texts[0].get_fontsize()]),
                        collections["visual:size-line"].get_linewidths(),
                        collections["visual:size-vector"].get_linewidths(),
                    )
                )
            )
        np.testing.assert_allclose(observed[0], observed[1])
    finally:
        for result in results:
            plt.close(result.figure)


def test_render_protocol_scene_with_layout_accepts_view3d_mesh():
    view3d = View3D(
        id="view:main",
        panel_id="panel:main",
        camera=Camera3D(
            eye=(0.0, 0.0, 1.0),
            target=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
        ),
        projection=OrthographicProjection3D(
            xlim=(-1.0, 1.0),
            ylim=(-1.0, 1.0),
            near_far=(0.0, 2.0),
        ),
    )
    mesh = MeshVisual(
        id="visual:mesh",
        positions=np.array(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
        coordinate_space=CoordinateSpace.DATA,
        color=np.array([255, 0, 0, 255], dtype=np.uint8),
    )

    result = render_protocol_scene_with_layout(visuals=(mesh,), view3d=view3d)

    try:
        assert len(result.axes.collections) == 1
        artist = result.axes.collections[0]
        np.testing.assert_allclose(
            artist.get_paths()[0].vertices[:3],
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        )
    finally:
        plt.close(result.figure)


def test_view3d_without_semantic_axis_guides_hides_native_frame_but_keeps_title():
    view3d = View3D(
        id="view:main",
        panel_id="panel:main",
        camera=Camera3D(
            eye=(0.0, 0.0, 1.0),
            target=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
        ),
        projection=OrthographicProjection3D(
            xlim=(-1.0, 1.0),
            ylim=(-1.0, 1.0),
            near_far=(0.0, 2.0),
        ),
    )
    title = PanelTextGuide(
        id="guide:title",
        panel_id=view3d.panel_id,
        role=PanelTextRole.TITLE,
        text="Semantic View3D title",
    )

    result = render_protocol_scene_with_layout(
        visuals=(), view3d=view3d, panel_text_guides=(title,)
    )
    try:
        assert result.axes.axison is False
        assert result.axes.get_title() == title.text
    finally:
        plt.close(result.figure)


def test_view2d_semantic_guides_keep_native_frame_visible():
    view = View2D(
        id="view:main",
        panel_id="panel:main",
        x_range=(-1.0, 1.0),
        y_range=(-1.0, 1.0),
    )
    guides = (
        AxisGuide(
            id="guide:x",
            view_id=view.id,
            dimension=AxisDimension.X,
            side=AxisSide.BOTTOM,
        ),
        AxisGuide(
            id="guide:y",
            view_id=view.id,
            dimension=AxisDimension.Y,
            side=AxisSide.LEFT,
        ),
    )

    result = render_protocol_scene_with_layout(visuals=(), view=view, axis_guides=guides)
    try:
        assert result.axes.axison is True
        assert result.axes.spines["bottom"].get_visible()
        assert result.axes.spines["left"].get_visible()
    finally:
        plt.close(result.figure)


def test_render_protocol_scene_with_reference_canvas_resolves_matplotlib_size():
    view = View2D(
        id="view:main",
        panel_id="panel:main",
        x_range=(-1.0, 1.0),
        y_range=(-1.0, 1.0),
    )
    point = PointVisual(
        id="visual:points",
        positions=np.array([[0.0, 0.0]], dtype=np.float32),
        colors=np.array([[255, 255, 255, 255]], dtype=np.uint8),
        sizes=np.array([20.0], dtype=np.float32),
    )

    result = render_protocol_scene_with_layout(
        visuals=(point,),
        view=view,
        canvas_size=CanvasSize.reference_px(960, 540, reference_dpi=96),
        output_dpi=144,
    )
    try:
        assert result.resolved_canvas.canvas_width_px == 960.0
        assert result.resolved_canvas.framebuffer_width == 1440
        assert result.resolved_canvas.framebuffer_height == 810
        assert result.resolved_canvas.framebuffer_per_canvas_px == 1.5
        assert result.layout_snapshot.render_target.logical_width_px == 960
        assert result.layout_snapshot.render_target.logical_height_px == 540
        assert result.layout_snapshot.render_target.dpi == 144
        assert result.layout_snapshot.render_target.device_scale == 1
        np.testing.assert_allclose(result.figure.get_size_inches(), np.array([10.0, 5.625]))
        collection = result.axes.collections[0]
        np.testing.assert_allclose(collection.get_sizes(), np.array([225.0], dtype=np.float32))
    finally:
        plt.close(result.figure)


def test_requested_device_scale_sets_native_matplotlib_raster_dpi():
    result = render_protocol_scene_with_layout(
        visuals=(),
        canvas_size=CanvasSize.host_logical_px(800, 600).with_requested_device_scale(2.0),
    )
    try:
        assert result.resolved_canvas.output_dpi == 192
        assert result.figure.dpi == 192
        assert result.figure.canvas.get_width_height() == (1600, 1200)
        np.testing.assert_allclose(result.figure.get_size_inches(), np.array([800 / 96, 600 / 96]))
    finally:
        plt.close(result.figure)


def test_programmatic_navigation_render_and_query_share_view_snapshot():
    view = View2D(
        id="view:main",
        panel_id="panel:main",
        x_range=(0.0, 10.0),
        y_range=(0.0, 10.0),
    )
    controller = View2DNavigationController(
        id="nav:main",
        panel_id=view.panel_id,
        view_id=view.id,
        current_view2d_revision="view-rev:1",
        home_view=view,
    )
    panel_rect = LogicalPixelRect(x=0.0, y=0.0, width=1000.0, height=1000.0)
    action = PanByAction(
        controller_id=controller.id,
        view2d_revision=controller.current_view2d_revision,
        dx_px=100.0,
        dy_px=0.0,
        layout_snapshot_id="layout:nav",
    )
    point = PointVisual(
        id="visual:points",
        positions=np.array([[5.0, 5.0]], dtype=np.float32),
        colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
        sizes=np.array([16.0], dtype=np.float32),
        coordinate_space=CoordinateSpace.DATA,
    )

    navigation = apply_view2d_navigation_action(
        controller,
        view,
        panel_rect,
        action,
        next_view2d_revision="view-rev:2",
        view_snapshot_id="view-snapshot:2",
        expected_layout_snapshot_id="layout:nav",
    )

    assert navigation.accepted
    assert navigation.view is not None
    assert navigation.view.x_range == pytest.approx((-1.0, 9.0))

    render = render_protocol_scene_with_layout(
        visuals=(point,),
        view=navigation.view,
        snapshot_id="layout:nav",
        view_snapshot_id=navigation.view_snapshot_id,
    )
    try:
        assert render.layout_snapshot_id == navigation.layout_snapshot_id
        assert render.view_snapshot_id == navigation.view_snapshot_id
        assert render.layout_snapshot.only_panel().view_id == navigation.view.id
        assert render.axes.get_xlim() == pytest.approx(navigation.view.x_range)

        query = query_visuals(
            QueryRequest(
                id="query:nav-point",
                panel_id=view.panel_id,
                coordinate=(5.0, 5.0),
                layout_snapshot_id=render.layout_snapshot_id,
                view_snapshot_id=render.view_snapshot_id,
            ),
            [QueryVisualEntry(point)],
            view=navigation.view,
        )

        assert query.status == QueryStatus.HIT
        assert query.visual_id == point.id
        assert query.layout_snapshot_id == render.layout_snapshot_id
        assert query.view_snapshot_id == render.view_snapshot_id
    finally:
        plt.close(render.figure)


def test_programmatic_navigation_rejects_stale_view_revision():
    view = View2D(id="view:main", panel_id="panel:main")
    controller = View2DNavigationController(
        id="nav:main",
        panel_id=view.panel_id,
        view_id=view.id,
        current_view2d_revision="view-rev:2",
    )

    result = apply_view2d_navigation_action(
        controller,
        view,
        LogicalPixelRect(x=0.0, y=0.0, width=100.0, height=100.0),
        PanByAction(
            controller_id=controller.id,
            view2d_revision="view-rev:1",
            dx_px=1.0,
            dy_px=0.0,
        ),
        next_view2d_revision="view-rev:3",
    )

    assert not result.accepted
    assert "GSP_NAVIGATION_STALE_VIEW" in result.diagnostics[0]


@pytest.mark.parametrize("dpi", [72, 144, 192])
def test_protocol_point_pixels_ignore_matplotlib_marker_and_edge_defaults(dpi):
    """The protocol circle's painted diameter survives hostile global styling."""
    with matplotlib.rc_context(
        {"scatter.marker": "s", "lines.linewidth": 8, "scatter.edgecolors": "black"}
    ):
        fig = plt.figure(figsize=(2, 2), dpi=dpi)
        try:
            ax = fig.add_axes((0, 0, 1, 1))
            ax.set_axis_off()
            visual = PointVisual(
                id="point:diameter",
                positions=np.array([[0, 0]], dtype=np.float64),
                colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
                sizes=20,
            )
            render_point_visual(ax, visual)
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())
            ink = np.any(image[..., :3] < 240, axis=2)
            y, x = np.where(ink)
            assert 19 <= np.ptp(x) + 1 <= 22
            assert 19 <= np.ptp(y) + 1 <= 22
            center = round(dpi)
            np.testing.assert_array_equal(image[center + 8, center + 8, :3], [255, 255, 255])
            np.testing.assert_array_equal(image[center, center, :3], [255, 0, 0])
        finally:
            plt.close(fig)


def test_render_point_visual_converts_pixel_diameters_using_figure_dpi():
    """Protocol point sizes are screen-pixel diameters, not Matplotlib scatter areas."""
    fig, ax = plt.subplots(dpi=144)
    try:
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            colors=np.array([[255, 255, 255, 255]], dtype=np.uint8),
            sizes=np.array([20.0], dtype=np.float32),
        )

        artist = render_point_visual(ax, visual)

        np.testing.assert_allclose(artist.get_sizes(), np.array([100.0], dtype=np.float32))
    finally:
        plt.close(fig)


def test_render_point_visual_uses_logical_dpi_when_backend_device_scales():
    """GUI backends may raise physical DPI while retaining the caller's logical DPI."""
    fig, ax = plt.subplots(dpi=200)
    try:
        setattr(fig, "_original_dpi", 100.0)
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            colors=np.array([[255, 255, 255, 255]], dtype=np.uint8),
            sizes=np.array([20.0], dtype=np.float32),
        )

        artist = render_point_visual(ax, visual)

        np.testing.assert_allclose(artist.get_sizes(), np.array([207.36], dtype=np.float32))
    finally:
        plt.close(fig)


def test_render_point_visual_applies_inline_transform_and_view2d_mapping():
    """S027 DATA positions transform, then map through View2D to panel/axes coordinates."""
    fig, ax = plt.subplots()
    try:
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[1.0, 2.0]], dtype=np.float32),
            colors=np.array([[255, 255, 255, 255]], dtype=np.uint8),
            sizes=np.array([10.0], dtype=np.float32),
            coordinate_space=CoordinateSpace.DATA,
            transform=VisualTransformBinding.inline_affine(
                np.array([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
            ),
        )
        view = View2D(
            id="view:main",
            panel_id="panel:main",
            x_range=(0.0, 4.0),
            y_range=(0.0, 2.0),
        )

        artist = render_point_visual(ax, visual, view=view)

        np.testing.assert_allclose(artist.get_offsets(), np.array([[2.0, 1.0]]))
        assert artist.get_offset_transform() == ax.transData
    finally:
        plt.close(fig)


def test_render_point_visual_handles_reversed_view2d_limits():
    """Reversed View2D limits are valid and reverse the panel mapping."""
    fig, ax = plt.subplots()
    try:
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[1.0, 0.0]], dtype=np.float32),
            colors=np.array([[255, 255, 255, 255]], dtype=np.uint8),
            sizes=np.array([10.0], dtype=np.float32),
            coordinate_space=CoordinateSpace.DATA,
        )
        view = View2D(
            id="view:main",
            panel_id="panel:main",
            x_range=(2.0, 0.0),
            y_range=(-1.0, 1.0),
        )

        artist = render_point_visual(ax, visual, view=view)

        np.testing.assert_allclose(artist.get_offsets(), np.array([[1.0, 0.0]]))
        assert artist.get_offset_transform() == ax.transData
    finally:
        plt.close(fig)


def test_render_image_visual_creates_axes_image():
    """Protocol images render as a Matplotlib AxesImage with explicit extent and origin."""
    fig, ax = plt.subplots()
    try:
        image_data = np.array(
            [
                [[255, 0, 0, 255], [0, 255, 0, 255]],
                [[0, 0, 255, 255], [255, 255, 255, 255]],
            ],
            dtype=np.uint8,
        )
        visual = ImageVisual(
            id="visual:image",
            image=image_data,
            extent=(-1.0, 1.0, -0.5, 0.5),
            interpolation=ImageInterpolation.NEAREST,
            origin=ImageOrigin.UPPER,
        )

        artist = render_image_visual(ax, visual)

        np.testing.assert_array_equal(artist.get_array(), image_data)
        assert artist.get_extent() == [-1.0, 1.0, -0.5, 0.5]
        assert artist.get_interpolation() == "nearest"
        assert artist.origin == "upper"
        assert artist.get_gid() == "visual:image"
    finally:
        plt.close(fig)


def test_render_scalar_image_visual_applies_gray_colormap_and_clim():
    """Scalar images render with explicit scalar colormap/clim semantics."""
    fig, ax = plt.subplots()
    try:
        image_data = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
        visual = ImageVisual(
            id="visual:scalar-image",
            image=image_data,
            extent=(-1.0, 1.0, -0.5, 0.5),
            colormap=ImageColormap.GRAY,
            clim=(0.5, 2.5),
        )

        artist = render_image_visual(ax, visual)

        assert artist.get_cmap().name == "gray"
        assert artist.get_clim() == (0.5, 2.5)
    finally:
        plt.close(fig)


def test_render_scalar_image_visual_maps_color_scale_to_rgba():
    """S026 scalar images use the accepted color scale sampling rule."""
    fig, ax = plt.subplots()
    try:
        scale = _test_color_scale()
        image_data = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        visual = ImageVisual(
            id="visual:scalar-image",
            image=image_data,
            extent=(0.0, 3.0, 0.0, 1.0),
            color_scale_id=scale.id,
        )

        artist = render_image_visual(ax, visual, color_scales={scale.id: scale})

        np.testing.assert_allclose(
            np.asarray(artist.get_array()), map_scalar_values(image_data, scale)
        )
        assert artist.get_cmap().name == "viridis"
    finally:
        plt.close(fig)


def test_render_point_visual_maps_scalar_color_encoding():
    """PointVisual scalar colors render through canonical S026 mapping."""
    fig, ax = plt.subplots()
    try:
        scale = _test_color_scale(colormap_id=ColorMapId.GRAY)
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            sizes=np.array([10.0, 10.0], dtype=np.float32),
            color_encoding=ScalarColorEncoding(
                slot=ScalarColorSlot.COLOR,
                values=np.array([0.0, 0.5], dtype=np.float32),
                color_scale_id=scale.id,
            ),
        )

        artist = render_point_visual(ax, visual, color_scales={scale.id: scale})

        np.testing.assert_allclose(
            artist.get_facecolors(),
            map_scalar_values(visual.color_encoding.values, scale),
        )
    finally:
        plt.close(fig)


def test_render_marker_visual_maps_scalar_fill_encoding():
    """MarkerVisual fill scalars render while stroke styling remains explicit."""
    fig, ax = plt.subplots()
    try:
        scale = _test_color_scale(colormap_id=ColorMapId.GRAY)
        visual = MarkerVisual(
            id="visual:markers",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            shape=MarkerShape.DISC,
            sizes=np.array([12.0], dtype=np.float32),
            stroke_color=np.array([255, 0, 0, 255], dtype=np.uint8),
            stroke_width=2.0,
            fill_color_encoding=ScalarColorEncoding(
                slot=ScalarColorSlot.FILL,
                values=np.array([1.0], dtype=np.float32),
                color_scale_id=scale.id,
                alpha=0.5,
            ),
        )

        (artist,) = render_marker_visual(ax, visual, color_scales={scale.id: scale})

        np.testing.assert_allclose(
            artist.get_facecolors()[0],
            map_scalar_values(visual.fill_color_encoding.values, scale, alpha=0.5)[0],
        )
        np.testing.assert_allclose(artist.get_edgecolors()[0], [1.0, 0.0, 0.0, 1.0])
    finally:
        plt.close(fig)


def test_render_scalar_visual_requires_declared_color_scale():
    """Scalar color encodings fail loudly when their scale resource is absent."""
    fig, ax = plt.subplots()
    try:
        visual = PointVisual(
            id="visual:points",
            positions=np.array([[0.0, 0.0]], dtype=np.float32),
            color_encoding=ScalarColorEncoding(
                slot=ScalarColorSlot.COLOR,
                values=np.array([0.0], dtype=np.float32),
                color_scale_id="scale:missing",
            ),
        )

        with pytest.raises(ValueError, match="missing color scale"):
            render_point_visual(ax, visual, color_scales={})
    finally:
        plt.close(fig)


def test_render_colorbar_guide_uses_semantic_scale_and_ticks():
    """ColorbarGuide renders from semantic color scale data."""
    fig, ax = plt.subplots()
    try:
        scale = _test_color_scale(colormap_id=ColorMapId.GRAY)
        guide = ColorbarGuide(
            id="guide:colorbar",
            panel_id="panel:main",
            color_scale_id=scale.id,
            label="Intensity",
            ticks=(0.0, 0.5, 1.0),
            tick_labels=("low", "mid", "high"),
            style=ColorbarGuideStyle(ramp_width_px=40.0),
        )

        colorbar = render_colorbar_guide(ax, guide, color_scales={scale.id: scale})

        assert colorbar.ax.get_gid() == "guide:colorbar"
        assert colorbar.ax.get_ylabel() == "Intensity"
        np.testing.assert_allclose(colorbar.ax.get_position().width, 40.0 / 640.0)
        np.testing.assert_allclose(colorbar.get_ticks(), [0.0, 0.5, 1.0])
        assert [tick.get_text() for tick in colorbar.ax.get_yticklabels()] == [
            "low",
            "mid",
            "high",
        ]
    finally:
        plt.close(fig)


def test_render_marker_visual_creates_marker_collections():
    """Protocol markers render as shaped Matplotlib PathCollections."""
    fig, ax = plt.subplots()
    try:
        visual = MarkerVisual(
            id="visual:markers",
            positions=np.array([[-0.5, 0.25], [0.5, -0.25]], dtype=np.float32),
            shape=(MarkerShape.SQUARE, MarkerShape.TRIANGLE),
            fill_colors=np.array([[255, 0, 0, 255], [0, 0, 255, 128]], dtype=np.uint8),
            sizes=np.array([16.0, 36.0], dtype=np.float32),
            angle=np.array([0.0, np.pi / 4.0], dtype=np.float32),
            stroke_color=np.array([0, 0, 0, 255], dtype=np.uint8),
            stroke_width=1.5,
        )

        artists = render_marker_visual(ax, visual)

        assert len(artists) == 2
        assert all(artist.get_gid() == "visual:markers" for artist in artists)
        np.testing.assert_allclose(artists[0].get_offsets(), np.array([[0.25, 0.625]]))
        assert artists[0].get_offset_transform() == ax.transAxes
        np.testing.assert_allclose(
            artists[1].get_sizes(),
            np.array([_marker_areas_from_pixel_diameters(ax, visual.sizes)[1]]),
        )
        np.testing.assert_allclose(artists[0].get_facecolors()[0], np.array([1.0, 0.0, 0.0, 1.0]))
        np.testing.assert_allclose(artists[0].get_edgecolors()[0], np.array([0.0, 0.0, 0.0, 1.0]))
        np.testing.assert_allclose(artists[0].get_linewidths(), np.array([1.08]))
    finally:
        plt.close(fig)


def test_render_segment_visual_creates_line_collection_with_pixel_widths():
    """Protocol segments render as a Matplotlib LineCollection."""
    fig, ax = plt.subplots(dpi=144)
    try:
        visual = SegmentVisual(
            id="visual:segments",
            start_positions=np.array([[-0.5, 0.25], [0.5, -0.25]], dtype=np.float32),
            end_positions=np.array([[0.0, 0.5], [0.75, 0.25]], dtype=np.float32),
            colors=np.array([[255, 0, 0, 255], [0, 0, 255, 128]], dtype=np.uint8),
            widths=np.array([10.0, 20.0], dtype=np.float32),
            cap=StrokeCap.ROUND,
        )

        artist = render_segment_visual(ax, visual)

        assert artist.get_gid() == "visual:segments"
        np.testing.assert_allclose(artist.get_segments()[0], [[0.25, 0.625], [0.5, 0.75]])
        assert artist.get_transform() == ax.transAxes
        np.testing.assert_allclose(artist.get_linewidths(), np.array([5.0, 10.0]))
        np.testing.assert_allclose(artist.get_colors()[0], np.array([1.0, 0.0, 0.0, 1.0]))
        assert artist.get_capstyle() == "round"
    finally:
        plt.close(fig)


def test_render_path_visual_creates_open_path_patches_with_pixel_widths():
    """Protocol paths render as open Matplotlib PathPatches."""
    fig, ax = plt.subplots(dpi=144)
    try:
        visual = PathVisual(
            id="visual:paths",
            positions=np.array(
                [[-0.5, 0.0], [0.0, 0.5], [0.5, 0.0], [0.6, -0.2], [0.8, 0.2]],
                dtype=np.float32,
            ),
            path_lengths=(3, 2),
            colors=np.array([[255, 0, 0, 255], [0, 0, 255, 128]], dtype=np.uint8),
            widths=np.array([10.0, 20.0], dtype=np.float32),
            cap=StrokeCap.ROUND,
            join=StrokeJoin.BEVEL,
        )

        artists = render_path_visual(ax, visual)

        assert len(artists) == 2
        assert all(artist.get_gid() == "visual:paths" for artist in artists)
        np.testing.assert_allclose(
            artists[0].get_path().vertices, [[0.25, 0.5], [0.5, 0.75], [0.75, 0.5]]
        )
        assert artists[0].get_transform() == ax.transAxes
        np.testing.assert_allclose(artists[0].get_linewidth(), 5.0)
        np.testing.assert_allclose(artists[1].get_linewidth(), 10.0)
        assert artists[0].get_capstyle() == "round"
        assert artists[0].get_joinstyle() == "bevel"
        assert artists[0].get_fill() is False
    finally:
        plt.close(fig)


def test_render_path_visual_maps_per_subpath_scalar_color_encoding():
    """PathVisual scalar colors render through canonical S026 mapping per subpath."""
    fig, ax = plt.subplots()
    try:
        scale = _test_color_scale(colormap_id=ColorMapId.GRAY)
        visual = PathVisual(
            id="visual:paths",
            positions=np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]], np.float32),
            path_lengths=(2, 2),
            colors=None,
            widths=2.0,
            color_encoding=ScalarColorEncoding(
                slot=ScalarColorSlot.COLOR,
                values=np.array([0.0, 0.5], dtype=np.float32),
                color_scale_id=scale.id,
            ),
        )

        artists = render_path_visual(ax, visual, color_scales={scale.id: scale})

        expected = map_scalar_values(visual.color_encoding.values, scale)
        for artist, rgba in zip(artists, expected, strict=True):
            np.testing.assert_allclose(artist.get_edgecolor(), rgba)
    finally:
        plt.close(fig)


def test_render_path_visual_applies_inline_transform_to_vertices():
    """Path vertices are transformed while stroke width remains screen-pixel based."""
    fig, ax = plt.subplots()
    try:
        visual = PathVisual(
            id="visual:path",
            positions=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            path_lengths=(2,),
            colors=np.array([[255, 0, 0, 255]], dtype=np.uint8),
            widths=2.0,
            coordinate_space=CoordinateSpace.DATA,
            transform=VisualTransformBinding.inline_affine(
                np.array([[2.0, 0.0, 1.0], [0.0, 2.0, -1.0], [0.0, 0.0, 1.0]])
            ),
        )

        (artist,) = render_path_visual(ax, visual)

        np.testing.assert_allclose(artist.get_path().vertices, np.array([[1.0, -1.0], [3.0, -1.0]]))
        np.testing.assert_allclose(artist.get_linewidth(), 1.44)
    finally:
        plt.close(fig)


def test_render_marker_visual_does_not_renormalize_rotated_marker_paths():
    """Rotated marker paths keep the requested marker-space scale."""
    fig, ax = plt.subplots()
    try:
        visual = MarkerVisual(
            id="visual:rotated-markers",
            positions=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            shape=MarkerShape.TRIANGLE,
            fill_colors=np.array([[255, 0, 0, 255], [0, 0, 255, 255]], dtype=np.uint8),
            sizes=np.array([40.0, 40.0], dtype=np.float32),
            angle=np.array([0.0, np.pi / 4.0], dtype=np.float32),
        )

        artists = render_marker_visual(ax, visual)

        np.testing.assert_allclose(artists[0].get_sizes(), artists[1].get_sizes())
        unrotated_bbox = artists[0].get_paths()[0].get_extents()
        rotated_bbox = artists[1].get_paths()[0].get_extents()
        assert rotated_bbox.width > unrotated_bbox.width
        assert rotated_bbox.height > unrotated_bbox.height
    finally:
        plt.close(fig)


def test_marker_diamond_path_uses_bbox_diameter_semantics():
    """Protocol diamonds use bbox diameter, not Matplotlib's larger rotated-square marker."""
    path = _marker_path(MarkerShape.DIAMOND, 0.0)
    bbox = path.get_extents()

    np.testing.assert_allclose([bbox.x0, bbox.x1, bbox.y0, bbox.y1], [-0.5, 0.5, -0.5, 0.5])


def test_thin_diamond_rotates_centered_vertices_after_scaling():
    path = _marker_path(MarkerShape.THIN_DIAMOND, 0.0)
    vertices = np.array([[0, 5], [3, 0], [0, -5], [-3, 0], [0, 5]])
    np.testing.assert_allclose(10 * path.vertices, vertices)
    rotated = _marker_path(MarkerShape.THIN_DIAMOND, np.pi / 2)
    np.testing.assert_allclose(10 * rotated.vertices, vertices @ [[0, 1], [-1, 0]], atol=1e-12)


def test_render_mesh_visual_creates_poly_collection_for_uniform_color():
    """Strict 2D MeshVisual renders as filled Matplotlib polygons."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array([[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
        )

        artist = render_mesh_visual(ax, visual)

        assert artist.get_gid() == "visual:mesh"
        assert len(artist.get_paths()) == 1
        np.testing.assert_allclose(artist.get_facecolors()[0], np.array([1.0, 0.0, 0.0, 1.0]))
    finally:
        plt.close(fig)


def test_render_mesh_visual_rejects_texture2d_unlit_without_dropping_texture_fields():
    """Matplotlib must not approximate S050 Texture2D meshes as flat colors."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:textured-mesh",
            positions=np.array([[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([255, 255, 255, 255], dtype=np.uint8),
            shading=MeshShading.TEXTURE2D_UNLIT,
            texture2d_id="texture:checker",
            uv_mode=MeshUVMode.VERTEX,
            uvs=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32),
        )

        with pytest.raises(
            NotImplementedError,
            match="meshvisual_material_texture2d_unlit_unsupported",
        ):
            render_mesh_visual(ax, visual)
        assert not ax.collections
    finally:
        plt.close(fig)


def test_render_mesh_visual_preserves_per_face_colors():
    """Per-face MeshVisual colors map one RGBA value to each triangle."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([[255, 0, 0, 255], [0, 0, 255, 128]], dtype=np.uint8),
            color_mode=MeshColorMode.FACE,
        )

        artist = render_mesh_visual(ax, visual)

        assert len(artist.get_paths()) == 2
        np.testing.assert_allclose(
            artist.get_facecolors(),
            np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 128 / 255.0]]),
        )
    finally:
        plt.close(fig)


def test_render_mesh_visual_applies_view2d_mapping():
    """Mesh vertices map through View2D when rendered in DATA coordinates."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
        )
        view = View2D(
            id="view:main",
            panel_id="panel:main",
            x_range=(0.0, 4.0),
            y_range=(0.0, 4.0),
        )

        artist = render_mesh_visual(ax, visual, view=view)

        np.testing.assert_allclose(
            artist.get_paths()[0].vertices[:3],
            np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]),
        )
        assert artist.get_transform() == ax.transData
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_data_requires_view3d():
    """DATA MeshVisual positions3d require an explicit View3D."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array([255, 255, 255, 255], dtype=np.uint8),
        )

        with pytest.raises(
            NotImplementedError,
            match=View3DDiagnosticCode.MESH3D_REQUIRES_VIEW3D.value,
        ):
            render_mesh_visual(ax, visual)
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_data_projects_through_view3d():
    """DATA MeshVisual positions3d project through the S036 orthographic View3D."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
        )
        view3d = View3D(
            id="view:main",
            panel_id="panel:main",
            camera=Camera3D(
                eye=(0.0, 0.0, 1.0),
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
            ),
            projection=OrthographicProjection3D(
                xlim=(0.0, 4.0),
                ylim=(0.0, 4.0),
                near_far=(0.0, 2.0),
            ),
        )

        artist = render_mesh_visual(ax, visual, view3d=view3d)

        np.testing.assert_allclose(
            artist.get_paths()[0].vertices[:3],
            np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]),
        )
        assert artist.get_transform() == ax.transAxes
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_data_projects_through_perspective_view3d():
    """DATA MeshVisual positions3d project through an S047 perspective View3D."""
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    ax.set_position([0.0, 0.0, 1.0, 1.0])
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
        )
        view3d = View3D(
            id="view:main",
            panel_id="panel:main",
            camera=Camera3D(
                eye=(0.0, 0.0, 0.0),
                target=(0.0, 0.0, -1.0),
                up=(0.0, 1.0, 0.0),
            ),
            projection=PerspectiveProjection3D(
                fov_y_degrees=90.0,
                near_far=(1.0, 10.0),
            ),
        )

        artist = render_mesh_visual(ax, visual, view3d=view3d)

        np.testing.assert_allclose(
            artist.get_paths()[0].vertices[:3],
            np.array([[0.5, 0.5], [1.0, 0.5], [0.5, 1.0]]),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        assert artist.get_transform() == ax.transAxes
    finally:
        plt.close(fig)


def test_render_mesh_visual_s039_flat_lambert_explicit_normals():
    """Matplotlib resolves S039 flat Lambert material math before 3D adaptation."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array(
                [[255, 128, 0, 255], [255, 128, 0, 255]],
                dtype=np.uint8,
            ),
            color_mode=MeshColorMode.FACE,
            shading=MeshShading.FLAT_LAMBERT,
            normals=np.array([[0.0, 0.0, 2.0], [0.0, 0.0, -1.0]], dtype=np.float32),
            normal_mode=MeshNormalMode.FACE,
            depth_test=DepthMode.DISABLED,
        )
        view3d = View3D(
            id="view:main",
            panel_id="panel:main",
            camera=Camera3D(
                eye=(0.0, 0.0, 2.0),
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
            ),
            projection=OrthographicProjection3D(
                xlim=(-1.0, 2.0),
                ylim=(-1.0, 2.0),
                near_far=(0.0, 4.0),
            ),
            ambient_light_intensity=0.25,
            directional_light=DirectionalLight3D(
                direction_to_light=(0.0, 0.0, 1.0),
                intensity=0.5,
            ),
        )

        artist = render_mesh_visual(ax, visual, view3d=view3d)

        np.testing.assert_allclose(
            artist.get_facecolors(),
            np.array(
                [
                    [0.75, (128 / 255.0) * 0.75, 0.0, 1.0],
                    [0.25, (128 / 255.0) * 0.25, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
    finally:
        plt.close(fig)


def test_render_mesh_visual_s039_generated_normals_follow_winding():
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 2, 1]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array([255, 255, 255, 255], dtype=np.uint8),
            shading=MeshShading.FLAT_LAMBERT,
            normal_mode=MeshNormalMode.FACE,
            normal_generation=MeshNormalGeneration.FACE_FLAT,
        )
        view3d = View3D(
            id="view:main",
            panel_id="panel:main",
            camera=Camera3D(
                eye=(0.0, 0.0, 2.0),
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
            ),
            projection=OrthographicProjection3D(near_far=(0.0, 4.0)),
            ambient_light_intensity=0.2,
            directional_light=DirectionalLight3D(
                direction_to_light=(0.0, 0.0, 1.0),
                intensity=0.8,
            ),
        )

        artist = render_mesh_visual(ax, visual, view3d=view3d)

        np.testing.assert_allclose(
            artist.get_facecolors()[0],
            np.array([0.2, 0.2, 0.2, 1.0], dtype=np.float32),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
    finally:
        plt.close(fig)


def test_render_mesh_visual_s039_flat_lambert_alpha_remains_non_strict():
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.DATA,
            color=np.array([255, 255, 255, 128], dtype=np.uint8),
            shading=MeshShading.FLAT_LAMBERT,
            normal_mode=MeshNormalMode.FACE,
            normal_generation=MeshNormalGeneration.FACE_FLAT,
        )
        view3d = View3D(
            id="view:main",
            panel_id="panel:main",
            camera=Camera3D(
                eye=(0.0, 0.0, 2.0),
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
            ),
            projection=OrthographicProjection3D(near_far=(0.0, 4.0)),
            directional_light=DirectionalLight3D(direction_to_light=(0.0, 0.0, 1.0)),
        )

        with pytest.raises(
            NotImplementedError,
            match=View3DDiagnosticCode.MESH3D_ALPHA_NOT_STRICT.value,
        ):
            render_mesh_visual(ax, visual, view3d=view3d)
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_ndc_uses_panel_xy_directly():
    """NDC MeshVisual positions3d use plot NDC x/y directly."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.5], [-1.0, 1.0, 1.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
        )

        artist = render_mesh_visual(ax, visual)

        np.testing.assert_allclose(
            artist.get_paths()[0].vertices[:3],
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        )
        assert artist.get_transform() == ax.transAxes
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_orders_opaque_faces_far_to_near():
    """Opaque 3D MeshVisual faces are ordered so nearer faces are drawn last."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [-1.0, 1.0, 0.0],
                    [-1.0, -1.0, 0.8],
                    [1.0, -1.0, 0.8],
                    [-1.0, 1.0, 0.8],
                ],
                dtype=np.float32,
            ),
            faces=np.array([[3, 4, 5], [0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array(
                [[0, 0, 255, 255], [255, 0, 0, 255]],
                dtype=np.uint8,
            ),
        )

        artist = render_mesh_visual(ax, visual)

        np.testing.assert_allclose(
            artist.get_facecolors(),
            np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]]),
        )
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_coalesces_coplanar_cube_triangles_for_painter_sort():
    """A triangulated cube draws logical sides atomically in the Matplotlib 3D fallback."""
    fig, ax = plt.subplots()
    try:
        positions = np.array(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [1, 5, 6],
                [1, 6, 2],
                [2, 6, 7],
                [2, 7, 3],
                [3, 7, 4],
                [3, 4, 0],
            ],
            dtype=np.uint32,
        )
        colors = np.repeat(
            np.array(
                [
                    [69, 123, 157, 255],
                    [42, 157, 143, 255],
                    [230, 57, 70, 255],
                    [244, 162, 97, 255],
                    [38, 70, 83, 255],
                    [131, 197, 190, 255],
                ],
                dtype=np.uint8,
            ),
            2,
            axis=0,
        )
        visual = MeshVisual(
            id="visual:cube",
            positions=positions,
            faces=faces,
            coordinate_space=CoordinateSpace.NDC,
            color=colors,
            color_mode=MeshColorMode.FACE,
        )

        artist = render_mesh_visual(ax, visual)

        assert len(artist.get_paths()) == 6
        assert all(path.vertices.shape == (5, 2) for path in artist.get_paths())
        assert artist.get_facecolors().shape == (6, 4)
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_depth_disabled_preserves_face_order():
    """Disabled depth uses declared face order for 3D MeshVisual rendering."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [-1.0, 1.0, 0.0],
                    [-1.0, -1.0, 0.8],
                    [1.0, -1.0, 0.8],
                    [-1.0, 1.0, 0.8],
                ],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array(
                [[255, 0, 0, 255], [0, 0, 255, 255]],
                dtype=np.uint8,
            ),
            depth_test=DepthMode.DISABLED,
        )

        artist = render_mesh_visual(ax, visual)

        np.testing.assert_allclose(
            artist.get_facecolors(),
            np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]),
        )
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_keeps_reversed_winding_visible_without_culling():
    """FaceCulling.NONE keeps reversed-winding 3D faces visible."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 2, 1]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
        )

        artist = render_mesh_visual(ax, visual)

        assert len(artist.get_paths()) == 1
        np.testing.assert_allclose(
            artist.get_paths()[0].vertices[:3],
            np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        )
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_rejects_alpha_for_strict_depth_path():
    """Translucent 3D mesh colors are not strict opaque-depth fixtures."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([255, 0, 0, 128], dtype=np.uint8),
        )

        with pytest.raises(
            NotImplementedError,
            match=View3DDiagnosticCode.MESH3D_ALPHA_NOT_STRICT.value,
        ):
            render_mesh_visual(ax, visual)
    finally:
        plt.close(fig)


def test_render_mesh_visual_3d_rejects_2d_affine_transform():
    """S036 does not apply existing 2D visual transforms to 3D mesh geometry."""
    fig, ax = plt.subplots()
    try:
        visual = MeshVisual(
            id="visual:mesh",
            positions=np.array(
                [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            coordinate_space=CoordinateSpace.NDC,
            color=np.array([255, 0, 0, 255], dtype=np.uint8),
            transform=VisualTransformBinding.inline_affine(np.eye(3, dtype=np.float32)),
        )

        with pytest.raises(
            NotImplementedError,
            match=View3DDiagnosticCode.MESH3D_TRANSFORM_UNSUPPORTED.value,
        ):
            render_mesh_visual(ax, visual)
    finally:
        plt.close(fig)


def test_render_text_visual_maps_protocol_fields_to_text_artists():
    """TextVisual renders as Matplotlib Text with accepted S024 mappings."""
    from gsp.protocol import CoordinateSpace

    fig, ax = plt.subplots(dpi=144)
    try:
        visual = TextVisual(
            "visual:text",
            ("left", "right\nline"),
            np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32),
            CoordinateSpace.NDC,
            rgba=np.array([[255, 0, 0, 128], [0, 0, 255, 255]], dtype=np.uint8),
            font_size_px=np.array([20.0, 30.0], dtype=np.float32),
            font_role=FontRole.MONOSPACE,
            anchor_x=(TextAnchorX.LEFT, TextAnchorX.RIGHT),
            anchor_y=(TextAnchorY.BASELINE, TextAnchorY.TOP),
            rotation_rad=np.array([0.0, np.pi / 2.0], dtype=np.float32),
            z_order=7,
        )

        artists = render_text_visual(ax, visual)

        assert len(artists) == 2
        assert artists[0].get_text() == "left"
        assert artists[1].get_text() == "right\nline"
        assert artists[0].get_gid() == "visual:text"
        assert artists[1].get_url() == "visual:text#1"
        np.testing.assert_allclose(artists[0].get_color(), (1.0, 0.0, 0.0, 128 / 255))
        np.testing.assert_allclose(artists[1].get_color(), (0.0, 0.0, 1.0, 1.0))
        np.testing.assert_allclose([a.get_fontsize() for a in artists], [10.0, 15.0])
        assert artists[0].get_fontfamily() == ["monospace"]
        assert artists[0].get_ha() == "left"
        assert artists[1].get_ha() == "right"
        assert artists[0].get_va() == "baseline"
        assert artists[1].get_va() == "top"
        np.testing.assert_allclose(artists[1].get_rotation(), 90.0)
        assert artists[0].get_rotation_mode() == "anchor"
        assert artists[0].get_zorder() == 7
        assert artists[0].get_position() == (0.0, 0.0)
        np.testing.assert_allclose(
            artists[0].get_transform().transform(artists[0].get_position()),
            ax.transAxes.transform((0.0, 0.0)),
        )
    finally:
        plt.close(fig)


def _test_color_scale(*, colormap_id: ColorMapId = ColorMapId.VIRIDIS) -> ColorScale:
    return ColorScale(
        id="scale:main",
        colormap=ColorMapRef(colormap_id),
        normalize=LinearNormalize(vmin=0.0, vmax=1.0),
    )


def test_render_text_visual_uses_data_transform_for_data_coordinates():
    """DATA text positions use Matplotlib data coordinates directly."""
    from gsp.protocol import CoordinateSpace

    fig, ax = plt.subplots()
    try:
        visual = TextVisual(
            "visual:data-text",
            ("data",),
            np.array([[2.0, 3.0]], dtype=np.float32),
            CoordinateSpace.DATA,
        )

        (artist,) = render_text_visual(ax, visual)

        assert artist.get_transform() is ax.transData
        assert artist.get_position() == (2.0, 3.0)
    finally:
        plt.close(fig)


def test_protocol_visual_validation_rejects_shape_mismatch():
    """Formal visual models reject mismatched first-slice attributes."""
    positions = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    colors = np.array([[255, 255, 255, 255]], dtype=np.uint8)

    try:
        PointVisual("visual:bad", positions, colors, np.array([1.0, 2.0], dtype=np.float32))
    except ValueError as exc:
        assert "colors length" in str(exc)
    else:
        raise AssertionError("PointVisual accepted mismatched colors")


def test_marker_visual_validation_covers_shapes_angles_and_stroke():
    """MarkerVisual validates scalar and per-item marker-specific attributes."""
    positions = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    colors = np.array([[255, 255, 255, 255], [0, 0, 0, 255]], dtype=np.uint8)

    visual = MarkerVisual(
        "visual:markers",
        positions,
        MarkerShape.DISC,
        colors,
        np.array([12.0, 14.0], dtype=np.float32),
        angle=np.array([0.0, 0.5], dtype=np.float32),
    )

    assert visual.shape_values() == (MarkerShape.DISC, MarkerShape.DISC)
    np.testing.assert_allclose(visual.angle_values(), np.array([0.0, 0.5], dtype=np.float32))

    with pytest.raises(ValueError, match="shape length"):
        MarkerVisual("visual:bad-shape", positions, (MarkerShape.DISC,), colors, 4.0)

    with pytest.raises(ValueError, match="angle length"):
        MarkerVisual(
            "visual:bad-angle",
            positions,
            MarkerShape.DISC,
            colors,
            4.0,
            angle=np.array([0.0], dtype=np.float32),
        )

    with pytest.raises(ValueError, match="stroke_color"):
        MarkerVisual(
            "visual:bad-stroke-color",
            positions,
            MarkerShape.DISC,
            colors,
            4.0,
            stroke_color=np.zeros((1, 4), dtype=np.uint8),
        )

    with pytest.raises(ValueError, match="stroke_width must be non-negative"):
        MarkerVisual(
            "visual:bad-stroke-width",
            positions,
            MarkerShape.DISC,
            colors,
            4.0,
            stroke_width=-1.0,
        )


def test_segment_visual_validation_covers_positions_widths_and_colors():
    """SegmentVisual validates independent line segment attributes."""
    starts = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    ends = np.array([[0.5, 0.0], [1.5, 1.0]], dtype=np.float32)
    colors = np.array([[255, 255, 255, 255], [0, 0, 0, 255]], dtype=np.uint8)

    visual = SegmentVisual(
        "visual:segments",
        starts,
        ends,
        colors,
        np.array([2.0, 4.0], dtype=np.float32),
        cap=StrokeCap.SQUARE,
    )

    np.testing.assert_allclose(visual.width_values(), np.array([2.0, 4.0], dtype=np.float32))

    with pytest.raises(ValueError, match="end_positions length"):
        SegmentVisual("visual:bad-end-count", starts, ends[:1], colors, 2.0)

    with pytest.raises(ValueError, match="colors"):
        SegmentVisual("visual:bad-colors", starts, ends, colors[:1], 2.0)

    with pytest.raises(ValueError, match="widths must be non-negative"):
        SegmentVisual("visual:bad-width", starts, ends, colors, -1.0)


def test_path_visual_validation_covers_path_lengths_widths_and_colors():
    """PathVisual validates open subpath partitioning and per-path attributes."""
    positions = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [1.5, 0.5]], dtype=np.float32)
    colors = np.array([[255, 255, 255, 255], [0, 0, 0, 255]], dtype=np.uint8)

    visual = PathVisual(
        "visual:paths",
        positions,
        (2, 2),
        colors,
        np.array([2.0, 4.0], dtype=np.float32),
        join=StrokeJoin.ROUND,
    )

    np.testing.assert_allclose(visual.width_values(), np.array([2.0, 4.0], dtype=np.float32))

    with pytest.raises(ValueError, match="path_lengths sum"):
        PathVisual("visual:bad-length-sum", positions, (3,), colors[:1], 2.0)

    with pytest.raises(ValueError, match="at least 2"):
        PathVisual("visual:bad-short-subpath", positions, (1, 3), colors, 2.0)

    with pytest.raises(ValueError, match="colors"):
        PathVisual("visual:bad-colors", positions, (2, 2), colors[:1], 2.0)

    with pytest.raises(ValueError, match="miter_limit must be non-negative"):
        PathVisual("visual:bad-miter", positions, (2, 2), colors, 2.0, miter_limit=-1.0)


def test_text_visual_validation_and_value_expansion():
    """TextVisual validates S024 scalar/per-item protocol attributes."""
    from gsp.protocol import CoordinateSpace

    positions = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    rgba = np.array([1.0, 0.5, 0.0, 1.0], dtype=np.float32)

    visual = TextVisual(
        "visual:text",
        ("hello", "multi\nline"),
        positions,
        CoordinateSpace.NDC,
        rgba=rgba,
        font_size_px=np.array([12.0, 18.0], dtype=np.float32),
        font_role=FontRole.MONOSPACE,
        anchor_x=(TextAnchorX.LEFT, TextAnchorX.RIGHT),
        anchor_y=TextAnchorY.CENTER,
        rotation_rad=np.array([0.0, 0.5], dtype=np.float32),
        z_order=2,
    )

    np.testing.assert_allclose(
        visual.rgba_values(),
        np.array([[1.0, 0.5, 0.0, 1.0], [1.0, 0.5, 0.0, 1.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(visual.font_size_values(), np.array([12.0, 18.0], dtype=np.float32))
    assert visual.anchor_x_values() == (TextAnchorX.LEFT, TextAnchorX.RIGHT)
    assert visual.anchor_y_values() == (TextAnchorY.CENTER, TextAnchorY.CENTER)
    np.testing.assert_allclose(visual.rotation_values(), np.array([0.0, 0.5], dtype=np.float32))


def test_text_visual_validation_rejects_invalid_inputs():
    """TextVisual rejects fields outside the accepted S024 baseline."""
    from gsp.protocol import CoordinateSpace

    positions = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="positions length"):
        TextVisual("visual:bad-positions", ("one",), positions, CoordinateSpace.NDC)

    with pytest.raises(ValueError, match="control characters"):
        TextVisual("visual:bad-text", ("bad\ttext",), positions[:1], CoordinateSpace.NDC)

    with pytest.raises(ValueError, match="rgba"):
        TextVisual(
            "visual:bad-rgba",
            ("one", "two"),
            positions,
            CoordinateSpace.NDC,
            rgba=np.zeros((1, 4), dtype=np.uint8),
        )

    with pytest.raises(ValueError, match="font_size_px must be positive"):
        TextVisual(
            "visual:bad-size",
            ("one",),
            positions[:1],
            CoordinateSpace.NDC,
            font_size_px=0.0,
        )

    with pytest.raises(ValueError, match="anchor_x length"):
        TextVisual(
            "visual:bad-anchor",
            ("one", "two"),
            positions,
            CoordinateSpace.NDC,
            anchor_x=(TextAnchorX.LEFT,),
        )

    with pytest.raises(ValueError, match="rotation_rad must be finite"):
        TextVisual(
            "visual:bad-rotation",
            ("one",),
            positions[:1],
            CoordinateSpace.NDC,
            rotation_rad=np.nan,
        )

    with pytest.raises(TypeError, match="font_role"):
        TextVisual(
            "visual:bad-font-role",
            ("one",),
            positions[:1],
            CoordinateSpace.NDC,
            font_role="monospace",
        )

    with pytest.raises(TypeError, match="z_order"):
        TextVisual(
            "visual:bad-z",
            ("one",),
            positions[:1],
            CoordinateSpace.NDC,
            z_order=1.5,
        )


def test_protocol_visual_validation_rejects_non_finite_point_fields():
    """Formal point visuals reject NaN/Inf protocol values."""
    colors = np.array([[255, 255, 255, 255]], dtype=np.uint8)
    finite_positions = np.array([[0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="positions must be finite"):
        PointVisual(
            "visual:bad-positions",
            np.array([[np.nan, 0.0]], dtype=np.float32),
            colors,
            1.0,
        )

    with pytest.raises(ValueError, match="sizes must be finite"):
        PointVisual(
            "visual:bad-sizes",
            finite_positions,
            colors,
            np.array([np.inf], dtype=np.float32),
        )

    with pytest.raises(ValueError, match="floating point colors must be finite"):
        PointVisual(
            "visual:bad-colors",
            finite_positions,
            np.array([[0.0, np.nan, 0.0, 1.0]], dtype=np.float32),
            1.0,
        )


def test_image_visual_validation_covers_scalar_colormap_and_clim_rules():
    """ImageVisual validates v1 scalar/RGB/RGBA image constraints."""
    scalar = np.array([[0.0, 2.0], [np.nan, 4.0]], dtype=np.float32)
    rgb = np.zeros((2, 2, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="finite"):
        ImageVisual("visual:bad-scalar", scalar, (-1.0, 1.0, -1.0, 1.0))

    with pytest.raises(ValueError, match="RGB/RGBA"):
        ImageVisual("visual:bad-rgb-range", rgb + 2.0, (-1.0, 1.0, -1.0, 1.0))

    with pytest.raises(ValueError, match="scalar images only"):
        ImageVisual(
            "visual:bad-colormap",
            np.zeros((2, 2, 4), dtype=np.uint8),
            (-1.0, 1.0, -1.0, 1.0),
            colormap=ImageColormap.GRAY,
        )

    with pytest.raises(ValueError, match="clim minimum"):
        ImageVisual(
            "visual:bad-clim",
            rgb[..., 0],
            (-1.0, 1.0, -1.0, 1.0),
            clim=(1.0, 1.0),
        )


def test_listed_colorbar_uses_exact_rows_specials_and_clears_axis_labels():
    from gsp.protocol import ListedPalette, ExtremeColors, ColorbarOrientation

    fig, ax = plt.subplots()
    try:
        ax.set_xlabel("Retain space for this label")
        rows = np.array([[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 255]], dtype=np.uint8)
        scale = ColorScale(
            "s",
            ListedPalette(rows),
            LinearNormalize(0, 3, clip=False),
            extremes=ExtremeColors(over=(120, 0, 10, 255)),
        )
        guide = ColorbarGuide(
            "c", "p", "s", orientation=ColorbarOrientation.HORIZONTAL, ticks=(0.0, 1.0, 2.0, 3.0)
        )
        bar = render_colorbar_guide(ax, guide, color_scales={"s": scale})
        fig.canvas.draw()
        np.testing.assert_array_equal(np.rint(bar.solids.get_facecolors() * 255), rows)
        np.testing.assert_array_equal(np.rint(bar.cmap.get_over() * 255), [120, 0, 10, 255])
        assert bar.ax.bbox.y1 < ax.get_tightbbox(fig.canvas.get_renderer()).y0
    finally:
        plt.close(fig)


def test_additive_point_blend_is_not_silently_substituted():
    visual = PointVisual(
        id="visual:glow",
        positions=np.zeros((1, 3), dtype=np.float32),
        colors=np.full((1, 4), 255, dtype=np.uint8),
        blend="additive",
    )
    fig, ax = plt.subplots()
    try:
        with pytest.raises(NotImplementedError, match="additive"):
            render_point_visual(ax, visual)
        assert not ax.collections
    finally:
        plt.close(fig)
