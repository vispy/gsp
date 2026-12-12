"""The reference View3D viewport is the allocated panel (GSP-VIEW-010), as on native adapters.

The oracle is independent of Matplotlib placement: panel rectangles come from the GSP core
layout resolver and DATA points from ``project_view3d_data_point`` with that rectangle's
aspect. Rendered marker offsets are read back in logical top-left pixels.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import gsp
from gsp.protocol import (
    VIEW3D_QUERY_PAYLOAD_KIND,
    Axes3DGuide,
    AxisDimension,
    AxisGuide,
    AxisSide,
    Axis3DSpec,
    Camera3D,
    CanvasSize,
    CoordinateSpace,
    DataBox3D,
    ExplicitPanelLayoutV1,
    MarkerShape,
    MarkerVisual,
    NormalizedRenderTargetRect,
    OrthographicProjection3D,
    Panel,
    PanelPlacement,
    PanelTextGuide,
    PanelTextRole,
    PerspectiveProjection3D,
    PixelOrigin,
    QueryCoordinateSpace,
    QueryRequest,
    QueryStatus,
    RenderTarget,
    View2D,
    View3D,
    VisualAttachment,
    project_view3d_data_point,
    resolve_panel_layout_intent,
)
from gsp.scene import Scene
from gsp_matplotlib.protocol_renderer import _place_native_axes_inside_resolved_panel

LIMITS = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))


def _view(index, *, az, el, perspective, box_aspect=(1.0, 1.0, 1.0), roll_deg=0.0):
    centre = np.array([0.5 * a for a in box_aspect])
    a, e = math.radians(az), math.radians(el)
    direction = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.cross(-direction, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, -direction)
    up = math.cos(math.radians(roll_deg)) * up + math.sin(math.radians(roll_deg)) * right
    near_far = (0.05, 3.4 + 4.0 * max(box_aspect))
    projection = (
        PerspectiveProjection3D(fov_y_degrees=30.0, near_far=near_far)
        if perspective
        else OrthographicProjection3D(xlim=(-1.6, 1.6), ylim=(-1.1, 1.1), near_far=near_far)
    )
    return View3D(
        id=f"view:{index}",
        panel_id=f"panel:{index}",
        camera=Camera3D(eye=tuple(centre + 3.4 * direction), target=tuple(centre), up=tuple(up)),
        projection=projection,
        data_box=DataBox3D(limits=LIMITS, box_aspect=box_aspect),
    )


def _scene(size, panels, *, device_scale=1.0, titles=False):
    views, visuals, attachments, guides, placements, text = [], [], [], [], [], []
    rng = np.random.default_rng(7)
    for index, (rect, camera, guide) in enumerate(panels):
        view = _view(index, **camera)
        positions = rng.uniform(0.0, 1.0, (24, 3))
        marker = MarkerVisual(
            id=f"visual:markers:{index}",
            positions=positions,
            shape=MarkerShape.DISC,
            fill_colors=np.tile(np.array([255, 0, 255, 255], dtype=np.uint8), (24, 1)),
            sizes=6.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        views.append(view)
        visuals.append(marker)
        attachments.append(
            VisualAttachment(visual_id=marker.id, panel_id=view.panel_id, view_id=view.id)
        )
        placements.append(
            PanelPlacement(
                panel_id=view.panel_id, allocation_rect=NormalizedRenderTargetRect(*rect)
            )
        )
        if guide:
            guides.append(
                Axes3DGuide(
                    id=f"guide:axes3d:{index}",
                    view_id=view.id,
                    limits=LIMITS,
                    axes=tuple(Axis3DSpec(label_text=t) for t in "xyz"),
                )
            )
        if titles:
            text.append(
                PanelTextGuide(
                    id=f"guide:title:{index}",
                    panel_id=view.panel_id,
                    role=PanelTextRole.TITLE,
                    text="View3D title",
                )
            )
    return Scene(
        id="scene:view3d-viewport",
        panels=tuple(Panel(id=view.panel_id) for view in views),
        panel_layout=ExplicitPanelLayoutV1(placements=tuple(placements)),
        visuals=tuple(visuals),
        views3d=tuple(views),
        attachments=tuple(attachments),
        axes3d_guides=tuple(guides),
        panel_text_guides=tuple(text),
        canvas_size=CanvasSize.host_logical_px(*size).with_requested_device_scale(device_scale),
    )


def _panel_rects(scene, size):
    target = RenderTarget(
        logical_width_px=size[0],
        logical_height_px=size[1],
        device_scale=1.0,
        pixel_origin=PixelOrigin.TOP_LEFT,
    )
    return {
        panel.panel_id: panel.panel_rect_px
        for panel in resolve_panel_layout_intent(scene.panel_layout, target)
    }


def _oracle_px(view, positions, rect):
    out = []
    for point in np.asarray(positions, dtype=np.float64):
        ndc = project_view3d_data_point(view, tuple(point), aspect_ratio=rect.width / rect.height)
        out.append(
            (
                rect.x + (ndc[0] + 1.0) * 0.5 * rect.width,
                rect.y + (1.0 - ndc[1]) * 0.5 * rect.height,
            )
        )
    return np.asarray(out)


def _drawn_px(result, visual_id, size):
    figure = result.figure
    width, height = figure.bbox.width, figure.bbox.height
    display = np.concatenate(
        [
            collection.get_offset_transform().transform(collection.get_offsets())
            for axes in figure.axes
            for collection in axes.collections
            if collection.get_gid() == visual_id
        ]
    )
    return np.column_stack(
        [display[:, 0] * size[0] / width, (height - display[:, 1]) * size[1] / height]
    )


CASES = {
    "offset-persp-guide": ((640, 480), [((0.08, 0.06, 0.62, 0.84), dict(az=-60, el=28, perspective=True), True)]),
    "offset-persp-plain": ((640, 480), [((0.08, 0.06, 0.62, 0.84), dict(az=-60, el=28, perspective=True), False)]),
    "wide-ortho-box": ((720, 400), [((0.3, 0.1, 0.65, 0.8), dict(az=140, el=25, perspective=False, box_aspect=(2.0, 1.0, 0.6)), True)]),
    "tall-persp-roll-box": ((480, 640), [((0.05, 0.2, 0.9, 0.75), dict(az=40, el=20, perspective=True, roll_deg=25.0, box_aspect=(1.0, 1.0, 2.0)), True)]),
    "two-panels": (
        (900, 420),
        [
            ((0.0, 0.0, 0.5, 1.0), dict(az=-30, el=35, perspective=True), True),
            ((0.52, 0.15, 0.46, 0.7), dict(az=200, el=60, perspective=False, roll_deg=-20.0, box_aspect=(1.0, 2.0, 1.0)), False),
        ],
    ),
}  # fmt: skip


@pytest.mark.parametrize("device_scale", [1.0, 2.0])
@pytest.mark.parametrize("case", sorted(CASES))
def test_view3d_data_lands_on_the_allocated_panel_viewport(case, device_scale):
    size, panels = CASES[case]
    scene = _scene(size, panels, device_scale=device_scale)
    rects = _panel_rects(scene, size)
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        snapshot = result.layout_snapshot
        assert snapshot.render_target.pixel_origin is PixelOrigin.TOP_LEFT
        assert (
            snapshot.render_target.logical_width_px,
            snapshot.render_target.logical_height_px,
        ) == size
        assert result.figure.canvas.get_width_height(physical=True) == tuple(
            round(v * device_scale) for v in size
        )
        for view, visual in zip(scene.views3d, scene.visuals, strict=True):
            rect = rects[view.panel_id]
            assert snapshot.panel(view.panel_id).panel_rect_px == rect
            assert snapshot.panel(view.panel_id).plot_rect_px == rect
            expected = _oracle_px(view, visual.positions, rect)
            drawn = _drawn_px(result, visual.id, size)
            assert np.hypot(*(drawn - expected).T).max() < 1e-3
            # The layout-aware ray query through a drawn marker passes through its DATA point.
            for point, pixel in list(zip(visual.positions, expected, strict=True))[:4]:
                query = session.query(
                    QueryRequest(
                        id="query:ray",
                        panel_id=view.panel_id,
                        coordinate=(float(pixel[0]), float(pixel[1])),
                        coordinate_space=QueryCoordinateSpace.PANEL,
                        requested_extension_payload_kinds=(VIEW3D_QUERY_PAYLOAD_KIND,),
                    )
                )
                assert query.status is QueryStatus.HIT
                payload = query.extension_payload
                near, far = np.asarray(payload.near_data_point), np.asarray(payload.far_data_point)
                ray = (far - near) / np.linalg.norm(far - near)
                offset = np.asarray(point) - near
                assert np.linalg.norm(offset - offset.dot(ray) * ray) < 1e-6


def test_the_old_default_subplot_inset_fails_the_independent_oracle():
    """Negative control: the previous placement misses the oracle by many pixels."""
    size, panels = CASES["offset-persp-guide"]
    scene = _scene(size, panels)
    rect = _panel_rects(scene, size)["panel:0"]
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        expected = _oracle_px(scene.views3d[0], scene.visuals[0].positions, rect)
        assert np.hypot(*(_drawn_px(result, "visual:markers:0", size) - expected).T).max() < 1e-3
        axes = result.axes_for_panel("panel:0")
        # The previous adapter: Matplotlib's default subplot slot, scaled into the panel.
        axes.set_position(axes.get_subplotspec().get_position(result.figure), which="both")
        _place_native_axes_inside_resolved_panel(axes, rect, result.layout_snapshot.render_target)
        legacy = _drawn_px(result, "visual:markers:0", size)
        assert np.hypot(*(legacy - expected).T).max() > 10.0


def test_a_view3d_title_takes_its_room_before_projection():
    """A panel title shrinks only the top of the viewport; DATA keeps the final aspect."""
    size = (640, 480)
    scene = _scene(
        size,
        [((0.08, 0.06, 0.62, 0.84), dict(az=-60, el=28, perspective=True), True)],
        titles=True,
    )
    panel = _panel_rects(scene, size)["panel:0"]
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        plot = result.layout_snapshot.panel("panel:0").plot_rect_px
        assert (plot.x, plot.width) == (panel.x, panel.width)
        assert plot.y + plot.height == panel.y + panel.height
        assert panel.y < plot.y < panel.y + 0.2 * panel.height
        title = result.axes.title.get_window_extent()
        assert title.y1 <= size[1] - panel.y + 0.5
        expected = _oracle_px(scene.views3d[0], scene.visuals[0].positions, plot)
        drawn = _drawn_px(result, "visual:markers:0", size)
        assert np.hypot(*(drawn - expected).T).max() < 1e-3


def test_view2d_panels_keep_their_guide_reserving_inset():
    """Control: 2D panels still start from Matplotlib's subplot inset inside the panel."""
    size = (640, 480)
    view = View2D(id="view:2d", panel_id="panel:0", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    allocation = (0.08, 0.06, 0.62, 0.84)
    scene = Scene(
        id="scene:view2d-control",
        panels=(Panel(id="panel:0"),),
        panel_layout=ExplicitPanelLayoutV1(
            placements=(
                PanelPlacement(
                    panel_id="panel:0", allocation_rect=NormalizedRenderTargetRect(*allocation)
                ),
            )
        ),
        views2d=(view,),
        axis_guides=(
            AxisGuide(
                id="guide:x", view_id=view.id, dimension=AxisDimension.X, side=AxisSide.BOTTOM
            ),
            AxisGuide(id="guide:y", view_id=view.id, dimension=AxisDimension.Y, side=AxisSide.LEFT),
        ),
        canvas_size=CanvasSize.pixel_exact(*size),
    )
    panel = _panel_rects(scene, size)["panel:0"]
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        plot = result.layout_snapshot.panel("panel:0").plot_rect_px
        params = result.figure.subplotpars
        assert plot.x == pytest.approx(panel.x + params.left * panel.width, abs=1.0)
        assert plot.width == pytest.approx((params.right - params.left) * panel.width, abs=1.0)
        assert plot.height == pytest.approx((params.top - params.bottom) * panel.height, abs=1.0)
