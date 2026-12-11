"""Consumed native axes reserve/query regressions; GPU checks are opt-in."""

from dataclasses import replace
import os
from types import SimpleNamespace

import numpy as np
import pytest
from conformance.p038_support import resolved_single_panel_fixture, single_panel_scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    PanelPlacement,
    LogicalPixelRect,
    PixelOrigin,
    PointVisual,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryStatus,
    RenderTarget,
    View2D,
)
from gsp_datoviz._consumed_axes import (
    assert_consumed_axes_geometry,
    consumed_bands,
    validate_consumed_axes,
)
from gsp_datoviz.query_execution import _native_query_coordinate


def guides():
    return (
        AxisGuide("guide:x", "view:axes", AxisDimension.X, AxisSide.BOTTOM, grid_visible=True),
        AxisGuide("guide:y", "view:axes", AxisDimension.Y, AxisSide.LEFT, grid_visible=True),
    )


@pytest.mark.parametrize("origin", list(PixelOrigin))
def test_consumed_axis_query_uses_outer_panel_coordinates(origin):
    plot_y = 43 if origin is PixelOrigin.TOP_LEFT else 40
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:axes",
        render_target=RenderTarget(480, 360, pixel_origin=origin),
        panel_rect_px=LogicalPixelRect(0, 0, 240, 360),
        plot_rect_px=LogicalPixelRect(36, plot_y, 180, 277),
        view_id="view:axes",
    )
    renderer = SimpleNamespace(consumed_layout_snapshot=layout, view2d_axis_state=object())
    assert consumed_bands(layout) == (36, 24, 43, 40)
    center = (126, plot_y + 138.5)
    assert _native_query_coordinate(renderer, center) == (126, 181.5)
    assert _native_query_coordinate(renderer, (1, 1)) is None
    renderer.view2d_axis_state = None
    assert _native_query_coordinate(renderer, center) == (90, 138.5)


@pytest.mark.parametrize(
    "change",
    [
        {"label_text": "long axis label"},
        {"visible": False},
        {"style": AxisGuideStyle(tick_label_font_size_px=0)},
        {"style": AxisGuideStyle(guide_margin_px=5)},
    ],
)
def test_consumed_axis_subset_rejects_unproven_combinations(change):
    x, y = guides()
    with pytest.raises(ValueError, match="consumed"):
        validate_consumed_axes((replace(x, **change), y))
    with pytest.raises(ValueError, match="exactly one"):
        validate_consumed_axes((x,))


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
@pytest.mark.parametrize("size", [(480, 360), (800, 600)])
@pytest.mark.parametrize("scale", [1.0, 1.25])
@pytest.mark.parametrize("origin", list(PixelOrigin))
def test_native_consumed_axes_frame_capture_and_landmark(size, scale, origin, tmp_path):
    from gsp_datoviz.session import DatovizSession
    from gsp.backends import SessionRequest

    width, height = size
    view = View2D("view:axes", "panel:main", x_range=(-1, 1), y_range=(-1, 1))
    scene = single_panel_scene(
        id="scene:axes",
        view2d=view,
        axis_guides=guides(),
        canvas_size=CanvasSize.host_logical_px(width, height).with_requested_device_scale(scale),
        panel_layout=ExplicitPanelLayoutV1(
            (PanelPlacement(view.panel_id, NormalizedRenderTargetRect(0.1, 0.1, 0.8, 0.8)),)
        ),
        visuals=(
            PointVisual(
                "visual:landmark",
                np.asarray([[0, 0]], dtype=np.float32),
                colors=np.asarray([[220, 60, 80, 255]], dtype=np.uint8),
                sizes=32,
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
    )
    top, bottom, left, right = 43, 48, 44, 24  # outward ticks (GSP-SCENE-032) take room
    outer_x, outer_y = width * 0.1, height * 0.1
    outer_width, outer_height = width * 0.8, height * 0.8
    y = outer_y + (top if origin is PixelOrigin.TOP_LEFT else bottom)
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:axes",
        render_target=RenderTarget(width, height, scale, pixel_origin=origin),
        panel_rect_px=LogicalPixelRect(outer_x, outer_y, outer_width, outer_height),
        plot_rect_px=LogicalPixelRect(
            outer_x + left, y, outer_width - left - right, outer_height - top - bottom
        ),
        view_id=view.id,
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene, layout_snapshot=layout)
        from io import BytesIO
        from PIL import Image

        png = renderer.capture_png_bytes()
        (tmp_path / "axes.png").write_bytes(png)
        rgba = np.asarray(Image.open(BytesIO(png)))
        red = (rgba[:, :, 0] > 170) & (rgba[:, :, 1] < 100) & (rgba[:, :, 2] < 120)
        rows, columns = np.nonzero(red)
        expected_x = (outer_x + left + (outer_width - left - right) / 2) * scale
        expected_y = (outer_y + top + (outer_height - top - bottom) / 2) * scale
        assert np.mean(columns) == pytest.approx(expected_x, abs=1)
        assert np.mean(rows) == pytest.approx(expected_y, abs=1)
        assert rgba.shape[:2] == (round(height * scale), round(width * scale))
        assert_consumed_axes_geometry(renderer)
        plot = layout.only_panel().plot_rect_px
        center = (plot.x + plot.width / 2, plot.y + plot.height / 2)
        query = session.query(
            QueryRequest(
                "query:landmark",
                view.panel_id,
                center,
                coordinate_space=QueryCoordinateSpace.PANEL,
                requested_payload=(QueryPayload.IDENTITY,),
            )
        )
        assert query.status is QueryStatus.HIT
        assert query.hits[0].visual_id == "visual:landmark"
