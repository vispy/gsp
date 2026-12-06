"""Ordinary native axes and DATA visuals must share one resolved plot rectangle."""

from io import BytesIO
import json
import os

import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    PanelTextGuide,
    PanelTextRole,
    PointVisual,
    View2D,
)
from gsp_datoviz.session import DatovizSession


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
@pytest.mark.parametrize("size", [(480, 360), (800, 600)])
@pytest.mark.parametrize("scale", [1.0, 1.25])
@pytest.mark.parametrize("title", [False, True])
def test_ordinary_native_axis_zero_anchors_match_rendered_data_origin(size, scale, title, tmp_path):
    import datoviz as dvz
    from PIL import Image

    width, height = size
    view = View2D("view:landmarks", "panel:main", x_range=(-1, 1), y_range=(-1, 1))
    scene = single_panel_scene(
        id="scene:axis-landmarks",
        view2d=view,
        canvas_size=CanvasSize.host_logical_px(width, height).with_requested_device_scale(scale),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT),
        ),
        panel_text_guides=(
            (PanelTextGuide("guide:title", view.panel_id, PanelTextRole.TITLE, "Origin landmark"),)
            if title
            else ()
        ),
        visuals=(
            PointVisual(
                "visual:origin",
                np.asarray([[0, 0]], dtype=np.float32),
                colors=np.asarray([[230, 60, 60, 255]], dtype=np.uint8),
                sizes=24,
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        assert renderer.consumed_layout_snapshot is None
        png = renderer.capture_png_bytes()
        (tmp_path / "origin.png").write_bytes(png)
        rgba = np.asarray(Image.open(BytesIO(png)))
        assert rgba.shape[:2] == (round(height * scale), round(width * scale))
        red = (rgba[:, :, 0] > 170) & (rgba[:, :, 1] < 100) & (rgba[:, :, 2] < 100)
        rows, columns = np.nonzero(red)
        assert len(rows) > 20
        center = (float(np.mean(columns) / scale), float(np.mean(rows) / scale))
        snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
        assert snapshot
        try:
            info = dvz.DvzPanelFrameInfo()
            assert dvz.dvz_panel_frame_info(snapshot, info)
            guides = []
            for index in range(dvz.dvz_panel_frame_guide_count(snapshot)):
                guide = dvz.DvzGuideLayout()
                assert dvz.dvz_panel_frame_guide_layout(snapshot, index, guide)
                guides.append(guide)
            axis_ids = {
                "x": next(g.guide_id for g in guides if g.role == dvz.DVZ_GUIDE_ROLE_X_AXIS),
                "y": next(g.guide_id for g in guides if g.role == dvz.DVZ_GUIDE_ROLE_Y_AXIS),
            }
            zero = {
                dimension: next(
                    g
                    for g in guides
                    if g.guide_id == axis_id
                    and g.role == dvz.DVZ_GUIDE_ROLE_AXIS_TICK_LABEL
                    and g.has_data_value
                    and g.has_anchor
                    and abs(g.data_value) < 1e-12
                )
                for dimension, axis_id in axis_ids.items()
            }
            anchor = (float(zero["x"].anchor_px[0]), float(zero["y"].anchor_px[1]))
            evidence = {
                "requested_size": list(size),
                "requested_scale": scale,
                "title": title,
                "red_centroid_logical_px": center,
                "zero_tick_anchor_logical_px": anchor,
                "delta_logical_px": [center[i] - anchor[i] for i in range(2)],
                "plot_rect_logical_px": {
                    name: getattr(info.plot_rect_px, name) for name in ("x", "y", "width", "height")
                },
                "zero_guide_ids": axis_ids,
            }
            (tmp_path / "landmarks.json").write_text(json.dumps(evidence, indent=2) + "\n")
            assert center == pytest.approx(anchor, abs=1)
        finally:
            dvz.dvz_panel_frame_unref(snapshot)
