"""Real Matplotlib artist bounds for the bounded consumed-axis session slice."""

from dataclasses import replace

import matplotlib.pyplot as plt
import pytest
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    PixelOrigin,
    View2D,
)
from gsp_matplotlib.session import MatplotlibSession


def scene(size, scale, style=AxisGuideStyle()):
    view = View2D("view:axes", "panel:main", x_range=(-1, 1), y_range=(-1, 1))
    return single_panel_scene(
        id="scene:axes",
        view2d=view,
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, style=style),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, style=style),
        ),
        canvas_size=CanvasSize.host_logical_px(*size).with_requested_device_scale(scale),
    )


@pytest.mark.parametrize("size", [(480, 360), (800, 600)])
@pytest.mark.parametrize("scale", [1.0, 1.25])
@pytest.mark.parametrize("origin", list(PixelOrigin))
def test_consumed_session_axes_keep_drawn_plot_and_guide_fit(size, scale, origin, tmp_path):
    source = scene(size, scale, AxisGuideStyle(tick_label_font_size_px=12, tick_width_px=1.2))
    with MatplotlibSession(request=SessionRequest()) as session:
        initial = session.render(source)
        layout = initial.layout_snapshot
        if origin is PixelOrigin.BOTTOM_LEFT:
            h = layout.render_target.logical_height_px
            panel = layout.only_panel()

            def flip(rect):
                return replace(rect, y=h - rect.y - rect.height)

            layout = replace(
                layout,
                render_target=replace(layout.render_target, pixel_origin=origin),
                panels=(
                    replace(
                        panel,
                        panel_rect_px=flip(panel.panel_rect_px),
                        plot_rect_px=flip(panel.plot_rect_px),
                    ),
                ),
            )
        result = session.render(source, layout_snapshot=layout, target=tmp_path / "axes.png")
        box = result.axes.get_window_extent()
        plot = layout.only_panel().plot_rect_px
        bottom = size[1] - plot.y - plot.height if origin is PixelOrigin.TOP_LEFT else plot.y
        assert (
            box.x0 / scale,
            box.y0 / scale,
            box.width / scale,
            box.height / scale,
        ) == pytest.approx((plot.x, bottom, plot.width, plot.height), abs=0.01)
        assert result.layout_was_consumed
        assert result.axes.get_xticklabels()[0].get_fontsize() == pytest.approx(9)
    plt.close("all")


def test_consumed_session_rejects_nonempty_axis_labels_and_overflow():
    source = scene((480, 360), 1)
    with MatplotlibSession(request=SessionRequest()) as session:
        layout = session.render(source).layout_snapshot
        invalid = replace(
            source,
            axis_guides=(replace(source.axis_guides[0], label_text="x"), source.axis_guides[1]),
        )
        with pytest.raises(ValueError, match="empty axis labels"):
            session.render(invalid, layout_snapshot=layout)
        oversized = replace(
            source,
            axis_guides=tuple(
                replace(g, style=AxisGuideStyle(tick_label_font_size_px=100))
                for g in source.axis_guides
            ),
        )
        with pytest.raises(ValueError, match="does not fit"):
            session.render(oversized, layout_snapshot=layout)
    plt.close("all")
