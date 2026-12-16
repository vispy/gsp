"""guide.legend.v1 realized as one native Matplotlib legend."""

import matplotlib.pyplot as plt
import pytest
from conformance.legend_support import BLUE, GREEN, RED, legend_scene
from gsp.backends import SessionRequest
from gsp.protocol import LegendLayout, LegendLocation
from gsp_matplotlib.session import MatplotlibSession


@pytest.mark.parametrize(
    ("location", "loc"),
    [(LegendLocation.UPPER_RIGHT, 1), (LegendLocation.LOWER_LEFT, 3), (LegendLocation.CENTER, 10)],
)
def test_legend_entries_handles_and_geometry(location, loc) -> None:
    scene = legend_scene(location, title="Signals")
    session = MatplotlibSession(request=SessionRequest())
    try:
        result = session.render(scene)
        legend = result.axes.get_legend()
        assert legend is not None and legend._loc == loc
        assert [t.get_text() for t in legend.get_texts()] == ["first", "second", "third"]
        assert legend.get_title().get_text() == "Signals"
        line, marked, patch = legend.legend_handles
        assert line.get_color() == RED and line.get_marker() in ("None", "none")
        assert marked.get_color() == BLUE and marked.get_marker() == "o"
        assert tuple(patch.get_facecolor()) == GREEN
        guide = scene.legend_guides[0]
        dpi = result.figure.dpi
        assert legend._fontsize == pytest.approx(guide.layout.font_size_px * 72.0 / dpi)
        frame = legend.get_frame()
        assert tuple(frame.get_facecolor()) == pytest.approx(guide.frame.face_rgba)
        assert legend.handlelength * legend._fontsize == pytest.approx(
            guide.layout.handle_length_px * 72.0 / dpi
        )
        # The box stays inside the axes on every side.
        result.figure.canvas.draw()
        box, axes = legend.get_window_extent(), result.axes.bbox
        assert axes.x0 <= box.x0 < box.x1 <= axes.x1
        assert axes.y0 <= box.y0 < box.y1 <= axes.y1
    finally:
        plt.close("all")
        session.close()


def test_legend_columns_map_to_ncols_and_columnspacing() -> None:
    layout = LegendLayout(columns=3, column_spacing_px=20.0)
    scene = legend_scene(layout=layout)
    session = MatplotlibSession(request=SessionRequest())
    try:
        legend = session.render(scene).axes.get_legend()
        assert legend._ncols == 3
        assert legend.columnspacing == pytest.approx(20.0 / layout.font_size_px)
    finally:
        plt.close("all")
        session.close()


def test_shadow_uses_canvas_pixels():
    from dataclasses import replace
    from gsp.protocol import LegendFrame

    scene = legend_scene()
    guide = replace(scene.legend_guides[0], frame=LegendFrame(shadow_offset_px=4))
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(replace(scene, legend_guides=(guide,)))
        legend = result.axes.get_legend()
        assert legend.shadow
        offset = 4 * 72 / result.figure.dpi
        assert legend._shadow_props == pytest.approx({"ox": offset, "oy": -offset})


def test_legend_strokes_precede_line_and_scale_from_box_center():
    from dataclasses import replace
    from gsp.protocol import LegendStroke
    from gsp_matplotlib.legends import add_legend_guide

    guide = legend_scene().legend_guides[0]
    entry = guide.entries[0]
    stroke = LegendStroke((0, -3), (0, 5), 1, BLUE)
    guide = replace(
        guide, entries=(replace(entry, handle=replace(entry.handle, strokes=(stroke,))),)
    )
    f, a = plt.subplots()
    try:
        legend = add_legend_guide(a, guide, 2)
        f.canvas.draw()
        box = legend._legend_handle_box.get_children()[0].get_children()[0].get_children()[0]
        bar, line = box.get_children()
        assert bar.get_linewidth() == 2
        assert list(bar.get_ydata()) == pytest.approx(
            [line.get_ydata()[0] - 6, line.get_ydata()[0] + 10]
        )
        assert bar.get_color() == BLUE
    finally:
        plt.close(f)


def test_plain_multiline_labels_keep_their_native_row():
    from dataclasses import replace

    scene = legend_scene()
    guide = scene.legend_guides[0]
    entries = (replace(guide.entries[0], label="two\nlines"), *guide.entries[1:])
    scene = replace(scene, legend_guides=(replace(guide, entries=entries),))
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        result.figure.canvas.draw()
        legend = result.axes.get_legend()
        first, second, _ = legend.get_texts()
        assert first.get_text() == "two\nlines"
        assert first.get_window_extent().height > second.get_window_extent().height
        assert first.get_window_extent().y0 > second.get_window_extent().y1


def test_multiple_legend_guides_survive_axes_legend_replacement():
    from dataclasses import replace
    from matplotlib.legend import Legend
    from gsp_matplotlib.legends import add_legend_guides

    first = legend_scene(title="First").legend_guides[0]
    second = replace(first, id="guide:second", title="Second", location=LegendLocation.LOWER_LEFT)
    fig, ax = plt.subplots()
    try:
        add_legend_guides(ax, (first, second), 1.0)
        legends = [a for a in ax.get_children() if isinstance(a, Legend)]
        assert [a.get_title().get_text() for a in legends] == ["First", "Second"]
    finally:
        plt.close(fig)
