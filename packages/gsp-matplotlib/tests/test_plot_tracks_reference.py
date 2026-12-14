"""Private Agg candidate consumption: actual glyph and padded four-spine proof."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib._pylab_helpers import Gcf
from gsp.protocol import (
    AxisSide,
    CanvasSize,
    FigureTitleGuideStyle,
    TrackBoxV1,
    VisualAttachment,
    resolve_track_plots,
)
from gsp.color_updates import color_scene_fingerprint
from gsp_matplotlib import _plot_tracks as consumer


from conformance.plot_tracks_support import candidate


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("size", [(600, 600, 100), (800, 600, 100), (864, 864, 144)])
@pytest.mark.parametrize("stroke", [1.0, 7.0])
def test_fixed_scaled_actual_ink_spines_and_two_identical_observations(
    weighted, size, stroke, tmp_path
):
    scene, req, bands = candidate(weighted, *size, stroke=stroke)
    before = color_scene_fingerprint(scene)
    managers = tuple(Gcf.get_all_fig_managers())
    frame, result = consumer.render_plot_tracks(scene, req, bands)
    try:
        assert frame.measurements.round_index == 2
        assert frame.measurements.request == req
        assert frame.measurements.title_ink_px is not None
        assert frame.panels[0].plot_px == resolve_track_plots(req)[0]
        assert result.layout_was_consumed and len(result.panel_axes) == 4
        assert result.figure.canvas.get_width_height() == size[:2]
        for panel in frame.panels:
            ax = result.axes_for_panel(panel.panel_id)
            assert all(ax.spines[side.value].get_visible() for side in AxisSide)
            assert not len(ax.get_xticks()) and not len(ax.get_yticks())
            assert result.layout_snapshot.panel(panel.panel_id).plot_rect_px.x == panel.plot_px.left
        assert color_scene_fingerprint(scene) == before
        assert tuple(Gcf.get_all_fig_managers()) == managers
        result.figure.canvas.print_png(tmp_path / "candidate.png")
    finally:
        result.figure.clear()


def test_padded_comparison_runs_for_title_labels_and_every_spine(monkeypatch):
    scene, req, bands = candidate(stroke=9.0)
    actual = consumer._artist_ink
    measured = []

    def observe(artist, *args):
        answer = actual(artist, *args)
        measured.append(type(artist).__name__)
        return answer

    monkeypatch.setattr(consumer, "_artist_ink", observe)
    frame, result = consumer.render_plot_tracks(scene, req, bands)
    result.figure.clear()
    assert frame.measurements.round_index == 2
    assert measured.count("Spine") == 32
    assert measured.count("Text") == 10


@pytest.mark.parametrize("case", ["reserve", "label", "title"])
def test_actual_ink_refuses_insufficient_reserves_and_glyph_clipping(case, monkeypatch):
    scene, req, bands = candidate()
    if case == "reserve":
        bands = tuple(replace(b, left_px=0, top_px=0, right_px=0, bottom_px=0) for b in bands)
    elif case == "label":
        visuals = (
            replace(scene.visuals[0], texts=("Wide label " * 10,), font_size_px=256.0),
            *scene.visuals[1:],
        )
        scene = replace(scene, visuals=visuals)
    else:
        scene = replace(
            scene,
            figure_title_guides=(
                replace(
                    scene.figure_title_guides[0], style=FigureTitleGuideStyle(font_size_px=100.0)
                ),
            ),
        )
    figs = []
    figure = consumer.Figure

    def allocate(*args, **kwargs):
        result = figure(*args, **kwargs)
        figs.append(result)
        return result

    monkeypatch.setattr(consumer, "Figure", allocate)
    with pytest.raises(ValueError):
        consumer.render_plot_tracks(scene, req, bands)
    assert len(figs) == 1 and not figs[0].axes and not figs[0].texts


@pytest.mark.parametrize(
    "case", ["request", "bands", "viewport", "size", "style", "hidden", "extra"]
)
def test_preflight_refusal_happens_before_figure_allocation(case, monkeypatch):
    scene, req, bands = candidate()
    if case == "request":
        scene = replace(
            scene, views2d=(replace(scene.views2d[0], x_range=(0, 2)), *scene.views2d[1:])
        )
    elif case == "bands":
        bands = tuple(reversed(bands))
    elif case == "viewport":
        req = replace(
            req,
            target=replace(
                req.target, framebuffer_width_px=601, viewport_px=TrackBoxV1(1, 0, 601, 600)
            ),
        )
    elif case == "size":
        scene = replace(scene, canvas_size=CanvasSize.reference_px(800, 600))
    elif case == "style":
        scene = replace(
            scene,
            axis_guides=(
                replace(scene.axis_guides[0], tick_marks_visible=True),
                *scene.axis_guides[1:],
            ),
        )
    elif case == "hidden":
        scene = replace(
            scene,
            attachments=(replace(scene.attachments[0], visible=False), *scene.attachments[1:]),
        )
    else:
        scene = replace(
            scene,
            visuals=scene.visuals + (replace(scene.visuals[0], id="extra"),),
            attachments=scene.attachments + (VisualAttachment("extra", "p0", "v0"),),
        )
    monkeypatch.setattr(
        consumer, "Figure", lambda *args, **kwargs: pytest.fail("allocated before preflight")
    )
    with pytest.raises((ValueError, TypeError)):
        consumer.render_plot_tracks(scene, req, bands)


def test_no_convergence_cleans_candidate_and_does_not_change_source(monkeypatch):
    scene, req, bands = candidate()
    before = color_scene_fingerprint(scene)
    original_draw = consumer.FigureCanvasAgg.draw
    counts = {"draw": 0}
    figs = []
    figure = consumer.Figure

    def allocate(*args, **kwargs):
        fig = figure(*args, **kwargs)
        figs.append(fig)
        return fig

    def oscillate(canvas):
        original_draw(canvas)
        counts["draw"] += 1
        rgba = np.asarray(canvas.buffer_rgba())
        rgba[0, 0, 0] = counts["draw"] % 2

    monkeypatch.setattr(consumer, "Figure", allocate)
    monkeypatch.setattr(consumer.FigureCanvasAgg, "draw", oscillate)
    with pytest.raises(ValueError, match="eight rounds"):
        consumer.render_plot_tracks(scene, req, bands)
    assert counts["draw"] == 8
    assert all(not fig.axes and not fig.texts for fig in figs)
    assert color_scene_fingerprint(scene) == before


def test_draw_exception_and_missing_actual_glyph_cleanup(monkeypatch):
    scene, req, bands = candidate()
    figs = []
    figure = consumer.Figure

    def allocate(*args, **kwargs):
        fig = figure(*args, **kwargs)
        figs.append(fig)
        return fig

    monkeypatch.setattr(consumer, "Figure", allocate)

    class MissingGlyphFont:
        def get_char_index(self, codepoint):
            return 0

    monkeypatch.setattr(consumer, "get_font", lambda path: MissingGlyphFont())
    with pytest.raises(ValueError, match="lacks a required glyph"):
        consumer.render_plot_tracks(scene, req, bands)
    assert all(not fig.axes and not fig.texts for fig in figs)


def test_draw_failure_cleans_private_candidate(monkeypatch):
    scene, req, bands = candidate()
    figs = []
    figure = consumer.Figure

    def allocate(*args, **kwargs):
        fig = figure(*args, **kwargs)
        figs.append(fig)
        return fig

    def fail_draw(canvas):
        raise RuntimeError("injected Agg draw failure")

    monkeypatch.setattr(consumer, "Figure", allocate)
    monkeypatch.setattr(consumer.FigureCanvasAgg, "draw", fail_draw)
    with pytest.raises(RuntimeError, match="injected Agg"):
        consumer.render_plot_tracks(scene, req, bands)
    assert len(figs) == 1 and not figs[0].axes and not figs[0].texts


def test_source_change_after_draw_refuses_without_returning_candidate(monkeypatch):
    scene, req, bands = candidate()
    figs = []
    figure = consumer.Figure
    draw = consumer.FigureCanvasAgg.draw

    def allocate(*args, **kwargs):
        fig = figure(*args, **kwargs)
        figs.append(fig)
        return fig

    def changed(canvas):
        draw(canvas)
        object.__setattr__(scene.axis_guides[0].style, "spine_width_px", 2.0)

    monkeypatch.setattr(consumer, "Figure", allocate)
    monkeypatch.setattr(consumer.FigureCanvasAgg, "draw", changed)
    with pytest.raises(ValueError, match="source changed"):
        consumer.render_plot_tracks(scene, req, bands)
    assert len(figs) == 1 and not figs[0].axes and not figs[0].texts


def test_restored_request_and_hostile_fields_refuse_without_callbacks_or_allocation(monkeypatch):
    class Meta(type):
        def __eq__(cls, other):
            raise AssertionError("type equality hook")

    class Hostile(metaclass=Meta):
        def __float__(self):
            raise AssertionError("conversion hook")

        def __len__(self):
            raise AssertionError("length hook")

    monkeypatch.setattr(
        consumer, "Figure", lambda *args, **kwargs: pytest.fail("allocated before validation")
    )
    for corruption in ("views", "width", "text"):
        scene, req, bands = candidate()
        if corruption == "views":
            object.__setattr__(req, "views", Hostile())
        elif corruption == "width":
            object.__setattr__(scene.axis_guides[0].style, "spine_width_px", Hostile())
        else:
            object.__setattr__(scene.visuals[0], "font_size_px", Hostile())
        with pytest.raises((ValueError, TypeError)):
            consumer.render_plot_tracks(scene, req, bands)
