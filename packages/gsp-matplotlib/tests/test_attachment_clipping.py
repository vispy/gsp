"""Raster coverage for plot-clipped protocol artists and outside guide lanes."""

from dataclasses import replace
from pathlib import Path
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from gsp.protocol import (
    Camera3D,
    CoordinateSpace,
    OrthographicProjection3D,
    MarkerShape,
    MarkerVisual,
    SegmentVisual,
    SphereVisual,
    PanelTextGuide,
    PanelTextRole,
    TextAnchorX,
    TextAnchorY,
    TextVisual,
    View3D,
)
from gsp_matplotlib.guides import render_panel_text_guides
from gsp_matplotlib.protocol_renderer import _render_protocol_visual, render_text_visual


def _figure():
    figure = plt.figure(figsize=(4, 4), dpi=100)
    axes = figure.add_axes((0.2, 0.2, 0.6, 0.6))
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.set_axis_off()
    render_panel_text_guides(
        axes,
        (PanelTextGuide("guide:title", "panel:main", PanelTextRole.TITLE, "Guide title"),),
    )
    axes.set_xlabel("outside axis guide")
    return figure, axes


def _text(positions):
    return TextVisual(
        "visual:labels",
        tuple("MMMM" for _ in positions),
        np.asarray(positions, dtype=np.float32),
        CoordinateSpace.DATA,
        rgba=np.array([255, 0, 0, 255], dtype=np.uint8),
        font_size_px=32.0,
        anchor_x=TextAnchorX.CENTER,
        anchor_y=TextAnchorY.CENTER,
        z_order=19,
    )


def _raster(figure):
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


def _assert_coverage(clipped, unclipped, baseline):
    # The axes occupy exact pixel boundaries; ignore just the boundary pixel
    # where different export renderers can use different antialias coverage.
    inside = np.zeros(clipped.shape[:2], dtype=bool)
    inside[81:319, 81:319] = True
    outside = np.ones_like(inside)
    outside[79:321, 79:321] = False
    assert np.any(unclipped[outside] != baseline[outside])
    np.testing.assert_array_equal(clipped[outside], baseline[outside])
    np.testing.assert_array_equal(clipped[inside], unclipped[inside])
    assert np.any(clipped[inside] != baseline[inside])
    # The semantic title is still rendered above the plot.
    assert np.any(baseline[:79, :, :3] < 200)


@pytest.mark.parametrize("position", [(0, 0.5), (1, 0.5), (0.5, 0), (0.5, 1)])
def test_text_partial_glyphs_clip_at_each_edge_and_follow_pan(position):
    figure, axes = _figure()
    try:
        baseline = _raster(figure)
        (artist,) = render_text_visual(axes, _text([position]))
        clipped = _raster(figure)
        artist.set_clip_on(False)
        unclipped = _raster(figure)
        artist.set_clip_on(True)
        _assert_coverage(clipped, unclipped, baseline)
        axes.set(xlim=(10, 11), ylim=(10, 11))
        np.testing.assert_array_equal(_raster(figure), baseline)
        axes.set(xlim=(0, 1), ylim=(0, 1))
        np.testing.assert_array_equal(_raster(figure), clipped)
    finally:
        plt.close(figure)


def _export_raster(figure, path: Path):
    figure.savefig(path, dpi=100)
    if path.suffix == ".png":
        return np.asarray(Image.open(path).convert("RGBA"))
    output = path.with_suffix(".raster.png")
    if path.suffix == ".pdf":
        executable = shutil.which("pdftoppm")
        if executable is None:
            pytest.skip("PDF raster validation requires pdftoppm")
        subprocess.run(
            [executable, "-singlefile", "-r", "100", "-png", str(path), str(output)[:-4]],
            check=True,
            capture_output=True,
        )
    else:
        executable = shutil.which("inkscape")
        if executable is None:
            pytest.skip("SVG raster validation requires Inkscape")
        subprocess.run(
            [
                executable,
                str(path),
                "--export-type=png",
                "--export-dpi=100",
                "--export-background=white",
                f"--export-filename={output}",
            ],
            check=True,
            capture_output=True,
        )
    return np.asarray(Image.open(output).convert("RGBA"))


@pytest.mark.parametrize("extension", ["png", "pdf", "svg"])
def test_export_clips_text_raster_and_preserves_title(extension, tmp_path):
    figure, axes = _figure()
    try:
        baseline = _export_raster(figure, tmp_path / f"baseline.{extension}")
        artists = _render_protocol_visual(axes, _text([(0, 0.5), (1, 0.5), (0.5, 0), (0.5, 1)]))
        clipped = _export_raster(figure, tmp_path / f"clipped.{extension}")
        for artist in artists:
            artist.set_clip_on(False)
        unclipped = _export_raster(figure, tmp_path / f"unclipped.{extension}")
        _assert_coverage(clipped, unclipped, baseline)
    finally:
        plt.close(figure)


def test_billboard_redraw_keeps_plot_clip_and_overlay_order():
    figure, axes = _figure()
    try:
        # Camera looks down Z; a right-edge anchor projects to axes x=1.
        view = View3D(
            "view:3d",
            "panel:main",
            camera=Camera3D(eye=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0)),
            projection=OrthographicProjection3D(),
        )
        visual = _text([(1, 0, 0)])
        baseline = _raster(figure)
        # Mirror the live View3D redraw boundary: remove and lower again.
        for shift in (0.0, 0.05):
            moved_view = replace(
                view,
                camera=Camera3D(eye=(shift, 0, 3), target=(shift, 0, 0), up=(0, 1, 0)),
            )
            axes.axhspan(0, 1, color="blue", zorder=1)
            (artist,) = _render_protocol_visual(axes, visual, view3d=moved_view)
            clipped = _raster(figure)
            red = (clipped[:, :, 0] > 180) & (clipped[:, :, 1] < 80) & (clipped[:, :, 2] < 80)
            assert red[81:319, 81:319].any()  # Billboard remains above the opaque fill.
            assert not red[:, 321:].any()
            artist.set_clip_on(False)
            assert (_raster(figure)[:, 321:, 1] != clipped[:, 321:, 1]).any()
            artist.remove()
            axes.patches[-1].remove()
        np.testing.assert_array_equal(_raster(figure), baseline)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("family", ["marker", "segment", "sphere"])
def test_attachment_policy_keeps_collection_and_owned_stamp_clipping(family):
    figure, axes = _figure()
    try:
        baseline = _raster(figure)
        colors = np.array([[255, 0, 0, 255]], dtype=np.uint8)
        if family == "marker":
            visual = MarkerVisual(
                "visual:marker",
                np.array([[1, 0]], dtype=np.float32),
                MarkerShape.SQUARE,
                fill_colors=colors,
                sizes=48.0,
            )
            view = None
        elif family == "segment":
            visual = SegmentVisual(
                "visual:segment",
                np.array([[0, 0]], dtype=np.float32),
                np.array([[2, 0]], dtype=np.float32),
                colors,
                16.0,
            )
            view = None
        else:
            visual = SphereVisual(
                "visual:sphere",
                np.array([[1, 0, 0]], dtype=np.float32),
                0.3,
                colors,
            )
            view = View3D(
                "view:3d",
                "panel:main",
                camera=Camera3D(eye=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0)),
                projection=OrthographicProjection3D(),
            )
        _render_protocol_visual(axes, visual, view3d=view)
        raster = _raster(figure)
        outside = np.ones(raster.shape[:2], dtype=bool)
        outside[79:321, 79:321] = False
        np.testing.assert_array_equal(raster[outside], baseline[outside])
        assert np.any(raster[81:319, 81:319] != baseline[81:319, 81:319])
    finally:
        plt.close(figure)


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_live_session_pan_and_resize_clip_text_without_clipping_title(direction):
    """Exercise session frame replacement, not only raw axes limit transforms."""
    from conformance.p038_support import single_panel_scene
    from matplotlib.backend_bases import MouseEvent, ResizeEvent

    import gsp
    from gsp.protocol import View2D

    scene = single_panel_scene(
        id="scene:text-live-clip",
        visuals=(_text([(0.5, 0.5)]),),
        view2d=View2D("view:main", "panel:main", x_range=(0, 1), y_range=(0, 1)),
        panel_text_guides=(
            PanelTextGuide("guide:title", "panel:main", PanelTextRole.TITLE, "Guide title"),
        ),
    )
    with gsp.open_session("matplotlib") as session:
        result = session.display(scene)
        axes, canvas = result.axes, result.figure.canvas
        canvas.draw()
        x, y = axes.transAxes.transform((0.5, 0.5))
        dx, dy = direction
        for name, px, py in (
            ("button_press_event", x, y),
            ("motion_notify_event", x + dx * axes.bbox.width / 2, y + dy * axes.bbox.height / 2),
            ("button_release_event", x, y),
        ):
            event = MouseEvent(name, canvas, px, py, button=1)
            canvas.callbacks.process(name, event)

        for resized in (False, True):
            if resized:
                result.figure.set_size_inches(7, 5)
                canvas.callbacks.process("resize_event", ResizeEvent("resize_event", canvas))
            clipped = _raster(result.figure)
            artists = [artist for artist in axes.texts if artist.get_gid() == "visual:labels"]
            assert artists
            for artist in artists:
                artist.set_clip_on(False)
            unclipped = _raster(result.figure)
            for artist in artists:
                artist.set_visible(False)
            baseline = _raster(result.figure)
            x0, y0, x1, y1 = axes.bbox.extents
            height = clipped.shape[0]
            outside = np.ones(clipped.shape[:2], dtype=bool)
            outside[
                height - int(np.ceil(y1)) - 1 : height - int(np.floor(y0)) + 1,
                int(np.floor(x0)) - 1 : int(np.ceil(x1)) + 1,
            ] = False
            # Real glyph coverage crosses the boundary; only its inside remains.
            assert np.any(unclipped[outside] != baseline[outside])
            np.testing.assert_array_equal(clipped[outside], baseline[outside])
            assert np.any(clipped[~outside] != baseline[~outside])
            # Native pan/relayout preserves the guide above the plot.
            assert axes.title.get_text() == "Guide title"
            assert np.any(baseline[: height - int(np.ceil(y1)) - 1, :, :3] < 200)
            for artist in artists:
                artist.set_visible(True)
                artist.set_clip_on(True)
