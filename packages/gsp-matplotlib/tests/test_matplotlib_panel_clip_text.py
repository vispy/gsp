"""GSP-SCENE-026: Matplotlib clips PANEL-scoped DATA text to the panel, not the axes."""

import pytest
from conformance.panel_clip_text_support import edge_text_scene
from gsp.protocol import ClipScope


def _text_artist(scene):
    from gsp.backends import SessionRequest
    from gsp_matplotlib.session import MatplotlibSession

    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        axes = result.axes_for_panel("panel:main")
        (artist,) = [t for t in axes.texts if t.get_text() == "WWWWWWWW"]
        return artist, axes


def test_panel_scope_clips_to_the_panel_box() -> None:
    artist, axes = _text_artist(edge_text_scene())
    assert artist.get_clip_on() and artist.get_clip_path() is None
    box = artist.get_clip_box()
    assert box.x1 > axes.bbox.x1 + 10
    figure_box = axes.figure.bbox
    assert box.x1 == pytest.approx(figure_box.x1) and box.x0 == pytest.approx(figure_box.x0)


def test_plot_scope_still_clips_to_the_axes() -> None:
    artist, axes = _text_artist(edge_text_scene(ClipScope.PLOT))
    # Matplotlib stores a rectangular patch clip as the axes clip box.
    path = artist.get_clip_path()
    clip = (
        artist.get_clip_box() if path is None else path.get_fully_transformed_path().get_extents()
    )
    assert clip.x1 == pytest.approx(axes.bbox.x1)
