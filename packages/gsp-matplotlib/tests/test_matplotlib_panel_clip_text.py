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


def test_axes_panel_clip_tracks_panel_and_preserves_anchor_under_navigation() -> None:
    from gsp.protocol import CoordinateSpace
    from gsp_matplotlib.capabilities import capability_snapshot

    assert capability_snapshot().layout_capability.panel_clip_axes_text
    artist, axes = _text_artist(edge_text_scene(space=CoordinateSpace.AXES))
    assert artist.get_transform() is axes.transAxes
    assert artist.get_clip_on() and artist.get_clip_path() is None
    assert artist.get_clip_box().bounds == pytest.approx(axes.figure.bbox.bounds)
    assert artist.get_clip_box().x1 > axes.bbox.x1
    before = artist.get_window_extent().bounds
    axes.set_xlim(100, 200)
    axes.set_ylim(-5, 5)
    assert artist.get_window_extent().bounds == pytest.approx(before)
    axes.figure.set_size_inches(8, 6)
    assert artist.get_clip_box().bounds == pytest.approx(axes.figure.bbox.bounds)
    assert artist.get_position() == pytest.approx((0.95, 0.8))


def test_axes_plot_clip_remains_plot_scoped() -> None:
    from gsp.protocol import CoordinateSpace

    artist, axes = _text_artist(edge_text_scene(ClipScope.PLOT, space=CoordinateSpace.AXES))
    assert artist.get_clip_on()
    assert artist.get_clip_box().bounds == pytest.approx(axes.bbox.bounds)


def test_axes_panel_clip_refuses_legacy_capabilities() -> None:
    from types import SimpleNamespace

    from gsp.backends import SessionRequest
    from gsp.protocol import CoordinateSpace
    from gsp_matplotlib.session import MatplotlibSession

    with MatplotlibSession(request=SessionRequest()) as session:
        session.capabilities = SimpleNamespace(
            layout_capability=SimpleNamespace(axes_text=True, panel_clip_text=True)
        )
        with pytest.raises(ValueError, match="panel_clip_axes_text"):
            session.render(edge_text_scene(space=CoordinateSpace.AXES))
