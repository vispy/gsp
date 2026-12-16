"""guide.legend.v1: optional per-entry and title text colours."""

from dataclasses import replace

import pytest
from conformance.legend_support import RED, legend_scene


def test_text_colours_default_to_the_guide_colour() -> None:
    guide = legend_scene(title="T").legend_guides[0]
    assert guide.text_rgba == (0.0, 0.0, 0.0, 1.0)
    assert guide.title_rgba is None
    assert all(entry.text_rgba is None for entry in guide.entries)


def test_text_colours_keep_alpha_and_become_float_tuples() -> None:
    guide = legend_scene(title="T").legend_guides[0]
    entry = replace(guide.entries[0], text_rgba=[1, 0, 0, 0.25])
    assert entry.text_rgba == (1.0, 0.0, 0.0, 0.25)
    assert isinstance(entry.text_rgba, tuple)
    assert replace(guide, title_rgba=[0, 0, 1, 0]).title_rgba == (0.0, 0.0, 1.0, 0.0)


@pytest.mark.parametrize(
    "rgba", [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, float("nan")), (), 1.0]
)
def test_invalid_text_colours_are_refused(rgba) -> None:
    guide = legend_scene(title="T").legend_guides[0]
    with pytest.raises((ValueError, TypeError), match="text_rgba"):
        replace(guide.entries[0], text_rgba=rgba)
    with pytest.raises((ValueError, TypeError), match="title_rgba"):
        replace(guide, title_rgba=rgba)


def test_title_colour_requires_a_title() -> None:
    with pytest.raises(ValueError, match="requires a title"):
        replace(legend_scene().legend_guides[0], title_rgba=RED)
