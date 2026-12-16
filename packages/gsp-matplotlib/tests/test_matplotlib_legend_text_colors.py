"""Per-entry and title legend text colours in the Matplotlib adapter."""

from dataclasses import replace

import matplotlib.pyplot as plt
import pytest
from conformance.legend_support import legend_scene
from gsp_matplotlib.legends import add_legend_guide

DEFAULT = (0.1, 0.2, 0.3, 0.9)
LABEL = (1.0, 0.0, 0.0, 0.5)
TITLE = (0.0, 0.0, 1.0, 0.25)


@pytest.mark.parametrize("colored", [False, True])
def test_texts_use_their_own_colour_or_the_guide_colour(colored) -> None:
    guide = replace(legend_scene(title="Signals").legend_guides[0], text_rgba=DEFAULT)
    if colored:
        first, *others = guide.entries
        guide = replace(guide, entries=(replace(first, text_rgba=LABEL), *others), title_rgba=TITLE)
    figure, axes = plt.subplots()
    try:
        legend = add_legend_guide(axes, guide, 1.0)
        drawn = [tuple(text.get_color()) for text in legend.get_texts()]
        assert drawn == [LABEL if colored else DEFAULT, DEFAULT, DEFAULT]
        assert tuple(legend.get_title().get_color()) == (TITLE if colored else DEFAULT)
        # A separate artist alpha would override the RGBA alpha.
        assert all(t.get_alpha() is None for t in (*legend.get_texts(), legend.get_title()))
    finally:
        plt.close(figure)
