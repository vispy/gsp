"""Per-entry and title legend text colours in the Datoviz adapter (no GPU)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from conformance.legend_support import legend_scene
from gsp_datoviz import legends
from gsp_datoviz.legends import _TextMetrics

DEFAULT = (0.1, 0.2, 0.3, 0.9)
LABEL = (1.0, 0.0, 0.0, 0.5)
TITLE = (0.0, 0.0, 1.0, 0.25)


@pytest.mark.parametrize("colored", [False, True])
def test_texts_use_their_own_colour_or_the_guide_colour(monkeypatch, colored) -> None:
    guide = replace(legend_scene(title="Signals").legend_guides[0], text_rgba=DEFAULT)
    if colored:
        first, *others = guide.entries
        guide = replace(guide, entries=(replace(first, text_rgba=LABEL), *others), title_rgba=TITLE)
    monkeypatch.setattr(
        legends,
        "_panel_local_rects",
        lambda dvz, panel: ((60.0, 40.0, 400.0, 380.0), (640.0, 480.0)),
    )
    monkeypatch.setattr(
        legends, "_measure", lambda *args, **kwargs: _TextMetrics((30.0, 50.0, 40.0), 60.0)
    )
    for name in ("_add_triangles", "_add_path", "_add_marker"):
        monkeypatch.setattr(legends, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        legends,
        "_add_text",
        lambda renderer, string, position, anchor, size, rgba, markup: (string, rgba),
    )
    renderer = SimpleNamespace(dvz=None, panel=None, scene=None, _canvas_px_scale=lambda: 1.0)
    native = legends.add_legend_guide(renderer, guide)
    assert native["labels"] == [
        ("first", LABEL if colored else DEFAULT),
        ("second", DEFAULT),
        ("third", DEFAULT),
    ]
    assert native["title"] == ("Signals", TITLE if colored else DEFAULT)
