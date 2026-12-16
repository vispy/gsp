"""guide.legend.v1: semantic validation of legend guides and their scene links."""

from dataclasses import replace

import pytest
from conformance.legend_support import BLUE, legend_scene
from gsp import Scene
from gsp.protocol import (
    LEGEND_GUIDE_CONTRACT,
    GuideQueryPolicy,
    LegendEntry,
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    LegendLayout,
    LegendLocation,
    LegendMarker,
    MarkerShape,
    StrokeCap,
    TextMarkup,
)


def _line() -> LegendHandle:
    return LegendHandle(LegendHandleKind.LINE, BLUE, 1.5)


def test_contract_name_and_location_fractions() -> None:
    assert LegendEntry("two\nlines", _line()).label == "two\nlines"
    assert LEGEND_GUIDE_CONTRACT == "guide.legend.v1"
    assert LegendLocation.UPPER_RIGHT.fractions == (1.0, 0.0)
    assert LegendLocation.LOWER_CENTER.fractions == (0.5, 1.0)
    assert LegendLocation("center-left").fractions == (0.0, 0.5)


def test_guide_keeps_entry_order_and_deduplicates_links() -> None:
    guide = LegendGuide(
        "guide:l",
        "panel:main",
        [
            LegendEntry("b", _line(), ("visual:2", "visual:1")),
            LegendEntry("a", _line(), ("visual:1",)),
        ],
    )
    assert [entry.label for entry in guide.entries] == ["b", "a"]
    assert guide.linked_visual_ids == ("visual:2", "visual:1")
    assert guide.entries[0].handle.cap is StrokeCap.SQUARE


@pytest.mark.parametrize(
    "make",
    [
        lambda: LegendGuide("guide:l", "panel:main", ()),
        lambda: LegendEntry("two\rlines", _line()),
        lambda: LegendEntry("two\n \nlines", _line()),
        lambda: LegendEntry("two\n$x$", _line(), markup=TextMarkup.MATHTEXT),
        lambda: LegendEntry("  ", _line()),
        lambda: LegendGuide("guide:l", "panel:main", (LegendEntry("a", _line()),), title="t\nx"),
        lambda: LegendHandle(LegendHandleKind.LINE, BLUE, 0.0),
        lambda: LegendHandle(LegendHandleKind.MARKER, BLUE),
        lambda: LegendHandle(
            LegendHandleKind.PATCH, BLUE, marker=LegendMarker(MarkerShape.DISC, 4.0, BLUE)
        ),
        lambda: LegendHandle(LegendHandleKind.PATCH, (1.0, 0.0, 0.0)),
        lambda: LegendHandle(LegendHandleKind.PATCH, (2.0, 0.0, 0.0, 1.0)),
        lambda: LegendMarker(MarkerShape.DISC, 0.0, BLUE),
        lambda: LegendLayout(font_size_px=0.0),
        lambda: LegendLayout(border_pad_px=-1.0),
        lambda: LegendLayout(columns=0),
        lambda: LegendLayout(columns=True),
        lambda: LegendLayout(columns=2.0),
        lambda: LegendLayout(column_spacing_px=-1.0),
        lambda: LegendGuide(
            "guide:l",
            "panel:main",
            (LegendEntry("a", _line()),),
            query_policy=GuideQueryPolicy.QUERYABLE,
        ),
    ],
)
def test_invalid_legend_records_are_refused(make) -> None:
    with pytest.raises((ValueError, TypeError)):
        make()


def test_scene_accepts_legend_linked_to_its_panel_visuals() -> None:
    scene = legend_scene()
    assert scene.legend_guides[0].linked_visual_ids == ("visual:a", "visual:b")


def test_scene_refuses_unknown_panel_unknown_visual_and_duplicate_ids() -> None:
    scene = legend_scene()
    guide = scene.legend_guides[0]
    fields = {name: getattr(scene, name) for name in Scene.__dataclass_fields__}
    with pytest.raises(ValueError, match="unknown panel_id"):
        Scene(**{**fields, "legend_guides": (replace(guide, panel_id="panel:other"),)})
    bad_entry = LegendEntry("x", _line(), ("visual:missing",))
    with pytest.raises(ValueError, match="not attached to its panel"):
        Scene(**{**fields, "legend_guides": (replace(guide, entries=(bad_entry,)),)})
    with pytest.raises(ValueError, match="unique ids"):
        Scene(**{**fields, "legend_guides": (guide, guide)})


def test_frame_shadow_is_optional_and_bounded_to_visible_frames():
    from gsp.protocol import LegendFrame

    assert LegendFrame().shadow_offset_px == 0
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LegendFrame(shadow_offset_px=value)
    with pytest.raises(ValueError):
        LegendFrame(visible=False, shadow_offset_px=2)


def test_legend_strokes_are_bounded_and_validated():
    from gsp.protocol import LegendStroke

    interval = LegendStroke((0, -5), (0, 5), 1, BLUE)
    assert LegendHandle(LegendHandleKind.LINE, strokes=(interval,)).strokes == (interval,)
    with pytest.raises(ValueError):
        replace(interval, start=(0, float("nan")))
    with pytest.raises(ValueError):
        replace(interval, end=interval.start)
    with pytest.raises(ValueError):
        replace(_line(), strokes=(interval,) * 9)
    with pytest.raises(ValueError):
        LegendHandle(LegendHandleKind.PATCH, strokes=(interval,))
