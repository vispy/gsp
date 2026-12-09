"""GSP-SCENE-017 figure title guide validation."""

from dataclasses import replace

import numpy as np
import pytest
from gsp import Scene
from gsp.protocol import (
    CanvasSize,
    ExplicitPanelLayoutV1,
    FigureImageLayer,
    FigureLayerPhase,
    FigureTitleGuide,
    FigureTitleGuideStyle,
    GuideQueryPolicy,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
)

BAND = NormalizedRenderTargetRect(0.0, 0.0, 1.0, 0.1)


def _scene(*guides: FigureTitleGuide, top: float = 0.1, **kwargs) -> Scene:
    placements = (
        PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, top, 0.5, 1.0 - top)),
        PanelPlacement("panel:b", NormalizedRenderTargetRect(0.5, top, 0.5, 1.0 - top)),
    )
    return Scene(
        "scene:titled",
        (Panel("panel:a"), Panel("panel:b")),
        ExplicitPanelLayoutV1(placements),
        figure_title_guides=guides,
        **kwargs,
    )


def test_band_touching_panels_is_accepted_and_tuple_owned() -> None:
    guide = FigureTitleGuide("guide:figure-title", "Overview", BAND)
    scene = _scene(*[guide])
    assert scene.figure_title_guides == (guide,)
    assert guide.query_policy is GuideQueryPolicy.NON_QUERYABLE
    assert guide.style == FigureTitleGuideStyle()
    assert _scene().figure_title_guides == ()


def test_style_values_are_validated_and_normalized() -> None:
    style = FigureTitleGuideStyle(font_size_px=20, bold=True, color_rgba=(1, 0, 0, 1))
    assert style.color_rgba == (1.0, 0.0, 0.0, 1.0)
    for bad in ({"font_size_px": 0}, {"font_size_px": float("nan")}):
        with pytest.raises(ValueError, match="font_size_px"):
            FigureTitleGuideStyle(**bad)
    with pytest.raises(ValueError, match="color_rgba"):
        FigureTitleGuideStyle(color_rgba=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="color_rgba"):
        FigureTitleGuideStyle(color_rgba=(2.0, 0.0, 0.0, 1.0))
    with pytest.raises(TypeError, match="bold"):
        FigureTitleGuideStyle(bold=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "match"), [("", "non-empty"), ("two\nlines", "single line"), ("a\rb", "single")]
)
def test_text_must_be_one_nonempty_line(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FigureTitleGuide("guide:t", text, BAND)


def test_guide_rejects_queryable_policy_and_untyped_fields() -> None:
    with pytest.raises(ValueError, match="non-queryable"):
        FigureTitleGuide("guide:t", "T", BAND, query_policy=GuideQueryPolicy.QUERYABLE)
    with pytest.raises(TypeError, match="rect"):
        FigureTitleGuide("guide:t", "T", (0, 0, 1, 0.1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="style"):
        FigureTitleGuide("guide:t", "T", BAND, style={})  # type: ignore[arg-type]


def test_scene_rejects_overlap_duplicates_and_collisions() -> None:
    guide = FigureTitleGuide("guide:figure-title", "Overview", BAND)
    with pytest.raises(ValueError, match="intersects panel allocation 'panel:a'"):
        _scene(guide, top=0.05)
    with pytest.raises(ValueError, match="at most one"):
        _scene(guide, replace(guide, id="guide:second"))
    with pytest.raises(ValueError, match="collide"):
        _scene(replace(guide, id="panel:a"))
    with pytest.raises(TypeError, match="FigureTitleGuide"):
        _scene(object())  # type: ignore[arg-type]


def test_figure_layers_reject_figure_titles_like_other_guides() -> None:
    layer = FigureImageLayer(
        "layer:under", np.zeros((4, 4, 4), np.uint8), FigureLayerPhase.UNDERLAY, 0
    )
    with pytest.raises(ValueError, match="without semantic guides"):
        _scene(
            FigureTitleGuide("guide:t", "T", BAND),
            figure_layers=(layer,),
            canvas_size=CanvasSize.reference_px(4, 4, reference_dpi=96),
        )
