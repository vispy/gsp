"""GSP-SCENE-022 panel title alignment."""

import pytest
from gsp import Scene
from gsp.protocol import (
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PanelTextGuide,
    PanelTextRole,
    TitleAlignment,
)


def _scene(*guides: PanelTextGuide) -> Scene:
    return Scene(
        "scene:titles",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        panel_text_guides=guides,
    )


def test_alignment_defaults_to_center_and_coerces_strings() -> None:
    guide = PanelTextGuide("title:c", "panel:a", PanelTextRole.TITLE, "Centre")
    assert guide.alignment is TitleAlignment.CENTER
    left = PanelTextGuide("title:l", "panel:a", PanelTextRole.TITLE, "Left", alignment="left")  # type: ignore[arg-type]
    assert left.alignment is TitleAlignment.LEFT
    with pytest.raises(ValueError):
        PanelTextGuide("title:x", "panel:a", PanelTextRole.TITLE, "X", alignment="top")  # type: ignore[arg-type]


def test_a_panel_accepts_one_title_per_alignment() -> None:
    def title(i: str, a: TitleAlignment) -> PanelTextGuide:
        return PanelTextGuide(f"title:{i}", "panel:a", PanelTextRole.TITLE, i, alignment=a)

    scene = _scene(
        title("l", TitleAlignment.LEFT),
        title("c", TitleAlignment.CENTER),
        title("r", TitleAlignment.RIGHT),
    )
    assert len(scene.panel_text_guides) == 3
