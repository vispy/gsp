"""GSP-SCENE-033: Scene.background_rgba."""

import pytest
from gsp import Scene
from gsp.protocol import ExplicitPanelLayoutV1, NormalizedRenderTargetRect, Panel, PanelPlacement


def _scene(**kw):
    layout = ExplicitPanelLayoutV1(
        (PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)
    )
    return Scene("scene:bg", (Panel("panel:a"),), layout, **kw)


def test_background_defaults_to_opaque_white():
    assert _scene().background_rgba == (1.0, 1.0, 1.0, 1.0)


def test_background_is_normalized_to_floats():
    assert _scene(background_rgba=(0, 0.5, 1, 1)).background_rgba == (0.0, 0.5, 1.0, 1.0)


@pytest.mark.parametrize(
    "rgba", [(1, 1, 1), (1.2, 0, 0, 1), (float("nan"), 0, 0, 1), (1, 1, 1, 0.5)]
)
def test_invalid_or_translucent_backgrounds_are_refused(rgba):
    with pytest.raises(ValueError, match="background_rgba"):
        _scene(background_rgba=rgba)
