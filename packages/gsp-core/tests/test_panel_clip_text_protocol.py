"""GSP-SCENE-026: which attachments may use ClipScope.PANEL."""

import pytest
from conformance.panel_clip_text_support import edge_text_scene
from gsp.protocol import CoordinateSpace, LayoutCapability
from gsp.scene import is_panel_clippable_text


def test_2d_data_text_is_panel_clippable() -> None:
    scene = edge_text_scene()
    by_id = {a.visual_id: a for a in scene.attachments}
    assert is_panel_clippable_text(scene, by_id["visual:text"])
    assert not is_panel_clippable_text(scene, by_id["visual:line"])


def test_axes_panel_clip_is_separate_and_opt_in() -> None:
    scene = edge_text_scene(space=CoordinateSpace.AXES)
    assert is_panel_clippable_text(scene, scene.attachment_for_visual("visual:text"))
    assert not LayoutCapability(axes_text=True, panel_clip_text=True).panel_clip_axes_text
    assert not LayoutCapability(axes_text=True, panel_clip_axes_text=True).panel_clip_text
    with pytest.raises(TypeError, match="panel_clip_axes_text"):
        LayoutCapability(panel_clip_axes_text="false")


def test_ndc_text_is_not_panel_clippable() -> None:
    scene = edge_text_scene(space=CoordinateSpace.NDC)
    assert not is_panel_clippable_text(scene, scene.attachment_for_visual("visual:text"))
