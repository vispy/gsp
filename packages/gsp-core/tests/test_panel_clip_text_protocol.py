"""GSP-SCENE-026: which attachments may use ClipScope.PANEL."""

from dataclasses import replace

from conformance.panel_clip_text_support import edge_text_scene
from gsp.scene import is_panel_clippable_text


def test_2d_data_text_is_panel_clippable() -> None:
    scene = edge_text_scene()
    by_id = {a.visual_id: a for a in scene.attachments}
    assert is_panel_clippable_text(scene, by_id["visual:text"])
    assert not is_panel_clippable_text(scene, by_id["visual:line"])


def test_axes_text_is_not_panel_clippable() -> None:
    from gsp.protocol import CoordinateSpace

    scene = edge_text_scene()
    visuals = tuple(
        replace(v, coordinate_space=CoordinateSpace.AXES, positions=v.positions * 0 + 0.5)
        if v.id == "visual:text"
        else v
        for v in scene.visuals
    )
    scene = replace(scene, visuals=visuals)
    text = next(a for a in scene.attachments if a.visual_id == "visual:text")
    assert not is_panel_clippable_text(scene, text)
