import numpy as np

from gsp.protocol import PrimitiveTopology, PrimitiveVisual


def test_primitivevisual_fixture_preserves_topology_and_public_indices() -> None:
    visual = PrimitiveVisual(
        id="primitive:fixture",
        topology=PrimitiveTopology.TRIANGLE_STRIP,
        positions=np.array(
            [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]],
            dtype=np.float32,
        ),
        colors=np.array(
            [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 255, 255],
            ],
            dtype=np.uint8,
        ),
        indices=np.array([0, 1, 2, 3], dtype=np.uint32),
    )
    assert visual.topology is PrimitiveTopology.TRIANGLE_STRIP
    np.testing.assert_array_equal(visual.index_values(), [0, 1, 2, 3])


def test_scalar_triangles_bind_one_scale_to_the_visual_and_colorbar() -> None:
    from dataclasses import replace
    import pytest
    from gsp import Scene
    from gsp.protocol import (
        ColorbarGuide,
        ColorMapId,
        ColorMapRef,
        ColorScale,
        LinearNormalize,
        Panel,
        ScalarColorDomain,
        ScalarColorEncoding,
        ScalarColorSlot,
        View2D,
        VisualAttachment,
        full_target_panel_layout,
    )
    from gsp.retained import prepare_retained_2d_update

    scale = ColorScale("scale:z", ColorMapRef(ColorMapId.VIRIDIS), LinearNormalize(0, 1))
    encoding = ScalarColorEncoding(
        ScalarColorSlot.COLOR,
        np.array([0.0, 0.2, 1.0]),
        scale.id,
        domain=ScalarColorDomain.VERTEX,
    )
    visual = PrimitiveVisual(
        "surface",
        PrimitiveTopology.TRIANGLE_LIST,
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        None,
        color_encoding=encoding,
    )
    guide = ColorbarGuide("guide", "panel", scale.id, (visual.id,))
    scene = Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(visual,),
        views2d=(View2D("view", "panel"),),
        attachments=(VisualAttachment(visual.id, "panel", "view"),),
        color_scales=(scale,),
        colorbar_guides=(guide,),
    )
    with pytest.raises(ValueError, match="missing color scale"):
        replace(scene, color_scales=())
    with pytest.raises(ValueError, match="ambiguous"):
        replace(scene, color_scales=(scale, scale))
    with pytest.raises(ValueError, match="panel and color scale"):
        replace(scene, colorbar_guides=(replace(guide, color_scale_id="other"),))
    shifted = replace(visual, positions=visual.positions + 1)
    retained = prepare_retained_2d_update(scene, replace(scene, visuals=(shifted,)))
    assert retained.visuals[0].color_encoding is encoding
    updated = replace(visual, color_encoding=replace(encoding, values=np.ones(3)))
    with pytest.raises(ValueError, match="color_encoding"):
        prepare_retained_2d_update(scene, replace(scene, visuals=(updated,)))
