"""Per-draw diameter rules preserve authored arrays and reject unsupported topology."""

from dataclasses import replace
import math

import numpy as np
import pytest
from gsp import Scene
from gsp.protocol import (
    CoordinateSpace,
    Panel,
    PointVisual,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.zoom_scale import ZoomScale, diameter_scale
from gsp.updates import prepare_point_update


def scene_for(rule=ZoomScale(0.5)):
    visual = PointVisual(
        "point:test",
        np.array([[0, 0]], np.float32),
        np.array([[255, 0, 0, 255]], np.uint8),
        sizes=3,
        coordinate_space=CoordinateSpace.DATA,
        zoom_scale=rule,
    )
    view = View2D("view:test", "panel:test")
    scene = Scene(
        "scene:test",
        (Panel("panel:test"),),
        full_target_panel_layout("panel:test"),
        visuals=(visual,),
        views2d=(view,),
        attachments=(VisualAttachment(visual.id, "panel:test", view.id),),
    )
    return scene, visual, view


def test_geometric_zoom_clamps_and_default():
    _, visual, view = scene_for()
    zoom = replace(view, x_range=(-0.25, 0.25), y_range=(-0.25, 0.25))
    assert diameter_scale(visual, zoom) == pytest.approx(2)
    assert diameter_scale(visual, replace(zoom, y_range=view.y_range)) == pytest.approx(
        math.sqrt(2)
    )
    assert diameter_scale(visual, replace(view, x_range=(-1e-8, 1e-8), y_range=(-1e-8, 1e-8))) == 4
    assert diameter_scale(visual, replace(view, x_range=(-100, 100), y_range=(-100, 100))) == 0.5
    assert diameter_scale(replace(visual, zoom_scale=ZoomScale()), zoom) == 1
    assert diameter_scale(visual, replace(view, x_range=(12, 14), y_range=(7, 9))) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(min_scale=0),
        dict(min_scale=2),
        dict(max_scale=0.9),
        dict(zoom_scale=float("nan")),
        dict(max_scale=float("inf")),
        dict(home_spans=(0, 1)),
        dict(home_spans=(1, float("inf"))),
    ],
)
def test_invalid_rule_rejects(kwargs):
    with pytest.raises(ValueError):
        ZoomScale(**kwargs)


def test_home_baseline_is_immutable():
    with pytest.raises(TypeError):
        ZoomScale(home_spans=[1, 2])


def test_non_linear_or_multiple_views_reject_before_render():
    scene, visual, view = scene_for()
    with pytest.raises(ValueError, match="one unlinked"):
        replace(scene, views2d=(view, replace(view, id="view:other")))
    with pytest.raises(ValueError, match="2D DATA"):
        replace(scene, visuals=(replace(visual, coordinate_space=CoordinateSpace.NDC),))


def test_replacement_refuses_transition_without_touching_original():
    scene, visual, _ = scene_for()
    before = visual.positions.tobytes()
    for replacement in (visual, replace(visual, zoom_scale=ZoomScale())):
        with pytest.raises(ValueError, match="fresh scene"):
            prepare_point_update(scene, replacement)
    fixed = replace(visual, zoom_scale=ZoomScale())
    with pytest.raises(ValueError, match="fresh scene"):
        prepare_point_update(replace(scene, visuals=(fixed,)), visual)
    assert visual.positions.tobytes() == before


def test_fingerprint_includes_opt_in_rule_and_color_replacement_refuses():
    from gsp.color_updates import color_scene_fingerprint, prepare_color_scene_update

    scene, visual, _ = scene_for()
    fixed = replace(scene, visuals=(replace(visual, zoom_scale=ZoomScale()),))
    assert color_scene_fingerprint(scene) != color_scene_fingerprint(fixed)
    with pytest.raises(ValueError, match="fresh scene"):
        prepare_color_scene_update(scene, scene, expected_revision=0, current_revision=0)


def test_retained_range_only_accepts_but_visual_changes_refuse():
    from gsp.retained import prepare_retained_2d_update

    scene, visual, view = scene_for()
    zoomed = replace(scene, views2d=(replace(view, x_range=(-0.25, 0.25)),))
    result = prepare_retained_2d_update(scene, zoomed)
    assert result.visuals[0] is visual
    with pytest.raises(ValueError, match="unchanged visual"):
        prepare_retained_2d_update(scene, replace(zoomed, visuals=(replace(visual, sizes=9),)))


def test_fixed_aspect_zoom_uses_limit_spans_and_rejects_box_adjustment():
    from gsp.protocol import AspectAdjustable, AspectPolicy

    scene, visual, view = scene_for()
    equal = replace(
        view, aspect_policy=AspectPolicy.EQUAL, aspect_adjustable=AspectAdjustable.DATALIM
    )
    replace(scene, views2d=(equal,))
    zoom = replace(equal, x_range=(-0.25, 0.25), y_range=(-0.25, 0.25))
    assert diameter_scale(visual, zoom) == 2
    for constrained in (
        replace(equal, aspect_adjustable=AspectAdjustable.BOX),
        replace(view, box_aspect=1.0),
    ):
        with pytest.raises(ValueError, match="automatic aspect"):
            replace(scene, views2d=(constrained,))
