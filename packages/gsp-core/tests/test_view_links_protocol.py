"""GSP-SCENE-020 independent tick visibility and GSP-SCENE-021 View2D range links."""

from __future__ import annotations

import pytest
from gsp import Scene
from gsp.protocol import (
    AspectPolicy,
    AxisDimension,
    AxisGuide,
    AxisSide,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    View2D,
    View2DLink,
    linked_view2d_updates,
)


def _scene(*views: View2D, links: tuple[View2DLink, ...] = ()) -> Scene:
    count = len(views)
    return Scene(
        "scene:links",
        tuple(Panel(view.panel_id) for view in views),
        ExplicitPanelLayoutV1(
            tuple(
                PanelPlacement(
                    view.panel_id,
                    NormalizedRenderTargetRect(0.0, index / count, 1.0, 1.0 / count),
                )
                for index, view in enumerate(views)
            )
        ),
        views2d=views,
        view2d_links=links,
    )


def test_axis_guide_tick_visibility_defaults_and_types() -> None:
    guide = AxisGuide("guide:x", "view:a", AxisDimension.X, AxisSide.BOTTOM)
    assert guide.tick_marks_visible and guide.tick_labels_visible
    hidden = AxisGuide(
        "guide:x", "view:a", AxisDimension.X, AxisSide.BOTTOM, tick_labels_visible=False
    )
    assert hidden.tick_marks_visible and not hidden.tick_labels_visible
    with pytest.raises(TypeError, match="tick_labels_visible"):
        AxisGuide("guide:x", "view:a", AxisDimension.X, AxisSide.BOTTOM, tick_labels_visible=0)  # type: ignore[arg-type]


def test_view_link_requires_two_distinct_views_and_coerces_dimension() -> None:
    link = View2DLink("link:x", ("view:a", "view:b"), "x")  # type: ignore[arg-type]
    assert link.dimension is AxisDimension.X and link.range_field == "x_range"
    assert View2DLink("link:y", ["view:a", "view:b"], AxisDimension.Y).view_ids == (  # type: ignore[arg-type]
        "view:a",
        "view:b",
    )
    for ids in (("view:a",), ("view:a", "view:a")):
        with pytest.raises(ValueError, match="two distinct"):
            View2DLink("link:x", ids, AxisDimension.X)


def test_scene_accepts_links_between_views_with_equal_linked_ranges() -> None:
    a = View2D("view:a", "panel:a", x_range=(0.0, 2.0), y_range=(0.0, 1.0))
    b = View2D("view:b", "panel:b", x_range=(0.0, 2.0), y_range=(5.0, 9.0))
    scene = _scene(a, b, links=(View2DLink("link:x", ("view:a", "view:b"), AxisDimension.X),))
    assert len(scene.view2d_links) == 1


@pytest.mark.parametrize(
    ("links", "message"),
    [
        ((View2DLink("link:x", ("view:a", "view:z"), AxisDimension.X),), "unknown View2D"),
        ((View2DLink("link:y", ("view:a", "view:b"), AxisDimension.Y),), "equal y_range"),
        (
            (
                View2DLink("link:x", ("view:a", "view:b"), AxisDimension.X),
                View2DLink("link:x2", ("view:b", "view:a"), AxisDimension.X),
            ),
            "more than one x view link",
        ),
        (
            (
                View2DLink("link:x", ("view:a", "view:b"), AxisDimension.X),
                View2DLink("link:x", ("view:a", "view:b"), AxisDimension.X),
            ),
            "unique ids",
        ),
    ],
)
def test_scene_rejects_invalid_links(links: tuple[View2DLink, ...], message: str) -> None:
    a = View2D("view:a", "panel:a", x_range=(0.0, 2.0), y_range=(0.0, 1.0))
    b = View2D("view:b", "panel:b", x_range=(0.0, 2.0), y_range=(5.0, 9.0))
    with pytest.raises(ValueError, match=message):
        _scene(a, b, links=links)


def test_scene_rejects_links_on_fixed_aspect_views() -> None:
    a = View2D("view:a", "panel:a", aspect_policy=AspectPolicy.EQUAL)
    b = View2D("view:b", "panel:b")
    with pytest.raises(ValueError, match="GSP_VIEW2D_ASPECT_UNSUPPORTED"):
        _scene(a, b, links=(View2DLink("link:x", ("view:a", "view:b"), AxisDimension.X),))


def test_linked_updates_change_only_the_linked_dimension_of_other_views() -> None:
    a = View2D("view:a", "panel:a", x_range=(0.0, 2.0), y_range=(0.0, 1.0))
    b = View2D("view:b", "panel:b", x_range=(0.0, 2.0), y_range=(5.0, 9.0))
    c = View2D("view:c", "panel:c", x_range=(-1.0, 1.0), y_range=(5.0, 9.0))
    links = (
        View2DLink("link:x", ("view:a", "view:b"), AxisDimension.X),
        View2DLink("link:y", ("view:b", "view:c"), AxisDimension.Y),
    )
    views = {view.id: view for view in (a, b, c)}
    moved = View2D("view:a", "panel:a", x_range=(1.0, 3.0), y_range=(4.0, 6.0))
    assert linked_view2d_updates(links, views, moved) == (
        View2D("view:b", "panel:b", x_range=(1.0, 3.0), y_range=(5.0, 9.0)),
    )
    # Only links that contain the navigated view propagate; nothing changes when equal.
    assert linked_view2d_updates(links, views, a) == ()
    moved_b = View2D("view:b", "panel:b", x_range=(7.0, 8.0), y_range=(1.0, 2.0))
    updated = {view.id: view for view in linked_view2d_updates(links, views, moved_b)}
    assert updated["view:a"].x_range == (7.0, 8.0) and updated["view:a"].y_range == (0.0, 1.0)
    assert updated["view:c"].y_range == (1.0, 2.0) and updated["view:c"].x_range == (-1.0, 1.0)


def test_fixed_aspect_pairs_require_matching_members_and_propagate_both_ranges():
    from dataclasses import replace
    from gsp.protocol import AspectAdjustable

    a = View2D("view:a", "panel:a", aspect_policy=AspectPolicy.EQUAL)
    b = View2D("view:b", "panel:b", aspect_policy=AspectPolicy.EQUAL)
    c = View2D("view:c", "panel:c", aspect_policy=AspectPolicy.EQUAL)
    xy = tuple(
        View2DLink("link:" + dim.value, (a.id, b.id), dim)
        for dim in (AxisDimension.X, AxisDimension.Y)
    )
    scene = _scene(a, b, links=xy)
    moved = replace(a, x_range=(4, 5), y_range=(2, 3))
    assert linked_view2d_updates(scene.view2d_links, {a.id: a, b.id: b}, moved) == (
        replace(b, x_range=(4, 5), y_range=(2, 3)),
    )
    with pytest.raises(ValueError, match="ASPECT_UNSUPPORTED"):
        _scene(a, replace(b, aspect_adjustable=AspectAdjustable.DATALIM), links=xy)
    with pytest.raises(ValueError, match="ASPECT_UNSUPPORTED"):
        _scene(a, b, c, links=(xy[0], replace(xy[1], view_ids=(a.id, c.id))))
