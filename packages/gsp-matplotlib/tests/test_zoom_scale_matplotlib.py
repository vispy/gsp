"""Static diameter scaling and explicit refusal of unqualified retained/query routes."""

from dataclasses import replace
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
from gsp import Scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    CoordinateSpace,
    Panel,
    PointVisual,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
    QueryRequest,
)
from gsp.zoom_scale import ZoomScale
from gsp_matplotlib.session import MatplotlibSession


def scene_for(rule):
    p = PointVisual(
        "point:test",
        np.array([[0, 0], [0.5, 0.5]], np.float32),
        np.array([[0, 0, 255, 255], [255, 0, 0, 255]], np.uint8),
        sizes=np.array([0, 7], np.float32),
        coordinate_space=CoordinateSpace.DATA,
        zoom_scale=rule,
    )
    view = View2D("view:test", "panel:test", x_range=(-0.25, 0.25), y_range=(-0.25, 0.25))
    return Scene(
        "scene:test",
        (Panel("panel:test"),),
        full_target_panel_layout("panel:test"),
        visuals=(p,),
        views2d=(view,),
        attachments=(VisualAttachment(p.id, view.panel_id, view.id),),
    )


def test_static_render_and_query_display_replacement_refusals(tmp_path):
    scene = scene_for(ZoomScale(0.5))
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene, target=tmp_path / "scaled.png")
        expected = (7 * 72 / result.figure.dpi) ** 2 * 4
        assert result.axes.collections[0].get_sizes() == pytest.approx([0, expected])
        query = session.query(QueryRequest("query:test", "panel:test", (0, 0)))
        assert not query.hits
        assert "unsupported" in str(query).lower()
        with pytest.raises(NotImplementedError, match="static export"):
            session.display(scene)
        with pytest.raises(NotImplementedError, match="static export"):
            session.render(scene, interactive_frames=True)
        with pytest.raises(ValueError, match="fresh scene"):
            session.update_point(replace(scene.visuals[0], sizes=9))


def test_default_rule_preserves_raster_exactly():
    scene = scene_for(ZoomScale())
    # Opt-in rule at an identity home must produce identical output, including zero items.
    opted = replace(
        scene,
        visuals=(replace(scene.visuals[0], zoom_scale=ZoomScale(0.5, home_spans=(0.5, 0.5))),),
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        a = session.render(scene)
        image = np.asarray(a.figure.canvas.buffer_rgba()).copy()
        b = session.render(opted)
        assert np.array_equal(image, np.asarray(b.figure.canvas.buffer_rgba()))
