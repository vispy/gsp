import numpy as np
import pytest

from gsp import Scene
from gsp.protocol import Panel, full_target_panel_layout
from gsp.protocol import (
    Camera3D,
    CoordinateSpace,
    PerspectiveProjection3D,
    SphereVisual,
    View3D,
    VisualAttachment,
)


def _sphere(**kwargs: object) -> SphereVisual:
    values = {
        "id": "sphere:test",
        "positions": np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32),
        "radii": 0.5,
        "colors": np.array([255, 0, 0, 255], dtype=np.uint8),
    }
    values.update(kwargs)
    return SphereVisual(**values)  # type: ignore[arg-type]


def _view3d() -> View3D:
    return View3D(
        id="view:3d",
        panel_id="panel:1",
        camera=Camera3D(eye=(3.0, 3.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)),
        projection=PerspectiveProjection3D(near_far=(0.1, 100.0)),
    )


def test_sphere_visual_accepts_uniform_and_per_item_radii_and_colors() -> None:
    assert _sphere().radius_values().tolist() == [0.5, 0.5]
    visual = _sphere(
        radii=np.array([0.25, 1.5], dtype=np.float64),
        colors=np.array([[255, 0, 0, 255], [0, 0, 255, 128]], dtype=np.uint8),
    )
    assert visual.radius_values().tolist() == [0.25, 1.5]
    assert visual.coordinate_space is CoordinateSpace.DATA


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("positions", np.array([[0.0, 0.0]], dtype=np.float32), r"shape \(N, 3\)"),
        ("positions", np.array([[0.0, np.nan, 0.0]], dtype=np.float32), "finite"),
        ("radii", 0.0, "positive"),
        ("radii", np.array([0.5], dtype=np.float32), "length"),
        ("radii", np.inf, "finite"),
        ("colors", np.array([[255, 0, 0, 255]], dtype=np.uint8), "colors"),
        (
            "colors",
            np.array([1.0, np.nan, 0.0, 1.0], dtype=np.float32),
            "finite",
        ),
        ("coordinate_space", CoordinateSpace.NDC, "CoordinateSpace.DATA"),
    ],
)
def test_sphere_visual_rejects_invalid_inputs(field: str, value: object, error: str) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        _sphere(**{field: value})


def test_sphere_visual_requires_scene_view3d() -> None:
    visual = _sphere()
    with pytest.raises(ValueError, match="requires an attachment view_id"):
        _scene(id="scene:no-view", visuals=(visual,))
    _scene(id="scene:view3d", visuals=(visual,), view3d=_view3d())


def _scene(**kwargs: object) -> Scene:
    view = kwargs.pop("view3d", None)
    panel_id = view.panel_id if isinstance(view, View3D) else "panel:main"
    visuals = kwargs.get("visuals", ())
    return Scene(
        panels=(Panel(id=panel_id),),
        panel_layout=full_target_panel_layout(panel_id),
        views3d=(view,) if isinstance(view, View3D) else (),
        attachments=tuple(
            VisualAttachment(
                visual_id=visual.id,
                panel_id=panel_id,
                view_id=view.id if view is not None else None,
            )
            for visual in visuals  # type: ignore[union-attr]
        ),
        **kwargs,  # type: ignore[arg-type]
    )


def test_sphere_shading_default_and_opt_in_are_explicit() -> None:
    import json
    from gsp.protocol import SphereShading

    assert _sphere().shading is SphereShading.LEGACY
    for shading in SphereShading:
        visual = _sphere(shading=shading)
        assert json.loads(json.dumps({"shading": visual.shading}))["shading"] == shading.value
    with pytest.raises(TypeError, match="SphereShading"):
        _sphere(shading="lambert")


def test_sphere_lambert_numerical_contract() -> None:
    from dataclasses import replace
    from gsp.protocol import DirectionalLight3D
    from gsp.protocol.sphere_shading import sphere_lambert_rgba

    rgba = np.array([0.6, 0.3, 0.15, 0.4])
    normals = np.array([[0, 0, 20], [0, 0, -9], [3, 0, 0]], dtype=float)
    zero = _view3d()
    np.testing.assert_array_equal(
        sphere_lambert_rgba(rgba, normals, zero), np.tile([0, 0, 0, 0.4], (3, 1))
    )
    ambient = replace(zero, ambient_light_intensity=0.25)
    np.testing.assert_allclose(
        sphere_lambert_rgba(rgba, normals, ambient), np.tile([0.15, 0.075, 0.0375, 0.4], (3, 1))
    )
    lit = replace(
        ambient,
        ambient_light_intensity=0.6,
        directional_light=DirectionalLight3D(direction_to_light=(0, 0, 8), intensity=0.8),
    )
    result = sphere_lambert_rgba(rgba, normals, lit)
    np.testing.assert_allclose(result[0], rgba)  # factor clamps before multiplying RGB
    np.testing.assert_allclose(result[1:, :3], np.tile(rgba[:3] * 0.6, (2, 1)))
    np.testing.assert_array_equal(result[:, 3], [0.4, 0.4, 0.4])
    moved = replace(lit, camera=Camera3D(eye=(7, -2, 1), target=(0, 0, 0), up=(0, 0, 1)))
    np.testing.assert_array_equal(sphere_lambert_rgba(rgba, normals, moved), result)
    np.testing.assert_allclose(
        sphere_lambert_rgba(np.array([153, 102, 51, 128], dtype=np.uint8), [0, 0, 1e300], lit),
        np.array([153, 102, 51, 128]) / 255,
    )
    for normal in ([0, 0, 0], [np.nan, 0, 1]):
        with pytest.raises(ValueError, match="normals"):
            sphere_lambert_rgba(rgba, normal, lit)
