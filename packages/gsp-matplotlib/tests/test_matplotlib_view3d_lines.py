"""DATA positions3d of the line/point families project through the View3D (and its box).

GSP-VIS-005 forbids silently dropping a field. Before this check, the Matplotlib reference
drew a DATA ``(N, 3)`` PathVisual, SegmentVisual, PointVisual or MarkerVisual as raw x/y
in 2D data units: a helix inside a 3D box became a large arc outside it. These oracles
check the reference against:

- an independent look-at/frustum projection;
- the original Matplotlib ``Axes3D`` projection of the same geometry.

They also check that producer arrays stay untouched.
"""

from __future__ import annotations

from dataclasses import replace
import math

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import pytest

import gsp
from gsp.protocol import (
    InlineAffineTransform2D,
    CanvasSize,
    CoordinateSpace,
    MarkerShape,
    MarkerVisual,
    Orbit3DPayload,
    PathVisual,
    PerspectiveProjection3D,
    PointVisual,
    SegmentVisual,
    View3D,
    VisualTransformBinding,
    orbit_view3d,
)

from conformance.axes3d_support import orbit_view3d as orbit_fixture
from conformance.p038_support import single_panel_scene

SIZE = (640, 480)
LIMITS = ((-1.2, 1.2), (-1.2, 1.2), (0.0, 1.3))
T = np.linspace(0.0, 4.0 * np.pi, 100)
HELIX = np.column_stack([np.cos(T), np.sin(T), T / 10.0])
BLUE = np.array([[31, 119, 180, 255]], dtype=np.uint8)


def _view(*, perspective: bool = True, limits=LIMITS, **kwargs) -> View3D:
    base = dict(azimuth_deg=-60.0, elevation_deg=30.0, distance=4.0, ortho_half_height=1.1)
    base.update(kwargs)
    return orbit_fixture(limits=limits, box_aspect=(1.2, 1.2, 0.9), perspective=perspective, **base)


def _independent_ndc(view: View3D, points: np.ndarray, aspect: float) -> np.ndarray:
    """OpenGL look-at plus gluPerspective/glOrtho, written without the GSP helpers."""
    box = view.data_box
    assert box is not None
    lo = np.array([lo for lo, _ in box.limits])
    hi = np.array([hi for _, hi in box.limits])
    world = (np.asarray(points, dtype=np.float64) - lo) / (hi - lo) * np.array(box.box_aspect)
    eye, target, up = (
        np.array(v, dtype=np.float64) for v in (view.camera.eye, view.camera.target, view.camera.up)
    )
    f = (target - eye) / np.linalg.norm(target - eye)
    s = np.cross(f, up / np.linalg.norm(up))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    rel = world - eye
    x, y, depth = rel @ s, rel @ u, rel @ f
    projection = view.projection
    if isinstance(projection, PerspectiveProjection3D):
        focal = 1.0 / math.tan(math.radians(projection.fov_y_degrees) / 2.0)
        return np.column_stack([focal / aspect * x / depth, focal * y / depth])
    (x0, x1), (y0, y1) = projection.xlim, projection.ylim
    return np.column_stack([2.0 * (x - x0) / (x1 - x0) - 1.0, 2.0 * (y - y0) / (y1 - y0) - 1.0])


def _visual(family: str, positions: np.ndarray, **fields):
    n = positions.shape[0]
    common = dict(coordinate_space=CoordinateSpace.DATA, **fields)
    if family == "path":
        return PathVisual(
            id="visual:3d",
            positions=positions,
            path_lengths=(n,),
            colors=BLUE,
            widths=2.0,
            **common,
        )
    if family == "segment":
        return SegmentVisual(
            id="visual:3d",
            start_positions=positions[:-1],
            end_positions=positions[1:],
            colors=np.repeat(BLUE, n - 1, axis=0),
            widths=2.0,
            **common,
        )
    if family == "point":
        return PointVisual(
            id="visual:3d",
            positions=positions,
            colors=np.repeat(BLUE, n, axis=0),
            sizes=5.0,
            **common,
        )
    return MarkerVisual(
        id="visual:3d",
        positions=positions,
        shape=MarkerShape.DIAMOND,
        fill_colors=np.repeat(BLUE, n, axis=0),
        sizes=6.0,
        **common,
    )


def _source_positions(visual) -> np.ndarray:
    if isinstance(visual, SegmentVisual):
        return np.concatenate([visual.start_positions[:1], visual.end_positions])
    return visual.positions


def _drawn_fractions(axes, family: str) -> np.ndarray:
    """Axes-fraction positions of the drawn artists, in source order."""
    artists = [a for a in axes.get_children() if a.get_gid() == "visual:3d"]
    to_fraction = axes.transAxes.inverted()
    if family == "path":
        (patch,) = artists
        return to_fraction.transform(patch.get_transform().transform(patch.get_path().vertices))
    if family == "segment":
        (lines,) = artists
        segments = np.asarray(lines.get_segments())
        xy = np.concatenate([segments[:1, 0], segments[:, 1]])
        return to_fraction.transform(lines.get_transform().transform(xy))
    rows = [a.get_offset_transform().transform(np.asarray(a.get_offsets())) for a in artists]
    return to_fraction.transform(np.concatenate(rows))


def _render(view: View3D, visual, *, display: bool = False):
    scene = single_panel_scene(
        id="scene:view3d-lines",
        view3d=view,
        visuals=(visual,),
        canvas_size=CanvasSize.pixel_exact(*SIZE),
    )
    session = gsp.open_session("matplotlib")
    result = session.display(scene) if display else session.render(scene)
    return session, result


@pytest.mark.parametrize("perspective", [True, False], ids=["persp", "ortho"])
@pytest.mark.parametrize("family", ["path", "segment", "point", "marker"])
def test_positions3d_follow_an_independent_camera_oracle(family: str, perspective: bool) -> None:
    view = _view(perspective=perspective)
    visual = _visual(family, HELIX.copy())
    source = _source_positions(visual)
    before = source.copy()
    session, result = _render(view, visual)
    try:
        box = result.axes.get_window_extent()
        aspect = box.width / box.height
        drawn = _drawn_fractions(result.axes, family)
        expected = (_independent_ndc(view, source, aspect) + 1.0) * 0.5
        np.testing.assert_allclose(drawn, expected, atol=1e-6)
        # The helix stays inside the panel instead of drawing raw x/y in [-1, 1].
        assert np.all((drawn > 0.0) & (drawn < 1.0))
        assert not np.allclose(drawn, source[:, :2], atol=0.05)
    finally:
        session.close()
    np.testing.assert_array_equal(source, before)


@pytest.mark.parametrize("perspective", [True, False], ids=["persp", "ortho"])
def test_large_offset_float64_paths_keep_their_place(perspective: bool) -> None:
    offset = np.array([1.0e6, -3.0e7, 5.0e7])
    shifted_limits = tuple((lo + o, hi + o) for (lo, hi), o in zip(LIMITS, offset))
    base_session, base = _render(_view(perspective=perspective), _visual("path", HELIX.copy()))
    shifted_visual = _visual("path", HELIX + offset)
    far_session, far = _render(
        _view(perspective=perspective, limits=shifted_limits), shifted_visual
    )
    try:
        np.testing.assert_allclose(
            _drawn_fractions(far.axes, "path"), _drawn_fractions(base.axes, "path"), atol=1e-9
        )
    finally:
        base_session.close()
        far_session.close()
    np.testing.assert_array_equal(shifted_visual.positions, HELIX + offset)


def test_retained_view_update_reprojects_the_path_without_touching_the_source() -> None:
    view = _view()
    visual = _visual("path", HELIX.copy())
    session, result = _render(view, visual, display=True)
    try:
        binding = session._view3d_bindings[result.axes]
        first = _drawn_fractions(result.axes, "path")
        turned = orbit_view3d(view, Orbit3DPayload(delta_yaw_radians=1.1, delta_pitch_radians=0.2))
        binding._accept(turned)
        second = _drawn_fractions(result.axes, "path")
        box = result.axes.get_window_extent()
        expected = (_independent_ndc(turned, HELIX, box.width / box.height) + 1.0) * 0.5
        np.testing.assert_allclose(second, expected, atol=1e-6)
        assert not np.allclose(first, second, atol=1e-3)
        assert binding.view.data_box == view.data_box
    finally:
        session.close()
    np.testing.assert_array_equal(visual.positions, HELIX)


@pytest.mark.parametrize("family", ["path", "segment", "point", "marker"])
def test_positions3d_refuse_a_2d_transform(family: str) -> None:
    binding = VisualTransformBinding(
        inline=InlineAffineTransform2D(matrix=np.eye(3, dtype=np.float64))
    )
    visual = _visual(family, HELIX.copy(), transform=binding)
    session = gsp.open_session("matplotlib")
    scene = single_panel_scene(id="scene:view3d-lines", view3d=_view(), visuals=(visual,))
    try:
        with pytest.raises(NotImplementedError, match="does not support a 2D transform"):
            session.render(scene)
    finally:
        session.close()


def _matplotlib_helix(proj_type: str):
    figure = Figure(figsize=(5, 4.5), dpi=100)
    axes = figure.add_subplot(projection="3d", proj_type=proj_type)
    axes.plot(HELIX[:, 0], HELIX[:, 1], HELIX[:, 2])
    FigureCanvasAgg(figure)
    figure.canvas.draw()
    return figure, axes


@pytest.mark.parametrize("proj_type", ["persp", "ortho"])
def test_reference_helix_matches_the_original_matplotlib_projection(proj_type: str) -> None:
    """Actual original/reference pair: same camera, same shape up to a uniform screen scale.

    The View3D is rebuilt from the original ``Axes3D`` state (limits, box aspect, elevation,
    azimuth, distance). The plot-box scale and screen offset differ by design (the reference
    lays out its own panel; mplot3d frames ``viewLim``). Both corner sets are related by one
    scale-and-translation fit, so the helix residual measures the lowering alone.
    """
    figure, axes = _matplotlib_helix(proj_type)
    limits = (axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d())
    corners = np.array([[x, y, z] for x in limits[0] for y in limits[1] for z in limits[2]])

    def original_px(points: np.ndarray) -> np.ndarray:
        xs, ys, _ = proj3d.proj_transform(*points.T, axes.get_proj())
        return axes.transData.transform(np.column_stack([xs, ys]))

    line_px = axes.transData.transform(np.column_stack(axes.lines[0].get_data()))
    np.testing.assert_allclose(line_px, original_px(HELIX), atol=1e-6)
    view = orbit_fixture(
        azimuth_deg=axes.azim,
        elevation_deg=axes.elev,
        limits=tuple(tuple(float(v) for v in lim) for lim in limits),
        box_aspect=tuple(float(v) for v in axes._box_aspect),
        distance=float(axes._dist),
        perspective=proj_type == "persp",
        fov_y_degrees=30.0,
    )
    visual = _visual("path", HELIX.copy())
    session, result = _render(view, visual)
    try:
        drawn_px = result.axes.transAxes.transform(_drawn_fractions(result.axes, "path"))
        box = result.axes.get_window_extent()
        reference_corners = result.axes.transAxes.transform(
            (_independent_ndc(view, corners, box.width / box.height) + 1.0) * 0.5
        )
    finally:
        session.close()
    a = reference_corners - reference_corners.mean(0)
    b = original_px(corners) - original_px(corners).mean(0)
    if proj_type == "persp":
        scale = np.full(2, (a * b).sum() / (a * a).sum())
    else:
        # The fixture's orthographic bounds keep the prototype 4:3 aspect, not the plot
        # box's, so x and y take their own scale (still no rotation or shear).
        scale = (a * b).sum(0) / (a * a).sum(0)
    fitted = (drawn_px - reference_corners.mean(0)) * scale + original_px(corners).mean(0)
    assert float(np.abs(fitted - line_px).max()) < 0.05
    assert float(np.abs(a * scale - b).max()) < 0.05


def test_ndc_and_2d_line_positions_are_unchanged() -> None:
    """Only DATA positions3d take the View3D route; 2D DATA paths keep transData."""
    from conformance.p038_support import single_panel_scene as panel_scene
    from gsp.protocol import View2D

    view = View2D(id="view:2d", panel_id="panel:2d", x_range=(-2.0, 2.0), y_range=(-2.0, 2.0))
    visual = replace(_visual("path", HELIX[:, :2].copy()), id="visual:3d")
    scene = panel_scene(
        id="scene:2d-lines",
        view2d=view,
        visuals=(visual,),
        canvas_size=CanvasSize.pixel_exact(*SIZE),
    )
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        (patch,) = [a for a in result.axes.get_children() if a.get_gid() == "visual:3d"]
        np.testing.assert_allclose(patch.get_path().vertices, HELIX[:, :2], atol=1e-6)
        assert patch.get_transform() == result.axes.transData
