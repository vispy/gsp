"""ARCH-XFORM-1 X4 and ARCH-POLAR-1 P6: native qualification paired with the Matplotlib reference.

Every test here runs only in the native GPU lane (``GSP_NATIVE_XFORM_QUALIFICATION=1``, one
shared GPU lock) and needs a runtime that itself advertises ``transform.polar.v1`` and
``guide.polar.v1``: nothing is granted, and an unqualified runtime fails instead of skipping.
Each case renders the same scene with the Matplotlib reference and with native Datoviz and holds
both to the core float64 polar math (``view_project`` then ``plane_to_plot_px`` through the
adapter's drawn plot box), so neither adapter is the other's oracle.

Covered: theta offset and direction, radius limits and ``r_origin`` (hole, negative origin),
log radius, sector and full circle, square and anisotropic canvases at device scales 1 and 2;
annulus, sector, closed and seam clips; exact ``(theta, r)`` read-out, item ids, scope and
payload refusals; guide reserves, grid visibility and restoration; named refusals of DATA
interpolation on chord-only families, of retained range updates and of consumed layouts; and
200 retained point updates, the update path GSP owns on projected panels (live navigation is
refused in v1 and native polar navigation stays off, so pan and zoom buckets are not GSP's).

``GSP_POLAR_SHOTS_DIR`` saves the paired captures.
"""

from __future__ import annotations

import ctypes
import io
import math
import os
from dataclasses import replace

import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    GUIDE_POLAR_CAPABILITY,
    TRANSFORM_POLAR_CAPABILITY,
    CanvasSize,
    CoordinateSpace,
    CoordinateTransform,
    InverseStatus,
    Interpolation,
    LogicalPixelRect,
    MeshVisual,
    PathVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryPayload,
    QueryRequest,
    QueryScope,
    QueryStatus,
    SegmentVisual,
    TickSpec,
    TickSpecKind,
    VectorVisual,
    VisualAttachment,
    plane_to_plot_px,
    view_project,
)

import conformance.polar_support as ps
from conformance.p038_support import single_panel_scene
from conformance.xform_support import BLUE, markers, polar_view, sector_view

NATIVE = os.environ.get("GSP_NATIVE_XFORM_QUALIFICATION") == "1"
pytestmark = pytest.mark.skipif(
    not NATIVE, reason="native Datoviz capture runs in the GPU qualification lane"
)
GRID_RGB = (176, 176, 176)


# ---------------------------------------------------------------------------------------------
# Rendering on both adapters
# ---------------------------------------------------------------------------------------------


def _shots(name: str, png: bytes) -> None:
    root = os.environ.get("GSP_POLAR_SHOTS_DIR")
    if root:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, f"{name}.png"), "wb") as handle:
            handle.write(png)


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _native_session():
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    layout = session.capabilities.layout_capability
    if (
        TRANSFORM_POLAR_CAPABILITY not in layout.view2d_transforms
        or GUIDE_POLAR_CAPABILITY not in layout.view2d_projected_guides
    ):
        from gsp_datoviz import _polar_guides

        reasons = _polar_guides.datoviz_polar_guide_diagnostics(session._dvz)
        session.close()
        pytest.fail(f"runtime does not advertise the polar capabilities: {'; '.join(reasons)}")
    return session


class Rendered:
    def __init__(self, png, plot, scale, results, diagnostics, state=None):
        self.png, self.image = png, _image(png)
        self.plot, self.scale = plot, scale
        self.results, self.diagnostics, self.state = results, diagnostics, state


def _native(scene, queries=()) -> Rendered:
    from gsp_datoviz._fixed_aspect import native_plot_rect

    session = _native_session()
    try:
        renderer = session.render(scene)
        png = bytes(session.capture())
        plot = native_plot_rect(renderer.dvz, renderer.panel)
        results = tuple(session.query(q) for q in queries)
        state = _polar_state(renderer)
        diagnostics = session.diagnostics
    finally:
        session.close()
    return Rendered(
        png, plot, _image(png).shape[1] / scene.canvas_size.width, results, diagnostics, state
    )


def _reference(scene, queries=()) -> Rendered:
    from gsp_matplotlib.session import MatplotlibSession

    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        png = bytes(session.capture())
        # The drawn (active) axes box in float logical px.
        pos = result.axes.get_position(original=False)
        width, height = scene.canvas_size.width, scene.canvas_size.height
        plot = LogicalPixelRect(
            pos.x0 * width, (1.0 - pos.y1) * height, pos.width * width, pos.height * height
        )
        results = tuple(session.query(q) for q in queries)
        diagnostics = session.diagnostics
    return Rendered(png, plot, _image(png).shape[1] / width, results, diagnostics)


def _polar_state(renderer):
    axes = getattr(renderer, "_gsp_polar_axes", {}).get("panel:main")
    if axes is None:
        return None
    dvz = renderer.dvz
    state = dvz.DvzPolarAxesState()
    state.struct_size = ctypes.sizeof(state)
    assert dvz.dvz_polar_axes_state(axes, ctypes.byref(state))
    return {name: getattr(state, name) for name, _ in state._fields_ if name != "struct_size"}


def _both(name, scene, queries=()):
    native, reference = _native(scene, queries), _reference(scene, queries)
    _shots(f"{name}_native", native.png)
    _shots(f"{name}_reference", reference.png)
    return native, reference


def _expected(view, rendered: Rendered, data) -> np.ndarray:
    plane = view_project(view, np.asarray(data, dtype=np.float64))
    return plane_to_plot_px(view, rendered.plot, plane) * rendered.scale


def _red_centroid(image, centre, radius):
    x0, y0 = int(centre[0]) - radius, int(centre[1]) - radius
    win = image[max(y0, 0) : y0 + 2 * radius + 1, max(x0, 0) : x0 + 2 * radius + 1, :3]
    win = win.astype(float)
    other = np.max(win[:, :, 1:], axis=2)
    mask = (win[:, :, 0] - other) > 100
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (max(x0, 0) + float(xs.mean()) + 0.5, max(y0, 0) + float(ys.mean()) + 0.5)


def _blue_near(image, centre, radius) -> bool:
    x, y = int(round(centre[0])), int(round(centre[1]))
    win = image[max(y - radius, 0) : y + radius + 1, max(x - radius, 0) : x + radius + 1, :3]
    win = win.astype(float)
    return bool(((win[:, :, 2] - np.max(win[:, :, :2], axis=2)) > 100).any())


def _marker_scene(view, positions, *, canvas=None, guide=True, size=12.0):
    return single_panel_scene(
        id="scene:polar-qual",
        view2d=view,
        visuals=(markers(np.asarray(positions, dtype=np.float64), size=size),),
        attachments=(VisualAttachment("visual:markers", view.panel_id, view.id),),
        canvas_size=canvas or CanvasSize.pixel_exact(480, 480),
        polar_axis_guides=(_guide_for(view),) if guide else (),
    )


def _guide_for(view):
    return ps.log_guide(view.id) if view.y_scale.kind.value == "log" else ps.guide(view.id)


# ---------------------------------------------------------------------------------------------
# Same polar math: offsets, directions, limits, origins, scales, canvases and device scales
# ---------------------------------------------------------------------------------------------

_VARIANTS = {
    # zero up, clockwise, radius 1..10 with r_origin 0 (hole of radius 1)
    "compass": (polar_view(), [[0.0, 8.0], [math.pi / 2, 6.0], [math.pi, 4.0], [4.0, 2.0]]),
    # zero right, counter-clockwise, radius 0..10 (no hole)
    "default": (
        polar_view(projection=CoordinateTransform.polar(), y_range=(0.0, 10.0)),
        [[0.3, 8.0], [1.9, 6.0], [3.4, 4.0], [5.1, 2.5]],
    ),
    # offset 1 rad, clockwise, r_origin -4 below the radius minimum 0
    "offset_negative_origin": (
        polar_view(
            projection=CoordinateTransform.polar(
                theta_offset=1.0, theta_direction=-1.0, r_origin=-4.0
            ),
            y_range=(0.0, 10.0),
        ),
        [[0.5, 1.0], [2.0, 5.0], [3.5, 8.0], [5.0, 9.0]],
    ),
    # 30..120 degree sector, tight non-square box
    "sector": (ps.sector_guide_view(), [[0.6, 3.0], [1.0, 6.0], [1.5, 8.0], [2.0, 5.0]]),
    # log radius 1..1000
    "log": (ps.log_view(), [[0.4, 3.0], [1.8, 30.0], [3.3, 300.0], [5.0, 100.0]]),
}
_CANVASES = {"square": (480, 480), "wide": (640, 360), "tall": (360, 640)}


@pytest.mark.parametrize("dpr", [1.0, 2.0])
@pytest.mark.parametrize("canvas", sorted(_CANVASES))
@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_native_and_reference_markers_land_on_the_core_polar_math(variant, canvas, dpr):
    view, positions = _VARIANTS[variant]
    size = CanvasSize.host_logical_px(*_CANVASES[canvas]).with_requested_device_scale(dpr)
    scene = _marker_scene(view, positions, canvas=size)
    native, reference = _both(f"math_{variant}_{canvas}_dpr{dpr:g}", scene)
    for name, rendered in (("native", native), ("reference", reference)):
        assert rendered.image.shape[:2] == (
            round(size.height * dpr),
            round(size.width * dpr),
        )
        for centre in _expected(view, rendered, positions):
            found = _red_centroid(rendered.image, centre, round(10 * dpr))
            assert found is not None, (name, variant, centre)
            error = math.hypot(found[0] - centre[0], found[1] - centre[1]) / rendered.scale
            assert error < 0.75, (name, variant, canvas, dpr, error)  # the X4 native bound
    # Equal aspect: the drawn box has the projected box ratio on both adapters.
    from gsp.protocol import projected_box_ratio

    ratio = projected_box_ratio(view)
    for rendered in (native, reference):
        assert rendered.plot.height / rendered.plot.width == pytest.approx(ratio, rel=0.01)
    assert native.state is not None and int(native.state["status"]) == 0
    assert int(native.state["navigation"]) == 0  # static in v1: no native polar gestures
    assert not any(
        d.startswith(("GSP_ATTACH_", "GSP_POLAR_GUIDE_UNSUPPORTED")) for d in native.diagnostics
    )


# ---------------------------------------------------------------------------------------------
# Clips: annulus (hole and spine), sector, closed circle and the angle seam
# ---------------------------------------------------------------------------------------------


def _ring_scene(view, positions):
    positions = np.asarray(positions, dtype=np.float64)
    ring = PathVisual(
        id="visual:ring",
        positions=positions,
        path_lengths=(len(positions),),
        colors=np.array([BLUE], dtype=np.uint8),
        widths=3.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    attachment = VisualAttachment(ring.id, view.panel_id, view.id, interpolation=Interpolation.DATA)
    return single_panel_scene(
        id="scene:polar-clip",
        view2d=view,
        visuals=(ring,),
        attachments=(attachment,),
        canvas_size=CanvasSize.pixel_exact(480, 480),
    )


def _turn(r, start=0.0, stop=2.0 * math.pi, count=9):
    return [[t, r] for t in np.linspace(start, stop, count)]


_FULL = polar_view(projection=CoordinateTransform.polar(), y_range=(0.0, 10.0))
_CLIPS = {
    # inside the hole (r < 1) and beyond the spine (r > 10): nothing drawn
    "annulus_hole": (polar_view(), _turn(0.5), [], [(a, 0.5) for a in (0.0, 1.0, 2.5, 4.0)]),
    "annulus_beyond": (polar_view(), _turn(10.6), [], [(a, 10.6) for a in (0.3, 2.0, 3.5)]),
    # a full ring on a 30..120 degree sector: only the arc inside the sector
    "sector": (
        sector_view(x_range=(math.radians(30), math.radians(120))),
        _turn(6.0),
        [(math.radians(a), 6.0) for a in (40, 75, 110)],
        [(math.radians(a), 6.0) for a in (10, 20)] + [(math.radians(130), 4.0)],
    ),
    # a closed full turn: drawn all around, no gap at the closing vertex
    "closed": (_FULL, _turn(6.0), [(math.radians(a), 6.0) for a in range(0, 360, 30)], []),
    # across the seam forwards (5.9 -> 6.7 rad): the short arc through zero only
    "seam_short": (
        _FULL,
        _turn(6.0, 2 * math.pi - 0.4, 2 * math.pi + 0.4, 5),
        [(0.0, 6.0), (0.2, 6.0), (-0.2, 6.0)],
        [(math.pi, 6.0), (math.pi / 2, 6.0), (3 * math.pi / 2, 6.0)],
    ),
    # decreasing 6.0 -> 0.3 rad: DATA follows theta, the long way round through pi
    "seam_long": (
        _FULL,
        _turn(6.0, 6.0, 0.3, 17),
        [(math.pi, 6.0), (math.pi / 2, 6.0), (3 * math.pi / 2, 6.0)],
        [(6.15, 6.0)],
    ),
}


@pytest.mark.parametrize("case", sorted(_CLIPS))
def test_native_clips_match_the_reference(case):
    view, ring, drawn, clipped = _CLIPS[case]
    scene = _ring_scene(view, ring)
    native, reference = _both(f"clip_{case}", scene)
    for name, rendered in (("native", native), ("reference", reference)):
        # Probes inside the canvas only (beyond-spine probes may fall outside the box).
        for point in drawn:
            (centre,) = _expected(view, rendered, [point])
            assert _blue_near(rendered.image, centre, 3), (name, case, point)
        for point in clipped:
            (centre,) = _expected(view, rendered, [point])
            h, w = rendered.image.shape[:2]
            if 0 <= centre[0] < w and 0 <= centre[1] < h:
                assert not _blue_near(rendered.image, centre, 2), (name, case, point)
        if not drawn:
            blue = rendered.image[:, :, 2].astype(int) - rendered.image[:, :, :2].max(axis=2)
            assert int((blue > 100).sum()) == 0, (name, case)
    assert not any(d.startswith("GSP_ATTACH_") for d in native.diagnostics), native.diagnostics


# ---------------------------------------------------------------------------------------------
# Queries: exact read-out, item ids, region misses, scope and payload refusals
# ---------------------------------------------------------------------------------------------


def _query(coordinate, **fields):
    base = dict(
        id="query:polar",
        panel_id="panel:main",
        coordinate=tuple(float(v) for v in coordinate),
        coordinate_space=QueryCoordinateSpace.DATA,
        requested_payload=(QueryPayload.IDENTITY, QueryPayload.COORDINATE),
    )
    base.update(fields)
    return QueryRequest(**base)


@pytest.mark.parametrize("view_name", ["full", "sector"])
def test_native_queries_match_the_reference(view_name):
    view = ps.full_view() if view_name == "full" else ps.sector_guide_view()
    scene = ps.query_scene(view, ps.guide(view.id), image=True)
    marker_points = [tuple(p) for p in scene.visuals[1].positions]
    in_region = [p for p in marker_points if bool(_in_region(view, p))]
    image_point = (math.pi / 2 + 0.25, 3.0) if view_name == "full" else (1.0, 2.5)
    misses = [(1.0, 0.5), (1.0, 10.5)] if view_name == "full" else [(0.1, 5.0), (2.5, 5.0)]
    queries = (
        *(_query(p) for p in in_region),
        _query(image_point),
        *(_query(p) for p in misses),
        _query(in_region[0], scope=QueryScope.GUIDES),
        _query(in_region[0], scope=QueryScope.ALL_RENDERED),
    )
    native, reference = _both(f"query_{view_name}", scene, queries)
    n_markers = len(in_region)
    for name, rendered in (("native", native), ("reference", reference)):
        results = rendered.results
        for index, point in enumerate(in_region):
            result = results[index]
            assert result.status is QueryStatus.HIT, (name, point, result.diagnostic)
            assert result.visual_id == "visual:markers", (name, point)
            assert result.item_id == marker_points.index(point), (name, point)
            assert result.data_coordinate == pytest.approx(point, rel=1e-9, abs=1e-9)
            assert result.extension_payload.inverse_status is InverseStatus.EXACT
            assert result.extension_payload.view_id == view.id
        image = results[n_markers]
        assert image.status is QueryStatus.HIT and image.visual_id == "visual:image", name
        assert image.data_coordinate == pytest.approx(image_point, rel=1e-9, abs=1e-9)
        for result in results[n_markers + 1 : n_markers + 1 + len(misses)]:
            assert result.status is QueryStatus.MISS, (name, result)
        for result in results[-2:]:
            assert result.status is QueryStatus.UNSUPPORTED, name
            assert result.diagnostic.startswith("GSP_POLAR_QUERY_UNSUPPORTED"), name
    # Native code hits the frontmost item only and reports no colour: refused by name.
    session = _native_session()
    try:
        session.render(scene)
        session.capture()
        for request in (
            _query(in_region[0], hit_policy=QueryHitPolicy.ALL),
            _query(in_region[0], requested_payload=(QueryPayload.IDENTITY, QueryPayload.COLOR)),
        ):
            result = session.query(request)
            assert result.status is QueryStatus.UNSUPPORTED
            assert result.diagnostic.startswith("GSP_POLAR_QUERY_UNSUPPORTED")
    finally:
        session.close()


def _in_region(view, point):
    from gsp.protocol import projected_region_contains

    return projected_region_contains(view, np.array([point], dtype=np.float64))[0]


def test_native_panel_query_reads_the_exact_inverse_of_the_drawn_pixel():
    view = ps.full_view()
    scene = ps.query_scene(view, ps.guide(view.id), image=False)
    session = _native_session()
    try:
        renderer = session.render(scene)
        session.capture()
        from gsp_datoviz._polar_guides import _transform

        dvz = renderer.dvz
        for theta, r in scene.visuals[0].positions:
            panel_xy = _transform(
                dvz,
                renderer.panel,
                dvz.DVZ_PANEL_COORD_DATA,
                dvz.DVZ_PANEL_COORD_PANEL_PX,
                (float(theta), float(r)),
            )
            result = session.query(_query(panel_xy, coordinate_space=QueryCoordinateSpace.PANEL))
            assert result.status is QueryStatus.HIT and result.visual_id == "visual:markers"
            assert result.data_coordinate == pytest.approx((theta, r), rel=1e-9, abs=1e-9)
    finally:
        session.close()


# ---------------------------------------------------------------------------------------------
# Guides: reserves, grid visibility, restoration
# ---------------------------------------------------------------------------------------------


def _grid_pixels(image) -> int:
    rgb = image[:, :, :3].astype(int)
    return int((np.abs(rgb - np.array(GRID_RGB)).max(axis=2) <= 6).sum())


@pytest.mark.parametrize("view_name", ["full", "sector"])
def test_native_guide_reserve_keeps_labels_inside_and_grids_follow_visibility(view_name):
    view = ps.full_view() if view_name == "full" else ps.sector_guide_view()
    positions = [[1.0, 5.0]]
    with_guide = _marker_scene(view, positions)
    without = replace(with_guide, polar_axis_guides=())
    hidden = replace(
        with_guide,
        polar_axis_guides=(
            ps.guide(
                view.id,
                theta_grid_visible=False,
                r_grid_visible=False,
                theta_ticks=TickSpec(kind=TickSpecKind.NONE),
                r_ticks=TickSpec(kind=TickSpecKind.NONE),
            ),
        ),
    )
    shown_n, shown_r = _both(f"guide_{view_name}_shown", with_guide)
    bare_n, bare_r = _both(f"guide_{view_name}_none", without)
    hidden_n, hidden_r = _both(f"guide_{view_name}_hidden", hidden)
    for name, shown, bare, quiet in (
        ("native", shown_n, bare_n, hidden_n),
        ("reference", shown_r, bare_r, hidden_r),
    ):
        # Labels need a reserve: the drawn box shrinks and stays inside the canvas.
        assert shown.plot.width < bare.plot.width, name
        w, h = with_guide.canvas_size.width, with_guide.canvas_size.height
        assert shown.plot.x >= 0 and shown.plot.y >= 0, name
        assert shown.plot.x + shown.plot.width <= w and shown.plot.y + shown.plot.height <= h
        if name == "reference":
            assert _border_ink(shown.image) == 0, name
        # Grids: drawn when visible, none when hidden or without a guide (probed on rays and
        # rings away from labels, markers and the spine).
        for rendered, expected in ((shown, True), (quiet, False), (bare, False)):
            for point in _GRID_PROBES[view_name]:
                (centre,) = _expected(view, rendered, [point])
                assert _gray_near(rendered.image, centre) is expected, (name, point, expected)
    assert int(shown_n.state["status"]) == 0 and int(shown_n.state["theta_tick_count"]) > 0
    assert int(hidden_n.state["theta_tick_count"]) == 0
    assert int(hidden_n.state["r_tick_count"]) == 0
    assert bare_n.state is None  # without a guide the native polar axes are never created


# Auto ticks: full circle rays every 45 degrees and rings at 2, 4, ..., 10 (compass view);
# on the 30..120 degree sector both adapters draw the 60 and 100 degree rays (native every
# 10 degrees, the reference every 20) and rings at 2, 4, ..., 10.
_GRID_PROBES = {
    "full": [(math.pi / 4, 3.0), (5 * math.pi / 4, 7.0), (2.0, 4.0), (4.0, 6.0)],
    "sector": [(math.radians(60), 3.0), (math.radians(100), 7.0), (1.2, 4.0), (1.85, 6.0)],
}


def _gray_near(image, centre, radius=1) -> bool:
    x, y = int(round(centre[0])), int(round(centre[1]))
    win = image[y - radius : y + radius + 1, x - radius : x + radius + 1, :3].astype(int)
    neutral = (win.max(axis=2) - win.min(axis=2)) <= 8
    return bool((neutral & (win.max(axis=2) < 235) & (win.min(axis=2) > 120)).any())


def _border_ink(image) -> int:
    img = image[:, :, :3].astype(int)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return int((border.min(axis=1) < 200).sum())


@pytest.mark.xfail(
    strict=True,
    reason="unresolved native finding: the native reserve packs polar labels against the panel "
    "edge with zero outer padding (as Cartesian native guides, DATOVIZ_REVIEW_PLOT_MARGINS), so "
    "label glyph ink reaches the outermost canvas pixel column",
)
@pytest.mark.parametrize("view_name", ["full", "sector"])
def test_native_guide_labels_leave_the_canvas_border_clear(view_name):
    view = ps.full_view() if view_name == "full" else ps.sector_guide_view()
    shown = _native(_marker_scene(view, [[1.0, 5.0]]))
    assert _border_ink(shown.image) == 0


def test_native_guide_removal_and_restoration_in_one_session_are_exact():
    scene = ps.guide_scene()
    bare = replace(scene, polar_axis_guides=())
    session = _native_session()
    try:
        session.render(scene)
        first = _image(bytes(session.capture()))
        session.render(bare)
        removed = _image(bytes(session.capture()))
        session.render(scene)
        restored = _image(bytes(session.capture()))
    finally:
        session.close()
    fresh_bare = _native(bare).image
    assert np.array_equal(first, restored)
    assert np.array_equal(removed, fresh_bare)
    assert _grid_pixels(first) > 200 and _grid_pixels(removed) < _grid_pixels(first) // 10


# ---------------------------------------------------------------------------------------------
# Families, gaps and named refusals on the qualified runtime
# ---------------------------------------------------------------------------------------------


def _chord_only(kind):
    black = np.array([[0, 0, 0, 255]], dtype=np.uint8)
    if kind == "segment":
        return SegmentVisual(
            id="visual:x",
            start_positions=np.array([[0.5, 3.0]]),
            end_positions=np.array([[1.5, 6.0]]),
            colors=black,
            widths=2.0,
            coordinate_space=CoordinateSpace.DATA,
        )
    if kind == "mesh":
        return MeshVisual(
            id="visual:x",
            positions=np.array([[0.0, 2.0], [1.0, 2.0], [0.5, 8.0]]),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            color=np.array([200, 200, 200, 255], dtype=np.uint8),
            coordinate_space=CoordinateSpace.DATA,
        )
    if kind == "vector":
        return VectorVisual(
            id="visual:x",
            positions=np.array([[1.0, 3.0]]),
            vectors=np.array([[0.5, 2.0]]),
            colors=black,
            coordinate_space=CoordinateSpace.DATA,
        )
    return PrimitiveVisual(
        id="visual:x",
        positions=np.array([[0.5, 3.0], [1.5, 6.0]]),
        topology=PrimitiveTopology.LINE_LIST,
        colors=np.full((2, 4), 200, dtype=np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )


@pytest.mark.parametrize("kind", ["segment", "mesh", "vector", "line_primitive"])
def test_native_data_interpolation_of_chord_only_families_is_refused_before_resources(kind):
    from gsp_datoviz._state import DatovizV04Unsupported

    view = polar_view()
    visual = _chord_only(kind)
    attachment = VisualAttachment(
        visual.id, view.panel_id, view.id, interpolation=Interpolation.DATA
    )
    scene = single_panel_scene(
        id="scene:refuse",
        view2d=view,
        visuals=(visual,),
        attachments=(attachment,),
        canvas_size=CanvasSize.pixel_exact(480, 480),
    )
    session = _native_session()
    try:
        with pytest.raises(DatovizV04Unsupported, match="GSP_ATTACH_INTERPOLATION_UNSUPPORTED"):
            session.render(scene)
        assert session._renderers == []
    finally:
        session.close()
    chord = replace(scene, attachments=(replace(attachment, interpolation=Interpolation.CHORD),))
    drawn = _native(chord)
    assert not any(d.startswith("GSP_ATTACH_") for d in drawn.diagnostics), drawn.diagnostics


def test_native_retained_range_updates_and_consumed_layouts_are_refused_by_name():
    scene = ps.guide_scene()
    session = _native_session()
    try:
        session.render(scene)
        before = bytes(session.capture())
        view = scene.views2d[0]
        moved = replace(scene, views2d=(replace(view, y_range=(1.0, 8.0)),))
        with pytest.raises(ValueError, match="GSP_VIEW2D_ASPECT_UNSUPPORTED"):
            session.update_scene_2d(moved, expected_revision=session._scene_revisions[scene.id])
        assert bytes(session.capture()) == before  # the last scene stays intact
    finally:
        session.close()
    from gsp_datoviz._state import DatovizV04Unsupported
    from gsp_datoviz._xform import refuse_unrealized_xform

    with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED"):
        refuse_unrealized_xform(scene, (TRANSFORM_POLAR_CAPABILITY,), None, consumed_layout=True)


# ---------------------------------------------------------------------------------------------
# 200 retained point updates: the update path GSP owns on projected panels
# ---------------------------------------------------------------------------------------------


def test_native_200_point_updates_stay_exact_and_keep_the_layout():
    from gsp_datoviz._fixed_aspect import native_plot_rect

    view = ps.full_view()
    scene = ps.query_scene(view, ps.guide(view.id), image=False)
    points = scene.visuals[0]
    base = np.asarray(points.positions, dtype=np.float64)
    session = _native_session()
    try:
        renderer = session.render(scene)
        session.capture()
        plot0 = native_plot_rect(renderer.dvz, renderer.panel)
        state0 = _polar_state(renderer)
        updated = scene
        for step in range(1, 201):
            # Each marker turns by 1.8 degrees per step (one full turn over 200 steps, across
            # the seam) and breathes in radius inside the annulus.
            moved = base.copy()
            moved[:, 0] = base[:, 0] + step * (2.0 * math.pi / 200.0)
            moved[:, 1] = np.clip(base[:, 1] + 0.5 * math.sin(step / 7.0), 1.5, 9.5)
            visual = replace(points, positions=moved)
            revision = session.update_point(visual)
            assert revision == step
            updated = replace(updated, visuals=(visual,))
            png = bytes(session.capture())
            assert native_plot_rect(renderer.dvz, renderer.panel) == plot0, step
            state = _polar_state(renderer)
            assert state["revision"] == state0["revision"], step  # the guide is not relaid out
            assert int(state["status"]) == 0
            probe = (moved[1, 0] % (2.0 * math.pi), moved[1, 1])
            result = session.query(_query(probe))
            assert result.status is QueryStatus.HIT and result.item_id == 1, step
            assert result.data_coordinate == pytest.approx(probe, rel=1e-9, abs=1e-9)
            if step % 50 == 0:
                fresh = _native(updated)
                assert np.array_equal(_image(png), fresh.image), step
                _shots(f"updates_step{step}_native", png)
    finally:
        session.close()
