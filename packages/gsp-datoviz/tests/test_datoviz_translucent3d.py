"""ARCH-3D-1 section D: translucent View3D surfaces on native weighted transparency.

GPU-free tests cover the ``view3d.depth_order.v1`` probe and every named refusal (old runtimes,
lit/NDC/no-depth translucent meshes, the browser export). Native tests
(``GSP_NATIVE_AXIS_QUALIFICATION=1``) render offscreen on the matched runtime: two crossing
translucent surfaces in both attachment orders, opaque occlusion, labels after the transparent
pass, and query identity on the translucent surface.
"""

from __future__ import annotations

from dataclasses import replace
import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    VIEW3D_DEPTH_ORDER_CAPABILITY,
    CanvasSize,
    CoordinateSpace,
    DepthMode,
    MeshColorMode,
    MeshNormalGeneration,
    MeshNormalMode,
    MeshShading,
    MeshVisual,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryScope,
    VisualAttachment,
    project_view3d_data_point,
)
from gsp_datoviz import _axes3d
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.geometry import _validate_datoviz_mesh3d_visual

from conformance.axes3d_support import axes3d_scene, orbit_view3d

LIMITS = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
SIZE = (640, 480)
NATIVE = os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") == "1"
native = pytest.mark.skipif(
    not NATIVE, reason="native Datoviz capture runs in the GPU qualification lane"
)
ALL = (DATA_BOX3D_CAPABILITY, AXES3D_GUIDE_CAPABILITY, VIEW3D_DEPTH_ORDER_CAPABILITY)


@pytest.fixture
def shots():
    """Save captures to ``GSP_AXES3D_SHOTS_DIR`` when set (qualification evidence)."""
    root = os.environ.get("GSP_AXES3D_SHOTS_DIR")

    def save(name: str, png: bytes) -> None:
        if root:
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, f"translucent3d_{name}.png"), "wb") as handle:
                handle.write(png)

    return save


def _plane(
    visual_id: str,
    axis: int,
    rgba: np.ndarray,
    *,
    value: float = 0.0,
    span: float = 0.8,
    shading: MeshShading = MeshShading.UNLIT_RGBA,
    depth_test: DepthMode = DepthMode.ENABLED,
    space: CoordinateSpace = CoordinateSpace.DATA,
) -> MeshVisual:
    """A square of four triangles through the box centre, normal to ``axis``.

    ``rgba`` holds one uint8 RGBA row per face, so alpha can differ per face.
    """
    corners = np.array(
        [[-span, -span], [span, -span], [span, span], [-span, span], [0.0, 0.0]], dtype=np.float64
    )
    positions = np.insert(corners, axis, value, axis=1)
    positions.setflags(write=False)
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.uint32)
    return MeshVisual(
        visual_id,
        positions,
        faces,
        space,
        color=np.ascontiguousarray(np.broadcast_to(rgba, (4, 4)), dtype=np.uint8),
        color_mode=MeshColorMode.FACE,
        shading=shading,
        **(
            {
                "normal_mode": MeshNormalMode.FACE,
                "normal_generation": MeshNormalGeneration.FACE_FLAT,
            }
            if shading is MeshShading.FLAT_LAMBERT
            else {}
        ),
        depth_test=depth_test,
        depth_write=DepthMode.DISABLED if rgba[..., 3].min() < 255 else DepthMode.ENABLED,
    )


RED = np.array([[220, 30, 30, 120], [220, 30, 30, 150], [220, 30, 30, 120], [220, 30, 30, 150]])
BLUE = np.array([[30, 60, 220, 130]] * 4)
OPAQUE = np.array([[30, 160, 60, 255]] * 4)


def _scene(*meshes: MeshVisual, view=None, labels=("x", "y", "z")):
    view = view or orbit_view3d(azimuth_deg=-60, elevation_deg=28, limits=LIMITS, distance=3.4)
    base = axes3d_scene(
        view,
        positions=np.zeros((0, 3), dtype=np.float64),
        labels=labels,
        canvas_size=CanvasSize.pixel_exact(*SIZE),
    )
    panel = base.panels[0].id
    visuals = tuple(v for v in base.visuals if v.id != "visual:markers") + meshes
    attachments = tuple(
        VisualAttachment(mesh.id, panel, view.id, z_order=order)
        for order, mesh in enumerate(meshes)
    )
    return replace(base, visuals=visuals, attachments=attachments), view


# ---------------------------------------------------------------------------------------------
# GPU-free: probe and refusals
# ---------------------------------------------------------------------------------------------


def _ready_dvz(**drop: bool) -> SimpleNamespace:
    import ctypes

    def record(size: int) -> type:
        return type("R", (ctypes.Structure,), {"_fields_": [("pad", ctypes.c_ubyte * size)]})

    names: dict[str, object] = {
        name: (lambda *a: 0)
        for name in (
            *_axes3d.DATA_BOX3D_FUNCTIONS,
            *_axes3d.AXES3D_FUNCTIONS,
            *_axes3d.DEPTH_ORDER_FUNCTIONS,
        )
    }
    records = {**_axes3d.DATA_BOX3D_RECORDS, **_axes3d.AXES3D_RECORDS}
    names.update({name: record(size) for name, size in records.items()})
    names.update({name: index for index, name in enumerate(_axes3d.AXES3D_CONSTANTS)})
    names["DVZ_ALPHA_WBOIT"] = 2
    for name in drop:
        names.pop(name)
    return SimpleNamespace(**names)


def test_depth_order_is_advertised_only_with_the_axes_and_the_weighted_alpha_mode():
    assert _axes3d.datoviz_axes3d_capabilities(_ready_dvz()) == ALL
    for missing in ("DVZ_ALPHA_WBOIT", "dvz_visual_set_alpha_mode"):
        dvz = _ready_dvz(**{missing: True})
        assert VIEW3D_DEPTH_ORDER_CAPABILITY not in _axes3d.datoviz_axes3d_capabilities(dvz)
        assert any(missing in item for item in _axes3d.datoviz_depth_order_diagnostics(dvz))
    # Without the native 3D axes, the pass order (labels after data) is not realized either.
    dvz = _ready_dvz(dvz_axes3d_selection=True)
    assert _axes3d.datoviz_axes3d_capabilities(dvz) == (DATA_BOX3D_CAPABILITY,)


def test_matched_wheel_advertises_depth_order_from_symbols_without_a_device():
    datoviz = pytest.importorskip("datoviz")
    if _axes3d.datoviz_axes3d_diagnostics(datoviz):
        pytest.skip("installed Datoviz predates the native 3D axes contract")
    assert _axes3d.datoviz_axes3d_capabilities(datoviz) == ALL


def test_translucent_surfaces_are_refused_by_name_on_runtimes_without_depth_order():
    scene, _ = _scene(_plane("mesh:red", 2, RED))
    assert _axes3d.translucent_view3d_meshes(scene) == ("mesh:red",)
    for advertised in ((), (DATA_BOX3D_CAPABILITY, AXES3D_GUIDE_CAPABILITY)):
        with pytest.raises(
            DatovizV04Unsupported, match=r"^mesh3d_alpha_not_strict: .*view3d\.depth_order\.v1"
        ):
            _axes3d.refuse_unrealized_translucent_view3d(scene, advertised)
    _axes3d.refuse_unrealized_translucent_view3d(scene, ALL)
    # Opaque meshes never need the capability.
    opaque, _ = _scene(_plane("mesh:green", 2, OPAQUE))
    assert _axes3d.translucent_view3d_meshes(opaque) == ()
    _axes3d.refuse_unrealized_translucent_view3d(opaque, ())


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"shading": MeshShading.FLAT_LAMBERT}, "flat_lambert"),
        ({"depth_test": DepthMode.DISABLED}, "disables depth testing"),
    ],
)
def test_translucent_meshes_outside_the_bounded_material_keep_their_refusal(fields, reason):
    scene, _ = _scene(_plane("mesh:red", 2, RED, **fields))
    with pytest.raises(DatovizV04Unsupported, match=rf"^mesh3d_alpha_not_strict: .*{reason}"):
        _axes3d.refuse_unrealized_translucent_view3d(scene, ALL)


def test_lowering_without_the_weighted_route_still_refuses_translucent_3d_meshes():
    view = orbit_view3d(azimuth_deg=-60, elevation_deg=28, limits=LIMITS)
    mesh = _plane("mesh:red", 2, RED)
    with pytest.raises(DatovizV04Unsupported, match="^mesh3d_alpha_not_strict"):
        _validate_datoviz_mesh3d_visual(mesh, view)
    _validate_datoviz_mesh3d_visual(mesh, view, translucent_wboit=True)
    ndc = _plane("mesh:ndc", 2, RED, space=CoordinateSpace.NDC)
    with pytest.raises(DatovizV04Unsupported, match="^mesh3d_alpha_not_strict"):
        _validate_datoviz_mesh3d_visual(ndc, None)


def test_browser_scene_call_export_refuses_translucent_3d_before_a_packet():
    from gsp_datoviz.scene_calls import SceneCallsExportUnsupported, export_scene_calls

    scene, _ = _scene(_plane("mesh:red", 2, RED))
    with pytest.raises(SceneCallsExportUnsupported, match="View3D"):
        export_scene_calls(scene)


# ---------------------------------------------------------------------------------------------
# Native offscreen qualification
# ---------------------------------------------------------------------------------------------


def _render(scene, *, keep_open: bool = False):
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    try:
        renderer = session.render(scene)
        png = bytes(renderer.capture_png_bytes())
        diagnostics = session.diagnostics
    except BaseException:
        session.close()
        raise
    if keep_open:
        return session, png, diagnostics
    session.close()
    return png, diagnostics


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.int32)


def _pixel(view, point) -> tuple[int, int]:
    """Row, column of a DATA point in the full-canvas panel (y down)."""
    ndc = project_view3d_data_point(view, tuple(point), aspect_ratio=SIZE[0] / SIZE[1])
    return int((1.0 - ndc[1]) * 0.5 * SIZE[1]), int((ndc[0] + 1.0) * 0.5 * SIZE[0])


@native
def test_native_session_advertises_depth_order_lazily():
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    try:
        assert session.capabilities.supports_view3d_capability(VIEW3D_DEPTH_ORDER_CAPABILITY)
    finally:
        session.close()


@native
def test_native_crossing_translucent_surfaces_are_order_independent(shots):
    red = _plane("mesh:red", 2, RED)  # z = 0 plane
    blue = _plane("mesh:blue", 0, BLUE)  # x = 0 plane, crossing the red one
    positions = (red.positions.copy(), blue.positions.copy())
    forward, view = _scene(red, blue)
    backward, _ = _scene(blue, red)
    png_a, diagnostics = _render(forward)
    png_b, _ = _render(backward)
    shots("crossing_red_blue", png_a)
    shots("crossing_blue_red", png_b)
    a, b = _image(png_a), _image(png_b)
    assert _axes3d.VIEW3D_TRANSLUCENT_WBOIT_ADAPTATION in diagnostics
    # Producer arrays are untouched.
    assert np.array_equal(red.positions, positions[0])
    assert np.array_equal(blue.positions, positions[1])
    # Weighted blending does not depend on attachment order.
    assert np.abs(a - b).max() <= 3, np.abs(a - b).max()
    background = a[2, 2]
    # A red-only point (right of the blue plane on screen): translucent red over the
    # background, not opaque red.
    r, c = _pixel(view, (0.7, 0.7, 0.0))
    red_only = a[r, c]
    assert red_only[0] > red_only[2] + 40 and red_only[1] > 60, red_only
    assert np.abs(red_only - background).max() > 40
    # A blue-only point, with the background showing through.
    r, c = _pixel(view, (0.0, 0.5, 0.6))
    blue_only = a[r, c]
    assert blue_only[2] > blue_only[0] + 40 and blue_only[1] > 60, blue_only
    # Where both surfaces cover the pixel, both colours contribute, in either order.
    for point in ((0.0, -0.6, 0.0), (0.0, 0.6, 0.0)):
        r, c = _pixel(view, point)
        for image in (a, b):
            both = image[r, c]
            assert both[0] > 70 and both[2] > 70, (point, both)


@native
def test_native_opaque_data_hides_translucent_data_behind_it(shots):
    # The opaque green plane is nearer the camera (azimuth -60: the +y half faces away).
    opaque = _plane("mesh:green", 1, OPAQUE, value=-0.5, span=0.6)
    red = _plane("mesh:red", 1, RED, value=0.5, span=0.6)
    for meshes, name in (((opaque, red), "opaque_first"), ((red, opaque), "translucent_first")):
        scene, view = _scene(*meshes)
        png, _ = _render(scene)
        shots(name, png)
        image = _image(png)
        r, c = _pixel(view, (0.0, -0.5, 0.0))
        assert np.abs(image[r, c] - np.array([30, 160, 60])).max() <= 6, image[r, c]


@native
def test_native_labels_and_ticks_stay_above_the_transparent_pass(shots):
    # Matches the native axg_translucent_overlay check: a wide translucent plane through
    # the whole box leaves the dark guide text and lines as they were.
    wide = _plane("mesh:wide", 2, np.array([[40, 200, 60, 110]] * 4), span=1.0)
    before, view = _scene()
    after, _ = _scene(wide)
    png_before, _ = _render(before)
    png_after, _ = _render(after)
    shots("labels_before", png_before)
    shots("labels_after", png_after)
    a, b = _image(png_before), _image(png_after)
    dark = (a[..., 0] < 90) & (a[..., 1] < 90) & (a[..., 2] < 90)
    assert dark.sum() > 300
    kept = (np.abs(a - b).max(axis=2) <= 24) & dark
    assert kept.sum() >= dark.sum() * 95 // 100, (kept.sum(), dark.sum())
    r, c = _pixel(view, (0.3, 0.3, 0.0))
    assert b[r, c][1] > b[r, c][0] + 30  # the plane tints the inside of the box


def _query(mesh: MeshVisual, point) -> object:
    scene, view = _scene(mesh)
    session, _, _ = _render(scene, keep_open=True)
    try:
        row, col = _pixel(view, point)
        return session.query(
            QueryRequest(
                id="query:surface",
                panel_id=scene.panels[0].id,
                coordinate=(col + 0.5, row + 0.5),  # panel pixels, y down
                coordinate_space=QueryCoordinateSpace.PANEL,
                scope=QueryScope.DATA,
                requested_payload=(QueryPayload.IDENTITY,),
            )
        )
    finally:
        session.close()


@native
def test_native_query_identity_on_a_translucent_surface_matches_the_opaque_path():
    point = (0.4, 0.0, 0.0)
    translucent = _query(_plane("mesh:surface", 2, RED), point)
    opaque = _query(_plane("mesh:surface", 2, OPAQUE), point)
    assert translucent.hit and translucent.visual_id == "mesh:surface", translucent
    assert (translucent.visual_family, translucent.item_id) == (
        opaque.visual_family,
        opaque.item_id,
    )
