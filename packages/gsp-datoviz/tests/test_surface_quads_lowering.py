"""CPU fakes for retained surface lowering, precision, ABI and failure boundaries."""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    Camera3D,
    OrthographicProjection3D,
    PerspectiveProjection3D,
    StrokeJoin,
    SurfaceQuadVisual,
    View3D,
)
from gsp_datoviz import _surface_quads as lowering
from gsp_datoviz._state import DatovizV04Unsupported


SQUARE = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])


def quad(**changes):
    values = dict(
        id="surface",
        positions=SQUARE.copy(),
        fill_rgba8=np.array([[10, 20, 30, 255]], np.uint8),
        edge_rgba8=np.array([[1, 2, 3, 255]], np.uint8),
        widths_px=np.array([2.0]),
        polygon_ids=(9,),
    )
    values.update(changes)
    return SurfaceQuadVisual(**values)


class FakeDvz:
    DVZ_PATH_JOIN_MITER, DVZ_PATH_JOIN_ROUND, DVZ_PATH_JOIN_BEVEL = 11, 12, 13
    DVZ_VISUAL_COORD_DATA = 7
    DVZ_CONTROLLER_APPLY = 3
    DVZ_VISUAL_CLIP_PLOT = 2
    DVZ_VISUAL_VIEWPORT_PLOT = 2

    def __init__(self):
        self.calls = []
        self.handle = object()
        self.attach_result = True
        self.constructor_error = False
        self.raw = SimpleNamespace(
            dvz_surface_quads=ctypes.CFUNCTYPE(
                ctypes.c_void_p,
                *([ctypes.c_void_p] * 5),
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_uint32,
            )(lambda *args: 0)
        )
        for name in (
            "DvzCameraDesc",
            "DvzCameraView",
            "DvzCameraProjection",
            "dvz_camera_desc",
            "dvz_camera_set_orthographic_bounds",
            "dvz_panel_view3d_desc",
            "dvz_panel_set_view3d_desc",
            "dvz_panel_camera",
            "DvzPanelView3DDesc",
            "dvz_camera_set_view",
        ):
            setattr(self, name, lambda *args: self.calls.append(("unexpected_probe", args)))

    def dvz_surface_quads(
        self, scene, positions, fills, edges, widths, join, miter_limit, count=None
    ):
        self.calls.append(
            (
                "construct",
                scene,
                positions.copy(),
                fills.copy(),
                edges.copy(),
                widths.copy(),
                join,
                miter_limit,
                count,
            )
        )
        for array in (positions, fills, edges, widths):
            assert array.flags.c_contiguous and array.flags.aligned
        assert positions.dtype == widths.dtype == np.float32
        assert fills.dtype == edges.dtype == np.uint8
        if self.constructor_error:
            raise ValueError("constructor refused")
        return self.handle

    def dvz_visual_attach_desc(self):
        return SimpleNamespace(
            clip_rect=0, viewport_rect=0, domain_x=9, domain_y=9, interpolation=9
        )

    def dvz_panel_add_visual(self, panel, handle, desc):
        self.calls.append(("attach", panel, handle, desc))
        return self.attach_result

    def dvz_visual_destroy(self, handle):
        self.calls.append(("destroy", handle))


def renderer(dvz=None, scale=1.0):
    return SimpleNamespace(
        dvz=dvz or FakeDvz(),
        scene="native_scene",
        panel="native_panel",
        panel_id="panel",
        axes3d_panels={},
        visuals={},
        width=640,
        height=480,
        panel_bounds=None,
        resolved_canvas=SimpleNamespace(framebuffer_per_canvas_px=scale),
        view3d=View3D(
            "view",
            "panel",
            Camera3D((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            OrthographicProjection3D((-2.0, 2.0), (-2.0, 2.0), (0.1, 100.0)),
        ),
    )


def test_readiness_is_nonexecuting_and_requires_real_native_binding_and_facade_signature():
    dvz = FakeDvz()
    assert lowering.surface_quads_ready(dvz)
    assert dvz.calls == []
    dvz.raw = SimpleNamespace()
    assert not lowering.surface_quads_ready(dvz)  # Python wrapper exists, C export does not.
    dvz = FakeDvz()
    dvz.dvz_surface_quads = lambda scene, count, positions: None
    assert not lowering.surface_quads_ready(dvz)
    dvz = FakeDvz()
    dvz.dvz_surface_quads = None
    assert not lowering.surface_quads_ready(dvz)
    assert dvz.calls == []


def test_recording_facade_preflight_never_executes_constructor_or_records_probe_calls():
    class Recorder:
        __slots__ = ("gsp_probe_runtime", "calls")

        def __init__(self):
            self.gsp_probe_runtime = FakeDvz()
            self.calls = []

        def __getattr__(self, name):
            if name == "dvz_surface_quads":

                def unsupported_wrapper(*args, **kwargs):
                    self.calls.append(name)
                    raise RuntimeError("not routed")

                return unsupported_wrapper
            return getattr(self.gsp_probe_runtime, name)

    recorder = Recorder()
    assert not lowering.surface_quads_ready(recorder)
    assert recorder.calls == recorder.gsp_probe_runtime.calls == []


@pytest.mark.parametrize("join", tuple(StrokeJoin))
@pytest.mark.parametrize("scale", (1.0, 2.0))
def test_lowering_retains_data_styles_disabled_rings_and_scales_framebuffer_width_once(join, scale):
    target = renderer(scale=scale)
    visual = quad(join=join, edge_rgba8=np.array([[1, 2, 3, 0]], np.uint8))
    handle = lowering.add_surface_quad_visual(target, visual)
    assert target.visuals == {"surface": handle}
    call = target.dvz.calls[0]
    np.testing.assert_array_equal(call[2], visual.positions)
    np.testing.assert_array_equal(call[4], visual.edge_rgba8)
    np.testing.assert_array_equal(call[5], visual.widths_px * scale)
    assert call[6] == {StrokeJoin.MITER: 11, StrokeJoin.ROUND: 12, StrokeJoin.BEVEL: 13}[join]
    assert call[7:9] == (4.0, 1)
    desc = target.dvz.calls[1][3]
    assert (desc.controller_mode, desc.coord_space, desc.clip_rect, desc.viewport_rect) == (
        3,
        7,
        2,
        2,
    )
    assert (desc.domain_x, desc.domain_y, desc.interpolation) == (0, 0, 0)


def test_float64_rebase_precedes_float32_conversion_and_does_not_mutate_source(monkeypatch):
    offset = np.array([1e12, 1e12, 1e12])
    visual = quad(positions=SQUARE + offset)
    target = renderer()
    target.view3d = View3D(
        "view",
        "panel",
        Camera3D(tuple(offset + [0, 0, 5]), tuple(offset), (0.0, 1.0, 0.0)),
        OrthographicProjection3D((-2.0, 2.0), (-2.0, 2.0), (0.1, 100.0)),
    )
    monkeypatch.setattr(lowering, "active_data_offset", lambda renderer: tuple(offset))
    lowering.add_surface_quad_visual(target, visual)
    np.testing.assert_array_equal(target.dvz.calls[0][2], SQUARE)
    np.testing.assert_array_equal(visual.positions, SQUARE + offset)


@pytest.mark.parametrize(
    "change,scale",
    (
        ({"positions": SQUARE + 1e12}, 1.0),
        ({"widths_px": np.array([2048.1])}, 2.0),
        ({"widths_px": np.array([1e-300])}, 1.0),
    ),
)
def test_invalid_native_geometry_or_effective_width_fails_before_allocation(change, scale):
    target = renderer(scale=scale)
    with pytest.raises(DatovizV04Unsupported):
        lowering.add_surface_quad_visual(target, quad(**change))
    assert target.dvz.calls == [] and target.visuals == {}


def test_constructor_failure_and_failed_attachment_preserve_previous_mapping_and_cleanup():
    for failure in ("null", "exception", "attachment"):
        target = renderer()
        target.visuals["prior"] = object()
        before = dict(target.visuals)
        if failure == "null":
            target.dvz.handle = None
        elif failure == "exception":
            target.dvz.constructor_error = True
        else:
            target.dvz.attach_result = False
        with pytest.raises((DatovizV04Unsupported, ValueError)):
            lowering.add_surface_quad_visual(target, quad())
        assert target.visuals == before
        assert [call[0] for call in target.dvz.calls].count("destroy") == (failure == "attachment")
    target = renderer()
    target.visuals["surface"] = object()
    with pytest.raises(DatovizV04Unsupported, match="complete candidate scene"):
        lowering.add_surface_quad_visual(target, quad(revision=1))
    assert target.dvz.calls == []


def test_old_native_count_slot_and_unsupported_view_refuse_without_allocating():
    dvz = FakeDvz()
    dvz.raw.dvz_surface_quads = ctypes.CFUNCTYPE(ctypes.c_void_p, *([ctypes.c_void_p] * 8))(
        lambda *args: 0
    )
    assert not lowering.surface_quads_ready(dvz)
    assert dvz.calls == []
    target = renderer()
    target.view3d = None
    with pytest.raises(DatovizV04Unsupported, match="View3D"):
        lowering.add_surface_quad_visual(target, quad())
    assert target.dvz.calls == []


def test_native_width_boundary_and_zero_width_are_exactly_once():
    target = renderer(scale=2.0)
    lowering.add_surface_quad_visual(target, quad(widths_px=np.array([2048.0])))
    assert target.dvz.calls[0][5][0] == 4096.0
    target = renderer(scale=2.0)
    lowering.add_surface_quad_visual(target, quad(widths_px=np.array([0.0])))
    assert target.dvz.calls[0][5][0] == 0.0


def test_projection_error_uses_framebuffer_allocation_and_does_not_hide_generic_failures(
    monkeypatch,
):
    target = renderer()
    target.width = target.height = 10
    target.resolved_canvas.framebuffer_width = target.resolved_canvas.framebuffer_height = 1000
    calls = iter(((0.0, 0.0, 0.0), (0.003, 0.0, 0.0)))
    monkeypatch.setattr(lowering, "project_view3d_data_point", lambda *args, **kwargs: next(calls))
    with pytest.raises(DatovizV04Unsupported, match="one pixel"):
        lowering._projected_precision(target, SQUARE, SQUARE.astype(np.float32), None)

    def fail(*args, **kwargs):
        raise ValueError("unrelated invalid projection")

    monkeypatch.setattr(lowering, "project_view3d_data_point", fail)
    with pytest.raises(DatovizV04Unsupported, match="invalid source projection"):
        lowering._projected_precision(target, SQUARE, SQUARE.astype(np.float32), None)


def test_behind_camera_refusal_is_distinguished_from_unrelated_invalid_projection(monkeypatch):
    target = renderer()
    target.view3d = View3D(
        "view",
        "panel",
        target.view3d.camera,
        PerspectiveProjection3D(fov_y_degrees=45.0, near_far=(0.1, 100.0)),
    )
    behind = SQUARE + np.array([0.0, 0.0, 10.0])
    lowering._projected_precision(target, behind, behind.astype(np.float32), None)

    def fail(*args, **kwargs):
        raise ValueError("unrelated invalid projection")

    monkeypatch.setattr(lowering, "project_view3d_data_point", fail)
    with pytest.raises(DatovizV04Unsupported, match="invalid source projection"):
        lowering._projected_precision(target, behind, behind.astype(np.float32), None)


def test_native_session_replaces_complete_surface_and_rejects_stale_content():
    import os
    from dataclasses import replace
    from conformance.p038_support import single_panel_scene
    from gsp.backends import SessionRequest
    from gsp.protocol import CanvasSize, QueryRequest, QueryStatus, prepare_surface_quad_replacement
    from gsp_datoviz.session import DatovizSession

    if os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1":
        pytest.skip("native GPU runtime required")
    dvz = pytest.importorskip("datoviz")
    if not lowering.surface_quads_ready(dvz):
        pytest.skip("surface quad ABI unavailable")
    v = quad()
    s = single_panel_scene(
        id="scene",
        view3d=renderer().view3d,
        visuals=(v,),
        canvas_size=CanvasSize.pixel_exact(480, 360),
    )
    with DatovizSession(request=SessionRequest()) as session:
        r = session.render(s)
        original = r.capture_png_bytes()
        assert (
            session.query(QueryRequest("query", "panel", (0.0, 0.0))).status
            is QueryStatus.UNSUPPORTED
        )
        changed = prepare_surface_quad_replacement(
            s, replace(v, revision=1, widths_px=v.widths_px * 4)
        )
        current = session.render(changed)
        assert current.capture_png_bytes() != original
        with pytest.raises(ValueError, match="newer revision"):
            session.render(s)
        invalid = prepare_surface_quad_replacement(
            changed, replace(v, revision=2, widths_px=np.array([5000.0]))
        )
        with pytest.raises(DatovizV04Unsupported, match="surface_quad_width"):
            session.render(invalid)
        assert session._query_target(s.id)[1] is current
        assert session.scene_revision(s.id) == 1
