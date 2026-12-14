"""CPU-only fakes: never invoke the real native rectangle constructor."""

import ctypes
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, PathCoverage, PathPaintOperation, PathVisual, View2D
from gsp_datoviz import _path_rectangle as lowering
from gsp_datoviz._state import DatovizV04Unsupported


SQUARE = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0]])


def rectangle(count=1, **changes):
    fields = dict(
        id="bars",
        positions=np.tile(SQUARE, (count, 1)),
        path_lengths=(5,) * count,
        colors=np.tile(np.array([[0, 0, 255, 128]], np.uint8), (count, 1)),
        widths=3.0,
        coordinate_space=CoordinateSpace.DATA,
        coverage=PathCoverage.SINGLE_PAINT_RECTANGLE,
        paint_operations=tuple(PathPaintOperation(i, 1, 2**53 + 7 + i) for i in range(count)),
    )
    fields.update(changes)
    return PathVisual(**fields)


class Scene(ctypes.Structure):
    pass


class Visual(ctypes.Structure):
    pass


class Color(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint8) for name in ("r", "g", "b", "a")]


class FakeDvz:
    DvzColor = Color
    DVZ_VISUAL_COORD_DATA = 7
    DVZ_CONTROLLER_APPLY = 3

    def __init__(self):
        self.calls = []
        # A real C function pointer signature is inspected but never executed.
        native = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.POINTER(Scene),
            ctypes.c_void_p,
            Color,
            ctypes.c_float,
            ctypes.c_uint32,
        )(lambda *args: pytest.fail("readiness executed C"))
        native.restype = ctypes.POINTER(Visual)
        self.raw = SimpleNamespace(
            DvzScene=Scene, DvzVisual=Visual, DvzColor=Color, dvz_path_rectangle=native
        )

        def construct(scene, corners, color, width_px, corner_count=None):
            index = sum(call[0] == "construct" for call in self.calls)
            self.calls.append(("construct", corners, color, width_px))
            assert corners.shape == (4, 2) and corners.dtype == np.float32
            assert corners.flags.c_contiguous and corners.flags.aligned
            assert isinstance(color, Color)
            if index == getattr(self, "fail_construct", -1):
                return None
            return index + 10

        construct.argtypes = native.argtypes
        construct.restype = native.restype
        self.dvz_path_rectangle = construct

    def dvz_visual_attach_desc(self):
        return SimpleNamespace(
            clip_rect=0, viewport_rect=0, domain_x=9, domain_y=9, interpolation=9
        )

    def dvz_panel_add_visual(self, panel, handle, desc):
        self.calls.append(("attach", handle, desc))
        return -1 if handle == getattr(self, "fail_attach", None) else 0

    def dvz_visual_destroy(self, handle):
        self.calls.append(("destroy", handle))


def renderer(scale=1.0):
    calls = []

    def canvas_scale():
        calls.append("scale")
        return scale

    return SimpleNamespace(
        dvz=FakeDvz(),
        scene="candidate",
        panel="panel",
        panel_id="panel",
        axes3d_panels={},
        view=View2D("view", "panel"),
        view3d=None,
        grid_band=4,
        visuals={"prior": 99},
        _canvas_px_scale=canvas_scale,
        scale_calls=calls,
        resolved_canvas=SimpleNamespace(
            framebuffer_per_canvas_px=20, framebuffer_width=1024, framebuffer_height=768
        ),
    )


def test_readiness_nonexecuting_exact_signatures_and_recorders():
    dvz = FakeDvz()
    assert lowering.path_rectangle_ready(dvz)
    assert dvz.calls == []
    dvz.raw.dvz_path_rectangle.argtypes = [ctypes.c_void_p] * 5
    assert not lowering.path_rectangle_ready(dvz)
    dvz = FakeDvz()
    dvz.dvz_path_rectangle.argtypes = [ctypes.c_void_p] * 5
    assert not lowering.path_rectangle_ready(dvz)
    dvz = FakeDvz()
    dvz.dvz_path_rectangle = lambda scene, corners, color, width: None
    assert not lowering.path_rectangle_ready(dvz)
    dvz = FakeDvz()
    dvz.raw = None
    assert not lowering.path_rectangle_ready(dvz)

    class Recorder:
        gsp_probe_runtime = FakeDvz()

        def __getattr__(self, name):
            pytest.fail(f"recording access {name}")

    assert not lowering.path_rectangle_ready(Recorder())


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("start", range(4))
def test_preparation_preserves_signed_cycles_ids_arrays_and_scale(reverse, start):
    corners = np.roll(SQUARE[:4][::-1] if reverse else SQUARE[:4], start, axis=0)
    positions = np.vstack((corners, corners[0])) * [-3.0, 2.0]
    r = renderer(2.0)
    runs = lowering.prepare_path_rectangles(
        r, rectangle(2, positions=np.tile(positions, (2, 1)), widths=np.array([1.25, 2.5]))
    )
    assert [run.source_id for run in runs] == [2**53 + 7, 2**53 + 8]
    assert [run.first_run for run in runs] == [0, 1]
    assert [run.width_px for run in runs] == [2.5, 5.0]
    assert r.scale_calls == ["scale"]
    np.testing.assert_array_equal(runs[0].corners, positions[:4])
    assert runs[0].color == (0, 0, 255, 128)
    with pytest.raises(ValueError):
        runs[0].corners.flags.writeable = True
    with pytest.raises(FrozenInstanceError):
        runs[0].source_id = 1
    assert r.dvz.calls == []


def test_large_offset_rebases_float64_before_conversion(monkeypatch):
    r = renderer()
    monkeypatch.setattr(lowering, "active_data_offset", lambda renderer: (1e12, -1e12, 0.0))
    runs = lowering.prepare_path_rectangles(r, rectangle(positions=SQUARE + [1e12, -1e12]))
    np.testing.assert_array_equal(runs[0].corners, SQUARE[:4])
    monkeypatch.setattr(lowering, "active_data_offset", lambda renderer: None)
    with pytest.raises(DatovizV04Unsupported, match="precision"):
        lowering.prepare_path_rectangles(r, rectangle(positions=SQUARE + 1e12))


@pytest.mark.parametrize(
    "field,value",
    [
        ("coordinate_mapping", object()),
        ("transform", object()),
        ("widths", True),
        ("colors", np.array([[0.0, 0.0, 1.0, 0.5]])),
        ("path_lengths", (4,)),
        ("positions", SQUARE * [0.0, 1.0]),
    ],
)
def test_malformed_profile_never_allocates(field, value):
    visual = rectangle()
    object.__setattr__(visual, field, value)
    r = renderer()
    with pytest.raises((ValueError, TypeError)):
        lowering.add_path_rectangles(r, visual)
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}


def test_legacy_cpu_mapping_and_width_loss_refused_without_allocations():
    r = renderer()
    legacy = PathVisual("legacy", SQUARE, (5,), np.array([[0, 0, 0, 255]], np.uint8), 3.0)
    with pytest.raises(DatovizV04Unsupported):
        lowering.add_path_rectangles(r, legacy)
    r._cpu_map_data_visuals_to_view = True
    with pytest.raises(DatovizV04Unsupported):
        lowering.add_path_rectangles(r, rectangle())
    r._cpu_map_data_visuals_to_view = False
    for width in (1e-300, 4096.0):
        r._canvas_px_scale = lambda: 2.0
        with pytest.raises(DatovizV04Unsupported, match="width"):
            lowering.add_path_rectangles(r, rectangle(widths=width))
    assert r.dvz.calls == []


def test_construct_all_then_attach_order_no_publication():
    r = renderer()
    assert lowering.add_path_rectangles(r, rectangle(2)) == (10, 11)
    assert [call[0] for call in r.dvz.calls] == ["construct", "construct", "attach", "attach"]
    for call in r.dvz.calls[2:]:
        desc = call[2]
        assert (desc.coord_space, desc.clip_rect, desc.viewport_rect, desc.z_layer) == (7, 2, 2, 4)
        assert (desc.domain_x, desc.domain_y, desc.interpolation) == (0, 0, 0)
    assert r.visuals == {"prior": 99}


def test_failed_constructor_and_partial_attachment_cleanup():
    r = renderer()
    r.dvz.fail_construct = 1
    with pytest.raises(DatovizV04Unsupported):
        lowering.add_path_rectangles(r, rectangle(3))
    assert [call[0] for call in r.dvz.calls] == ["construct", "construct", "destroy"]
    assert r.dvz.calls[-1] == ("destroy", 10)
    r = renderer()
    r.dvz.fail_attach = 11
    with pytest.raises(Exception, match="attachment"):
        lowering.add_path_rectangles(r, rectangle(3))
    assert r.dvz.calls[-2:] == [("destroy", 11), ("destroy", 12)]
    assert r.visuals == {"prior": 99}  # candidate scene must still be discarded


def test_old_runtime_and_missing_view_refuse_without_publication():
    r = renderer()
    r.dvz.raw.dvz_path_rectangle = None
    with pytest.raises(DatovizV04Unsupported, match="runtime"):
        lowering.add_path_rectangles(r, rectangle())
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}
    r = renderer()
    r.view = None
    with pytest.raises(DatovizV04Unsupported, match="View2D"):
        lowering.add_path_rectangles(r, rectangle())
    assert r.dvz.calls == []


def large_rectangle(axis, edge=1000000.03125):
    positions = SQUARE.copy()
    positions[:, axis] *= edge / np.max(positions[:, axis])
    return rectangle(positions=positions)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_review_collision_has_sixteen_pixel_error_and_is_refused(axis, reverse):
    r = renderer()
    limits = (1000001.0, 999999.0) if reverse else (999999.0, 1000001.0)
    ranges = {"x_range" if axis == 0 else "y_range": limits}
    r.view = View2D("view", "panel", **ranges)
    r.resolved_canvas.framebuffer_height = 1024
    lossy = large_rectangle(axis)
    exact = large_rectangle(axis, 1000000.0)
    np.testing.assert_array_equal(lossy.positions.astype(np.float32), exact.positions)
    source_edge = np.max(lossy.positions[:, axis])
    native_edge = float(np.float32(source_edge))
    assert abs(source_edge - native_edge) / source_edge < 8 * np.finfo(np.float32).eps
    assert abs(source_edge - native_edge) / abs(limits[1] - limits[0]) * 1024 == 16
    for validate in (
        lowering.validate_rectangle_precision,
        lowering.prepare_path_rectangles,
        lowering.add_path_rectangles,
    ):
        with pytest.raises(DatovizV04Unsupported, match="precision.*one pixel"):
            validate(r, lossy)
    lowering.validate_rectangle_precision(r, exact)
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}


def test_proposed_tighter_view_refusal_preserves_active_view_and_prior_state():
    r = renderer()
    r.view = View2D("view", "panel", x_range=(0.0, 1000001.0))
    original_view = r.view
    visual = large_rectangle(0)
    lowering.validate_rectangle_precision(r, visual)
    lowering.prepare_path_rectangles(r, visual)
    proposed = View2D("view", "panel", x_range=(999999.0, 1000001.0))
    with pytest.raises(DatovizV04Unsupported, match="precision"):
        lowering.validate_rectangle_precision(r, visual, view=proposed)
    assert r.view is original_view
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}
    # An explicit valid view is used without consulting the active view's limits.
    r.view = proposed
    lowering.validate_rectangle_precision(r, visual, view=original_view)


def test_review_trillion_edge_and_later_lossy_run_refused_before_any_constructor():
    r = renderer()
    r.view = View2D("view", "panel", x_range=(1e12 - 100, 1e12 + 100))
    source_edge = 1e12
    error = abs(float(np.float32(source_edge)) - source_edge) / 200 * 1024
    assert error == 20971.52
    visual = rectangle(2, positions=np.vstack((SQUARE, large_rectangle(0, source_edge).positions)))
    with pytest.raises(DatovizV04Unsupported, match="precision.*one pixel"):
        lowering.add_path_rectangles(r, visual)
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}


@pytest.mark.parametrize("axis,dimension", [(0, "framebuffer_width"), (1, "framebuffer_height")])
def test_one_pixel_boundary_rechecked_after_framebuffer_or_dpi_change(axis, dimension):
    r = renderer()
    ranges = {"x_range" if axis == 0 else "y_range": (999984.0, 1000016.0)}
    r.view = View2D("view", "panel", **ranges)
    setattr(r.resolved_canvas, dimension, 1024)
    visual = large_rectangle(axis)
    # 0.03125 DATA error / 32 DATA span * 1024 physical pixels == 1 pixel.
    lowering.validate_rectangle_precision(r, visual)
    r.resolved_canvas.framebuffer_per_canvas_px *= 2
    setattr(r.resolved_canvas, dimension, 2048)
    with pytest.raises(DatovizV04Unsupported, match="precision"):
        lowering.add_path_rectangles(r, visual)
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}


def test_projected_error_uses_common_offset_f64_basis(monkeypatch):
    r = renderer()
    offset = np.array([1e12, -1e12])
    monkeypatch.setattr(lowering, "active_data_offset", lambda renderer: (*offset, 0.0))
    r.view = View2D("view", "panel", x_range=(1e12 + 999999, 1e12 + 1000001))
    safe = rectangle(positions=large_rectangle(0, 1000000.0).positions + offset)
    lowering.validate_rectangle_precision(r, safe)
    runs = lowering.prepare_path_rectangles(r, safe)
    np.testing.assert_array_equal(runs[0].corners, large_rectangle(0, 1000000.0).positions[:4])
    lossy = rectangle(positions=large_rectangle(0).positions + offset)
    with pytest.raises(DatovizV04Unsupported, match="precision.*one pixel"):
        lowering.add_path_rectangles(r, lossy)
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}


@pytest.mark.parametrize("dimension", ["framebuffer_width", "framebuffer_height"])
@pytest.mark.parametrize("value", [None, 0, -1, 1024.0, True, np.nan, np.inf])
def test_invalid_or_missing_framebuffer_dimensions_refused_before_calls(dimension, value):
    r = renderer()
    if value is None:
        delattr(r.resolved_canvas, dimension)
    else:
        setattr(r.resolved_canvas, dimension, value)
    with pytest.raises(DatovizV04Unsupported, match="precision.*allocation"):
        lowering.add_path_rectangles(r, rectangle())
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}


@pytest.mark.parametrize("axis", ["x_range", "y_range"])
@pytest.mark.parametrize("limits", [(1.0, 1.0), (0.0, np.inf), (np.nan, 1.0), (-1e308, 1e308)])
def test_invalid_or_collapsed_view_spans_refused_before_calls(axis, limits):
    r = renderer()
    # Emulate invalid retained state without relying on protocol constructor validation.
    object.__setattr__(r.view, axis, limits)
    with pytest.raises(DatovizV04Unsupported, match="precision.*span"):
        lowering.add_path_rectangles(r, rectangle())
    assert r.dvz.calls == [] and r.visuals == {"prior": 99}
