"""GSP ordered stock marker submission, independently of native pixel qualification."""

import ctypes
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from gsp.protocol import StockMarkerBatchV1, StockMarkerProfile, StockMarkerStyleV1, View2D
from gsp_datoviz import _stock_markers as stock


def _visual(profile):
    rgba = np.array([[128, 64, 32, 127], [64, 128, 255, 255]], np.uint8)
    return StockMarkerBatchV1(
        "stock:1",
        np.array([[0.25, 0.25], [0.5, 0.75]]),
        np.array([3, 5], np.uint32),
        np.array([0.25, 4.0]),
        StockMarkerStyleV1(
            profile,
            stroke_width_px=2.5,
            quarter_turns=3
            if profile in (StockMarkerProfile.TRIANGLE_MITER, StockMarkerProfile.TRIANGLE_ROUND)
            else 0,
        ),
        6,
        face_rgba8=None if profile is StockMarkerProfile.OPEN_PLUS else rgba,
        edge_rgba8=rgba[::-1],
        revision=100,
        order=42.5,
    )


def _fake(monkeypatch, profile):
    ops = []
    handle = object()
    desc = SimpleNamespace()
    name, code, _ = stock._PROFILES[profile]
    api = SimpleNamespace(**{"DVZ_STOCK_MARKER_PROFILE_V1_" + name: code})

    def create(*args, **kwargs):
        ops.append(("array", args, kwargs))
        return handle

    api.stock_marker_v1 = create
    renderer = SimpleNamespace(
        dvz=api,
        scene=object(),
        panel=object(),
        grid_band=-3,
        view=View2D("view:1", "panel:1"),
        view3d=None,
        _cpu_map_data_visuals_to_view=False,
        _canvas_px_scale=lambda: 1.75,
        visuals={},
    )
    renderer.resolved_canvas = SimpleNamespace(
        canvas_to_host_scale_x=1.75,
        canvas_to_host_scale_y=1.75,
        device_scale_x=2.0,
        device_scale_y=2.0,
    )
    monkeypatch.setattr(stock, "_binding_ok", lambda *args: True)
    monkeypatch.setattr(stock, "_live", lambda dvz: api)
    monkeypatch.setattr(stock, "_capacity", lambda renderer, need: (147 + need, 240 + need))

    def create_desc(dvz, **kw):
        ops.append(("desc", kw))
        return desc

    monkeypatch.setattr(stock, "_visual_attach_desc", create_desc)
    monkeypatch.setattr(stock, "_add_visual_to_panel", lambda *args: ops.append(("attach", args)))
    monkeypatch.setitem(
        sys.modules,
        "datoviz._ctypes",
        SimpleNamespace(dvz_visual_destroy=lambda h: ops.append(("destroy", h))),
    )
    return renderer, ops, handle


@pytest.mark.parametrize("profile", list(StockMarkerProfile))
def test_one_batch_one_native_operation_in_grid_band(monkeypatch, profile):
    renderer, ops, handle = _fake(monkeypatch, profile)
    v = _visual(profile)
    assert stock.add_stock_marker_visual(renderer, v) is handle
    assert renderer.visuals == {v.id: handle}
    assert [op[0] for op in ops] == ["desc", "array", "attach"]
    assert ops[0][1] == dict(coord_space="data", z_layer=-3)
    args, kwargs = ops[1][1:]
    assert args[1] is v.positions and args[2] is v.source_indices
    assert args[3] is v.nominal_sizes_px and args[4] == v.source_count
    assert kwargs["canvas_to_logical_scale"] == 1.75
    assert kwargs["face_rgba8"] is v.face_rgba8 and kwargs["edge_rgba8"] is v.edge_rgba8
    assert kwargs["stroke_width_px"] == 2.5 and kwargs["revision"] == 100
    assert kwargs["profile"] == stock._PROFILES[profile][1]
    assert kwargs["quarter_turns"] == v.style.quarter_turns
    assert ops[-1][1][2] is handle


@pytest.mark.parametrize(
    "failure", ["null", "attach", "capacity", "after", "scale", "mapped", "foreign"]
)
def test_failed_admission_never_publishes_handle(monkeypatch, failure):
    v = _visual(StockMarkerProfile.DISC)
    renderer, ops, handle = _fake(monkeypatch, v.style.profile)

    def fault(*args):
        raise ValueError("refused")

    if failure == "null":
        renderer.dvz.stock_marker_v1 = lambda *args, **kw: None
    if failure == "attach":
        monkeypatch.setattr(stock, "_add_visual_to_panel", fault)
    if failure == "capacity":
        monkeypatch.setattr(stock, "_capacity", fault)
    if failure == "after":
        monkeypatch.setattr(stock, "_capacity", lambda *args: (126, 125))
    if failure == "scale":
        renderer._canvas_px_scale = lambda: float("nan")
    if failure == "mapped":
        renderer._cpu_map_data_visuals_to_view = True
    if failure == "foreign":
        renderer.dvz.DVZ_STOCK_MARKER_PROFILE_V1_DISC = 2
    with pytest.raises((stock.DatovizV04Unsupported, ValueError)):
        stock.add_stock_marker_visual(renderer, v)
    assert renderer.visuals == {}
    assert (("destroy", handle) in ops) == (failure == "attach")


def test_unknown_recorders_and_legacy_libraries_are_never_probed(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("foreign constructor executed")

    legacy = SimpleNamespace(dvz_scene=forbidden)
    monkeypatch.setitem(sys.modules, "datoviz", legacy)
    assert stock.stock_marker_capabilities(legacy) == ()
    fake = SimpleNamespace(_real=legacy, stock_marker_v1=forbidden)
    assert stock.stock_marker_capabilities(fake) == ()
    legacy.stock_marker_v1 = forbidden
    monkeypatch.setitem(sys.modules, "datoviz._ctypes", SimpleNamespace())
    assert stock.stock_marker_capabilities(legacy) == ()


def test_scene_panel_and_node_counters_have_distinct_limits(monkeypatch):
    class Owner(ctypes.Structure):
        _fields_ = [("slot", ctypes.c_uint32)]

    live = SimpleNamespace(DvzScene=Owner, DvzPanel=Owner)
    for name in ("scene", "panel"):
        counter = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.POINTER(Owner))(
            lambda p: p.contents.slot
        )
        setattr(live, "dvz_" + name + "_visual_slots_remaining", counter)
    monkeypatch.setitem(sys.modules, "datoviz._ctypes", live)
    renderer = SimpleNamespace(
        dvz=live, scene=ctypes.pointer(Owner(1)), panel=ctypes.pointer(Owner(129))
    )
    assert stock._capacity(renderer, 1) == (1, 129)
    for counters in ((1, 128), (0, 256), (257, 256), (1, 257)):
        renderer.scene.contents.slot, renderer.panel.contents.slot = counters
        with pytest.raises(stock.DatovizV04Unsupported):
            stock._capacity(renderer, 1)


def test_wrapped_metadata_is_not_runtime_authority(monkeypatch):
    from functools import wraps
    from types import ModuleType

    invoked = []
    module = ModuleType("datoviz")
    monkeypatch.setitem(sys.modules, "datoviz", module)
    proxy = SimpleNamespace(_real=module)
    for name in (
        "dvz_scene",
        "dvz_panel_add_visual",
        "dvz_panel_visual_slots_remaining",
        "dvz_scene_visual_slots_remaining",
        "stock_marker_v1",
    ):

        def op(*args, **kwargs):
            invoked.append((args, kwargs))
            return "live"

        setattr(module, name, op)
        setattr(proxy, name, wraps(op)(lambda *a, **kw: "recorder"))
    assert stock._live(proxy) is None
    assert stock.stock_marker_capabilities(proxy) == ()
    assert invoked == []
    with pytest.raises(TypeError):
        stock._LiveObserver(proxy, print)
    events = []
    observer = stock._LiveObserver(module, lambda *record: events.append(record))
    assert stock._live(observer) is module
    assert observer.stock_marker_v1(3, size=1) == "live"
    assert invoked == [((3,), {"size": 1})]
    assert events == [("stock_marker_v1", (3,), "live", {"size": 1})]
    with pytest.raises(AttributeError):
        observer.stock_marker_v1 = proxy.stock_marker_v1

    class Fake(stock._LiveObserver):
        def stock_marker_v1(self, *a, **kw):
            return "fake"

    assert stock._live(Fake(module, print)) is None


def test_stock_resource_reservations_check_separate_limits():
    from dataclasses import replace
    import gsp.protocol as gp
    from gsp import Scene

    v = _visual(StockMarkerProfile.DISC)
    panel = gp.Panel("main")
    view = gp.View2D("view", "main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))

    def make(n):
        batches = tuple(replace(v, id=f"batch:{i}") for i in range(n))
        return Scene(
            "scene",
            (panel,),
            gp.full_target_panel_layout("main"),
            visuals=batches,
            attachments=tuple(
                gp.VisualAttachment(b.id, "main", "view", visible=i != 0)
                for i, b in enumerate(batches)
            ),
            views2d=(view,),
        )

    assert stock.stock_reservations(make(108), 24) == (128, {"main": 126})
    with pytest.raises(stock.DatovizV04Unsupported, match="render pass"):
        stock.stock_reservations(make(109), 24)
    with pytest.raises(stock.DatovizV04Unsupported, match="lifetime"):
        stock.stock_reservations(make(237), 24)
    with pytest.raises(stock.DatovizV04Unsupported, match="upload"):
        stock.stock_reservations(make(1), 23)


def test_stock_render_budget_is_per_panel_with_shared_scene_lifetime():
    from dataclasses import replace
    import gsp.protocol as gp
    from gsp import Scene

    marker = _visual(StockMarkerProfile.DISC)

    def make(counts):
        panels, placements, views, titles, visuals, attachments = [], [], [], [], [], []
        for i, count in enumerate(counts):
            panel, view = f"panel:{i}", f"view:{i}"
            panels.append(gp.Panel(panel))
            rect = gp.NormalizedRenderTargetRect((i % 3) * 0.3, (i // 3) * 0.5, 0.3, 0.5)
            placements.append(gp.PanelPlacement(panel, rect))
            views.append(gp.View2D(view, panel))
            titles.append(gp.PanelTextGuide(f"title:{i}", panel, gp.PanelTextRole.TITLE, "Data"))
            for j in range(count):
                batch = replace(marker, id=f"batch:{i}:{j}")
                visuals.append(batch)
                attachments.append(gp.VisualAttachment(batch.id, panel, view, visible=j == 0))
        return Scene(
            "scene",
            tuple(panels),
            gp.ExplicitPanelLayoutV1(tuple(placements)),
            visuals=tuple(visuals),
            attachments=tuple(attachments),
            views2d=tuple(views),
            panel_text_guides=tuple(titles),
        )

    assert stock.stock_reservations(make([1] * 6), 24) == (
        140,
        {f"panel:{i}": 23 for i in range(6)},
    )
    # Each titled panel reserves 22 decoration slots plus two shared slots.
    assert stock.stock_reservations(make([104, 1]), 24) == (151, {"panel:0": 126, "panel:1": 23})
    with pytest.raises(stock.DatovizV04Unsupported, match="render pass"):
        stock.stock_reservations(make([1, 105]), 24)
    with pytest.raises(stock.DatovizV04Unsupported, match="lifetime"):
        stock.stock_reservations(make([21] * 6), 24)


def test_stock_settling_checks_pixels_layout_and_headroom(monkeypatch):
    state = [1, 2, 2]
    frames = [b"second", b"second"]
    renderer = SimpleNamespace(capture_png_bytes=lambda: frames.pop(0))
    monkeypatch.setattr(stock, "verify_stock_capacity", lambda *a: state.pop(0))
    assert (
        stock.realize_stock_scene(renderer, None, b"first") == b"second"
        and not state
        and not frames
    )
    state[:] = [1, 2, 3, 4]
    frames[:] = [b"same"] * 3
    with pytest.raises(stock.DatovizV04Unsupported, match="unstable"):
        stock.realize_stock_scene(renderer, None, b"same")
    state[:] = [1] * 4
    frames[:] = [b"x", b"y", b"x"]
    with pytest.raises(stock.DatovizV04Unsupported, match="unstable"):
        stock.realize_stock_scene(renderer, None, b"y")


@pytest.mark.parametrize("kind", ["width", "height", "device"])
def test_stock_refuses_anisotropic_scales_before_native_writes(monkeypatch, kind):
    v = _visual(StockMarkerProfile.DISC)
    renderer, ops, _ = _fake(monkeypatch, v.style.profile)
    field = {
        "width": "canvas_to_host_scale_x",
        "height": "canvas_to_host_scale_y",
        "device": "device_scale_x",
    }[kind]
    setattr(renderer.resolved_canvas, field, 1.51)
    with pytest.raises(stock.DatovizV04Unsupported, match="isotropic"):
        stock.add_stock_marker_visual(renderer, v)
    assert not ops


@pytest.mark.parametrize(
    "operation",
    [
        "configure_view2d_axes",
        "update_view2d_axes",
        "propagate_view2d_links",
        "_reupload_retained_view2d_positions",
        "apply_retained_view2d_navigation",
        "apply_adapted_view2d_navigation_cpu_remap",
        "apply_datoviz_data_view2d",
    ],
)
def test_stock_view_mutation_refuses_before_changing_axes_or_view(operation):
    from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
    from dataclasses import replace

    renderer = object.__new__(DatovizV04ProtocolRenderer)
    renderer.view = View2D("view", "main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    renderer.stock_scene = True
    renderer._cpu_map_data_visuals_to_view = True
    renderer.view2d_axis_state = object()
    old = vars(renderer).copy()
    new = replace(renderer.view, x_range=(-1.0, 2.0))
    with pytest.raises(stock.DatovizV04Unsupported, match="stock marker"):
        getattr(renderer, operation)(new)
    assert vars(renderer) == old
    assert renderer.view is old["view"]


def test_stock_companion_triangles_and_legend_reserve_bounded_slots():
    from dataclasses import replace
    import gsp.protocol as gp
    from gsp import Scene

    markers = _visual(StockMarkerProfile.DISC)
    triangle = gp.PrimitiveVisual(
        "fill",
        gp.PrimitiveTopology.TRIANGLE_LIST,
        np.array([[0, 0], [1, 0], [1, 1]], dtype=np.float64),
        np.tile(np.array([0, 255, 0, 255], dtype=np.uint8), (3, 1)),
    )
    entry = gp.LegendEntry("sample", gp.LegendHandle(gp.LegendHandleKind.LINE, width_px=1.0))
    legend = gp.LegendGuide("key", "main", (entry,), title="Title")
    scene = Scene(
        "scene",
        (gp.Panel("main"),),
        gp.full_target_panel_layout("main"),
        visuals=(markers, triangle),
        attachments=tuple(gp.VisualAttachment(v.id, "main", "view") for v in (markers, triangle)),
        views2d=(gp.View2D("view", "main"),),
        legend_guides=(legend,),
    )
    assert stock.stock_reservations(scene, 36) == (32, {"main": 30})
    with pytest.raises(stock.DatovizV04Unsupported, match="triangle position"):
        stock.stock_reservations(scene, 35)
    with pytest.raises(stock.DatovizV04Unsupported, match="dense 2D triangles"):
        stock.stock_reservations(
            replace(
                scene, visuals=(markers, replace(triangle, indices=np.arange(3, dtype=np.uint32)))
            ),
            36,
        )
    with pytest.raises(stock.DatovizV04Unsupported, match="render pass"):
        stock.stock_reservations(
            replace(scene, legend_guides=(replace(legend, entries=(entry,) * 21),)), 36
        )
    shadow = replace(legend, frame=gp.LegendFrame(shadow_offset_px=2))
    assert stock.stock_reservations(replace(scene, legend_guides=(shadow,)), 36) == (
        34,
        {"main": 32},
    )
    text = gp.TextVisual("note", ("test",), np.array([[0.5, 0.5]]), gp.CoordinateSpace.AXES)
    labeled = replace(
        scene,
        visuals=(*scene.visuals, text),
        attachments=(
            *scene.attachments,
            gp.VisualAttachment(text.id, "main", "view", clip_scope=gp.ClipScope.PANEL),
        ),
    )
    assert stock.stock_reservations(labeled, None) == (35, {"main": 33})
    data = replace(text, coordinate_space=gp.CoordinateSpace.DATA)
    assert stock.stock_reservations(replace(labeled, visuals=(*scene.visuals, data)), None) == (
        35,
        {"main": 33},
    )
    with pytest.raises(stock.DatovizV04Unsupported, match="short plain axes"):
        stock.stock_reservations(
            replace(labeled, visuals=(*scene.visuals, replace(text, texts=("x" * 129,)))), None
        )
