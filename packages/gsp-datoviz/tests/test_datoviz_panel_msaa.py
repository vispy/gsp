"""GSP-SCENE-060: Datoviz lowers the panel MSAA hint onto SOURCE-pass panel MSAA."""

from __future__ import annotations

import ctypes
import io
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    PANEL_MSAA_ADAPTATION,
    PANEL_MSAA_CAPABILITY,
    CanvasSize,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PrimitiveTopology,
    PrimitiveVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_datoviz._panel_msaa import (
    panel_msaa_ready,
    panel_msaa_unavailable_reason,
    plan_panel_msaa,
    realize_panel_msaa,
    view3d_msaa_pass_problem,
)
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


class _Desc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("enabled", ctypes.c_bool),
        ("sample_count", ctypes.c_uint32),
        ("alpha_to_coverage", ctypes.c_bool),
    ]


class _Caps(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("max_color_sample_count", ctypes.c_uint32)]


_LIVE = object()  # dvz_view_capabilities behaves like the real query (the default)


def _fake_dvz(
    *,
    scopes=3,
    rc=0,
    order=1,
    struct_size=None,
    with_scopes=True,
    view_samples=8,
    view_query=_LIVE,
):
    """Fake binding; ``view_samples`` maps a view handle (or None: any view) to its limit."""
    calls = []
    queried = []

    def desc():
        # Mirrors dvz_msaa_desc(): 4 samples and alpha-to-coverage ON by default.
        value = _Desc()
        value.struct_size = ctypes.sizeof(_Desc) if struct_size is None else struct_size
        value.enabled, value.sample_count, value.alpha_to_coverage = True, 4, True
        return value

    def set_msaa(panel, pointer):
        value = ctypes.cast(pointer, ctypes.POINTER(_Desc)).contents
        calls.append((panel, value.enabled, value.sample_count, value.alpha_to_coverage))
        return rc

    fields = dict(
        DVZ_PANEL_PAINT_ORDER_SOURCE=1,
        DVZ_MSAA_SCOPE_OPAQUE=1,
        DVZ_MSAA_SCOPE_SOURCE_PAINT=2,
        dvz_panel_set_paint_order=lambda panel, value: 0,
        dvz_panel_paint_order=lambda panel: order,
        dvz_msaa_desc=desc,
        dvz_panel_set_msaa=set_msaa,
    )
    if with_scopes:
        fields["dvz_msaa_supported_scopes"] = lambda: scopes

    def view_capabilities(view, pointer):
        queried.append(view)
        if view_query is not _LIVE:
            if isinstance(view_query, Exception):
                raise view_query
            return view_query  # e.g. False: Datoviz filled in defaults only
        limits = view_samples if isinstance(view_samples, dict) else {None: view_samples}
        out = pointer._obj  # ctypes.byref(snapshot)
        out.max_color_sample_count = limits.get(view, limits.get(None, 16))
        return True

    if view_query is not None:
        fields["dvz_view_capabilities"] = view_capabilities
    fields["dvz_capability_snapshot"] = lambda: _Caps(ctypes.sizeof(_Caps), 16)
    dvz = SimpleNamespace(**fields)
    dvz.queried = queried
    return dvz, calls


def _apply(dvz, samples=4, *, has_view3d=False, raw_fields=None):
    return plan_panel_msaa(
        dvz,
        "native-panel",
        panel_id="panel:main",
        samples=samples,
        has_view3d=has_view3d,
        raw_fields=raw_fields,
    )


def _renderer(dvz, planned=("panel:main",)):
    """The renderer fields realize_panel_msaa reads, after the build planned ``planned``."""
    return SimpleNamespace(
        dvz=dvz,
        panel_msaa_planned={panel_id: "native-panel" for panel_id in planned},
        panel_msaa_samples={},
        panel_msaa_effective={},
        panel_msaa_declined=False,
        panel_msaa_diagnostics=[],
    )


def test_source_scope_runtime_gets_four_samples_without_alpha_to_coverage():
    dvz, calls = _fake_dvz()
    assert panel_msaa_ready(dvz)
    assert _apply(dvz) is None
    assert calls == []  # The build plans only; the view decides.
    renderer = _renderer(dvz)
    realize_panel_msaa(renderer, "view:off", "offscreen")
    assert dvz.queried == ["view:off"]
    assert calls == [("native-panel", True, 4, False)]
    assert renderer.panel_msaa_samples == {"panel:main": 4}
    assert renderer.panel_msaa_effective == {"offscreen": {"panel:main": 4}}
    assert renderer.panel_msaa_diagnostics == []


def test_default_hint_makes_no_native_call():
    dvz, calls = _fake_dvz()
    assert _apply(dvz, samples=1) is None
    renderer = _renderer(dvz, planned=())
    realize_panel_msaa(renderer, "view:off", "offscreen")
    assert calls == [] and dvz.queried == []
    assert renderer.panel_msaa_effective == {}


@pytest.mark.parametrize("view_samples", [1, 2])
def test_view_below_four_samples_gets_no_request_and_an_adaptation(view_samples):
    """The static snapshot says 16; the view's device says otherwise and wins."""
    dvz, calls = _fake_dvz(view_samples=view_samples)
    assert panel_msaa_ready(dvz, {"max_color_sample_count": 16})
    assert _apply(dvz, raw_fields={"max_color_sample_count": 16}) is None
    renderer = _renderer(dvz)
    realize_panel_msaa(renderer, "view:off", "offscreen")
    assert calls == []
    assert renderer.panel_msaa_samples == {}
    assert renderer.panel_msaa_effective == {"offscreen": {"panel:main": 1}}
    (item,) = renderer.panel_msaa_diagnostics
    assert item.startswith(f"{PANEL_MSAA_ADAPTATION}: panel 'panel:main' requested 4 samples")
    assert f"offscreen view view_max_color_sample_count={view_samples}" in item
    # The first view decided: a later view is not asked and no request follows.
    realize_panel_msaa(renderer, "view:live", "live")
    assert calls == [] and dvz.queried == ["view:off"]
    assert renderer.panel_msaa_effective["live"] == {"panel:main": 1}


@pytest.mark.parametrize(
    ("view_query", "reason"),
    [
        (False, "view_capabilities_unavailable"),
        (RuntimeError("boom"), "dvz_view_capabilities_failed"),
        (None, "dvz_view_capabilities_missing"),
    ],
)
def test_unknown_view_limits_are_not_read_as_support(view_query, reason):
    dvz, calls = _fake_dvz(view_query=view_query)
    renderer = _renderer(dvz)
    realize_panel_msaa(renderer, "view:off", "offscreen")
    assert calls == [] and renderer.panel_msaa_samples == {}
    assert renderer.panel_msaa_effective == {"offscreen": {"panel:main": 1}}
    (item,) = renderer.panel_msaa_diagnostics
    assert item.startswith(PANEL_MSAA_ADAPTATION) and f"offscreen view {reason}" in item


def test_unknown_sample_count_field_is_not_read_as_support():
    dvz, calls = _fake_dvz()
    dvz.dvz_capability_snapshot = lambda: SimpleNamespace()  # no max_color_sample_count
    dvz.dvz_view_capabilities = lambda view, out: True
    renderer = _renderer(dvz)
    realize_panel_msaa(renderer, "view:off", "offscreen")
    assert calls == []
    assert "view_max_color_sample_count_unknown" in renderer.panel_msaa_diagnostics[0]


def test_later_weaker_view_is_recorded_single_sample():
    """Offscreen allows 4, the live view only 2: Datoviz falls back there, and GSP says so."""
    dvz, calls = _fake_dvz(view_samples={"view:off": 8, "view:live": 2})
    renderer = _renderer(dvz)
    realize_panel_msaa(renderer, "view:off", "offscreen")
    realize_panel_msaa(renderer, "view:live", "live")
    assert calls == [("native-panel", True, 4, False)]  # One request, made for offscreen.
    assert renderer.panel_msaa_effective == {
        "offscreen": {"panel:main": 4},
        "live": {"panel:main": 1},
    }
    (item,) = renderer.panel_msaa_diagnostics
    assert "live view view_max_color_sample_count=2" in item


def test_realize_ignores_renderers_without_panel_msaa_state():
    realize_panel_msaa(SimpleNamespace(), "view", "offscreen")


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        # C30-style runtime: the setter exists but MSAA covers only the opaque pass.
        (dict(scopes=1), "source_paint_scope_missing(scopes=1)"),
        # b103-style runtime: setter but no scope query; the symbol alone proves nothing.
        (dict(with_scopes=False), "dvz_msaa_supported_scopes_missing"),
        (dict(struct_size=12), "dvz_msaa_desc_struct_size=12!=20"),
    ],
)
def test_older_runtimes_report_a_quality_adaptation(kwargs, reason):
    dvz, calls = _fake_dvz(**kwargs)
    assert panel_msaa_unavailable_reason(dvz) == reason
    assert panel_msaa_ready(dvz) == (kwargs.get("scopes") == 1)
    adaptation = _apply(dvz)
    assert adaptation is not None
    assert adaptation.startswith(f"{PANEL_MSAA_ADAPTATION}: panel 'panel:main'")
    assert reason in adaptation
    assert calls == []


def test_no_paint_order_api_means_no_capability():
    assert panel_msaa_unavailable_reason(None) == "datoviz_not_importable"
    assert panel_msaa_unavailable_reason(SimpleNamespace()) == "panel_paint_order_missing"


def test_device_sample_limit_is_respected():
    dvz, _ = _fake_dvz()
    assert panel_msaa_unavailable_reason(dvz, {"max_color_sample_count": 1}) == (
        "max_color_sample_count=1"
    )
    assert panel_msaa_ready(dvz, {"max_color_sample_count": 8})


def test_view3d_uses_opaque_scope_without_requiring_source_paint_order():
    dvz, calls = _fake_dvz(scopes=1, order=0)
    assert _apply(dvz, has_view3d=True) is None
    renderer = _renderer(dvz)
    realize_panel_msaa(renderer, "view:off", "offscreen")
    assert calls == [("native-panel", True, 4, False)]
    assert renderer.panel_msaa_effective == {"offscreen": {"panel:main": 4}}
    assert "source_paint_scope_missing" in _apply(dvz)
    source_only, _ = _fake_dvz(scopes=2)
    assert "opaque_scope_missing" in _apply(source_only, has_view3d=True)


def test_2d_phased_panels_are_left_single_sample():
    dvz, calls = _fake_dvz(order=0)
    assert "not in SOURCE paint order" in _apply(dvz)
    assert calls == []


def test_declined_panel_records_single_sample_for_each_view_without_query():
    dvz, calls = _fake_dvz()
    renderer = _renderer(dvz, planned=())
    renderer.panel_msaa_fallback = {"panel:main"}
    for label in ("offscreen", "live"):
        realize_panel_msaa(renderer, "view:" + label, label)
    assert calls == dvz.queried == []
    assert renderer.panel_msaa_effective == {
        "offscreen": {"panel:main": 1},
        "live": {"panel:main": 1},
    }


@pytest.mark.parametrize("alpha", [255, 128])
def test_view3d_authored_opacity_check_is_panel_scoped(alpha):
    fill = _fill("visual:triangle", [[[0, 0], [1, 0], [0, 1]]], (30, 90, 200, alpha))
    scene = _scene([fill], 4)
    assert (view3d_msaa_pass_problem(scene, "panel:main") is None) == (alpha == 255)
    assert view3d_msaa_pass_problem(scene, "another-panel") is None


def test_native_errors_are_not_ignored():
    dvz, _ = _fake_dvz(rc=1)
    assert _apply(dvz) is None
    with pytest.raises(DatovizV04Unsupported, match="panel MSAA setup failed"):
        realize_panel_msaa(_renderer(dvz), "view:off", "offscreen")


def test_capability_follows_the_runtime_scopes(monkeypatch):

    datoviz = pytest.importorskip("datoviz")
    raw = datoviz.dvz_capability_snapshot()
    caps = gsp_capability_snapshot_from_datoviz(raw, dvz=datoviz)
    raw_fields = caps.metadata.get("datoviz_raw_capabilities")
    assert caps.supports_extension(PANEL_MSAA_CAPABILITY) == panel_msaa_ready(datoviz, raw_fields)
    if not callable(getattr(datoviz, "dvz_msaa_supported_scopes", None)):
        return
    # Opaque-only support advertises the hint for 3D; 2D still needs SOURCE scope.
    monkeypatch.setattr(datoviz, "dvz_msaa_supported_scopes", lambda: 1)
    caps = gsp_capability_snapshot_from_datoviz(raw, dvz=datoviz)
    assert caps.supports_extension(PANEL_MSAA_CAPABILITY)
    assert "source_paint_scope_missing" in panel_msaa_unavailable_reason(datoviz)
    assert panel_msaa_unavailable_reason(datoviz, has_view3d=True) is None
    monkeypatch.setattr(datoviz, "dvz_msaa_supported_scopes", lambda: 0)
    caps = gsp_capability_snapshot_from_datoviz(raw, dvz=datoviz)
    assert not caps.supports_extension(PANEL_MSAA_CAPABILITY)


# --- Native proofs (GPU lease) ---------------------------------------------------------

W, H = 240, 160
WHITE = (255, 255, 255, 255)


def _triangles(polygons) -> np.ndarray:
    """Fan-triangulate convex polygons (shared internal edges, as the import does)."""
    out = []
    for poly in polygons:
        poly = np.asarray(poly, dtype=np.float64)
        for i in range(1, len(poly) - 1):
            out += [poly[0], poly[i], poly[i + 1]]
    return np.asarray(out, dtype=np.float64)


def _fill(visual_id: str, polygons, rgba) -> PrimitiveVisual:
    positions = _triangles(polygons)
    colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(positions), 1))
    return PrimitiveVisual(visual_id, PrimitiveTopology.TRIANGLE_LIST, positions, colors)


def _scene(visuals, samples: int | None) -> Scene:
    panel = Panel("panel:main") if samples is None else Panel("panel:main", msaa_samples=samples)
    view = View2D("view:main", "panel:main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    return Scene(
        "scene:msaa",
        (panel,),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=tuple(visuals),
        views2d=(view,),
        attachments=tuple(VisualAttachment(v.id, "panel:main", view.id) for v in visuals),
        canvas_size=CanvasSize.pixel_exact(W, H),
    )


_REAL_VIEW_CAPABILITIES = None


def _render(visuals, samples: int | None, *, effective=None):
    """Return (rgba, diagnostics, requested samples, frame-plan attachment evidence).

    ``effective``, when a dict, receives the renderer's realized per-view sample counts.
    """
    from PIL import Image
    import datoviz
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(_scene(visuals, samples))
        png = renderer.capture_png_bytes()
        evidence = _frame_plan_samples(datoviz, renderer)
        diagnostics = session.diagnostics
        requested = dict(renderer.panel_msaa_samples)
        if effective is not None:
            effective.update(renderer.panel_msaa_effective)
    rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(float)
    assert rgba.shape[:2] == (H, W)
    return rgba, diagnostics, requested, evidence


def _frame_plan_samples(dvz, renderer) -> dict[str, list]:
    """Read colour-attachment and pipeline sample counts from the emitted frame plan.

    Always uses the unpatched view query, so a test that fakes the device limit for GSP
    still sees the real frame plan.
    """
    query = _REAL_VIEW_CAPABILITIES or dvz.dvz_view_capabilities
    caps = dvz.dvz_capability_snapshot()
    assert query(renderer.offscreen_view, ctypes.byref(caps))
    report = dvz.DvzDiagnosticReport()
    dvz.dvz_diagnostic_report_init(ctypes.byref(report))
    artifact = dvz.dvz_figure_emit_frame(
        renderer.figure, ctypes.byref(caps), ctypes.byref(report), None
    )
    assert artifact, [bytes(report.messages[i]).split(b"\0")[0] for i in range(report.count)]
    try:
        raw = dvz.dvz_scene_frame_artifact_json(artifact, b"gsp-msaa")
        text = raw if isinstance(raw, (str, bytes)) else ctypes.cast(raw, ctypes.c_char_p).value
        commands = json.loads(text)["commands"]
    finally:
        dvz.dvz_scene_frame_artifact_destroy(artifact)
    return {
        "texture_samples": sorted(
            {c["sample_count"] for c in commands if c.get("cmd") == "CreateTexture"}
        ),
        "pipelines": sorted(
            {
                (c["multisample"]["sample_count"], c["multisample"]["alpha_to_coverage_enabled"])
                for c in commands
                if c.get("cmd") == "CreateRenderPipeline" and "multisample" in c
            }
        ),
        "device_max_color_sample_count": int(caps.max_color_sample_count),
    }


def _agg(patches) -> np.ndarray:
    """Matplotlib Agg oracle: antialiased polygons, same pixel grid, no decorations."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon

    figure = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_axis_off()
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    for polygon, rgba in patches:
        axes.add_patch(
            Polygon(
                polygon,
                closed=True,
                facecolor=np.asarray(rgba, float) / 255.0,
                edgecolor="none",
                linewidth=0.0,
                antialiased=True,
            )
        )
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).astype(float)


def _interior(agg: np.ndarray, radius: int = 2) -> np.ndarray:
    """Pixels whose (2r+1)^2 Agg neighbourhood is one colour (away from every edge)."""
    rgb = agg[..., :3]
    same = np.ones(rgb.shape[:2], dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            same &= np.all(shifted == rgb, axis=-1)
    same[:radius] = same[-radius:] = False
    same[:, :radius] = same[:, -radius:] = False
    return same


def _fractional(rgba: np.ndarray, colours) -> int:
    """Count pixels that match none of the flat colours (fractional edge coverage)."""
    rgb = rgba[..., :3]
    flat = np.zeros(rgb.shape[:2], dtype=bool)
    for colour in colours:
        flat |= np.all(np.abs(rgb - np.asarray(colour[:3], float)) <= 2.0, axis=-1)
    return int((~flat).sum())


def _edge_error(rgba: np.ndarray, agg: np.ndarray) -> float:
    edge = ~_interior(agg, 1)
    return float(np.abs(rgba[..., :3] - agg[..., :3])[edge].mean())


def _ellipse(cx, cy, rx, ry, angle, n=96):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    x, y = rx * np.cos(t), ry * np.sin(t)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def _wedges(cx=0.5, cy=0.5, r=0.42, count=5, n=120):
    """Pie wedges in data units (the panel is wider than tall, as in an imported pie)."""
    bounds = np.linspace(0.0, 2.0 * np.pi, count + 1) + 0.3
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = np.linspace(a, b, max(3, int(n * (b - a) / (2 * np.pi))))
        out.append(np.vstack([[cx, cy], np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)]))
    return out


def _require_native():
    import datoviz

    if panel_msaa_unavailable_reason(datoviz) is not None:
        pytest.skip("Datoviz runtime does not report SOURCE-paint MSAA")


@native
@pytest.mark.parametrize(("alpha", "view_limit"), [(255, None), (128, None), (255, 2)])
def test_view3d_mesh_frame_samples_match_reported_effective_count(alpha, view_limit, monkeypatch):
    from dataclasses import replace
    import datoviz
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp.protocol import (
        Camera3D,
        CoordinateSpace,
        MeshVisual,
        OrthographicProjection3D,
        View3D,
        QueryStatus,
        View3DMeshTrianglePickRequest,
    )
    from gsp_datoviz.session import DatovizSession

    if view_limit is not None:
        _patch_view_query(monkeypatch, _limit_to(view_limit))
    visual = MeshVisual(
        "visual:triangle",
        np.asarray([[-0.8, -0.6, 0], [0.7, -0.4, 0], [0.1, 0.8, 0]], dtype=np.float32),
        np.asarray([[0, 1, 2]], dtype=np.uint32),
        CoordinateSpace.DATA,
        color=np.asarray([30, 90, 200, alpha], dtype=np.uint8),
    )
    view = View3D(
        "view:main",
        "panel:main",
        Camera3D(eye=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0)),
        OrthographicProjection3D(xlim=(-1, 1), ylim=(-1, 1), near_far=(0.1, 10)),
    )
    scene = replace(
        _scene([], 4),
        visuals=(visual,),
        views2d=(),
        views3d=(view,),
        attachments=(VisualAttachment(visual.id, "panel:main", view.id),),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        png = renderer.capture_png_bytes()
        image = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        assert np.any(image[..., 2] > image[..., 0] + 30)
        frame = _frame_plan_samples(datoviz, renderer)
        expected = 4 if alpha == 255 and view_limit is None else 1
        assert renderer.panel_msaa_effective == {"offscreen": {"panel:main": expected}}
        assert (4 in frame["texture_samples"]) == (expected == 4)
        assert any(n == expected for n, _ in frame["pipelines"])
        assert not any(a2c for _, a2c in frame["pipelines"])
        adaptations = [d for d in session.diagnostics if d.startswith(PANEL_MSAA_ADAPTATION)]
        assert bool(adaptations) == (expected == 1)
        if alpha == 255:
            request = View3DMeshTrianglePickRequest(view.id, (W / 2, H / 2), panel_id=view.panel_id)
            picked = session.pick_mesh(request)
            assert picked.status is QueryStatus.HIT
            assert picked.visual_id == visual.id
            assert picked.extension_payload.primitive_index == 0


@native
def test_attachments_are_multisampled_only_when_requested():
    _require_native()
    fill = _fill("visual:ellipse", [_ellipse(0.5, 0.5, 0.35, 0.3, 0.4)], (30, 90, 200, 255))
    _, diag1, req1, ev1 = _render([fill], 1)
    eff4: dict = {}
    _, diag4, req4, ev4 = _render([fill], 4, effective=eff4)
    assert ev4["device_max_color_sample_count"] >= 4
    assert eff4 == {"offscreen": {"panel:main": 4}}
    assert 4 not in ev1["texture_samples"] and all(s == 1 for s, _ in ev1["pipelines"])
    assert 4 in ev4["texture_samples"]
    assert (4, False) in ev4["pipelines"]  # SOURCE pass: 4 samples, alpha-to-coverage off
    assert not any(a2c for _, a2c in ev4["pipelines"])
    assert req1 == {} and req4 == {"panel:main": 4}
    assert not any(PANEL_MSAA_ADAPTATION in item for item in (*diag1, *diag4))


@native
def test_pie_wedges_get_fractional_edges_and_no_internal_seams():
    _require_native()
    colours = [(31, 119, 180, 255), (255, 127, 14, 255), (44, 160, 44, 255), (214, 39, 40, 255)]
    wedges = _wedges(count=5)
    multi = [_fill(f"visual:w{i}", [w], colours[i % 4]) for i, w in enumerate(wedges)]
    agg = _agg([(w, colours[i % 4]) for i, w in enumerate(wedges)])
    one, _, _, _ = _render(multi, 1)
    four, _, _, _ = _render(multi, 4)
    # Same geometry: single-sample edges are flat, 4x edges carry fractional coverage.
    assert _fractional(one, [*colours, WHITE]) <= 4
    assert _fractional(four, [*colours, WHITE]) > 150
    assert _edge_error(four, agg) < 0.7 * _edge_error(one, agg)
    interior = _interior(agg)
    assert np.abs(four[..., :3] - agg[..., :3])[interior].max() <= 2.0
    # One colour, translucent: shared wedge edges inside the disc must not show at all
    # (each sample is covered by exactly one wedge, so no background bleed, no double blend).
    for rgba in ((31, 119, 180, 255), (31, 119, 180, 128)):
        same = [_fill(f"visual:s{i}", [w], rgba) for i, w in enumerate(wedges)]
        disc = np.vstack([w[1:] for w in wedges])
        oracle = _agg([(disc, rgba)])
        image, _, _, _ = _render(same, 4)
        assert np.abs(image[..., :3] - oracle[..., :3])[_interior(oracle)].max() <= 2.0


@native
def test_overlapping_translucent_ellipses_match_agg_inside():
    _require_native()
    a = (_ellipse(0.42, 0.5, 0.3, 0.18, 0.5), (200, 60, 60, 110))
    b = (_ellipse(0.58, 0.48, 0.28, 0.2, -0.7), (40, 90, 210, 140))
    agg = _agg([a, b])
    visuals = [_fill("visual:a", [a[0]], a[1]), _fill("visual:b", [b[0]], b[1])]
    one, _, _, _ = _render(visuals, 1)
    four, _, _, _ = _render(visuals, 4)
    interior = _interior(agg)
    assert np.abs(four[..., :3] - agg[..., :3])[interior].max() <= 2.0
    assert np.abs(one[..., :3] - agg[..., :3])[interior].max() <= 2.0
    assert _edge_error(four, agg) < 0.7 * _edge_error(one, agg)


@native
def test_translucent_fill_between_matches_agg_inside():
    _require_native()
    x = np.linspace(0.05, 0.95, 60)
    lower = 0.3 + 0.15 * np.sin(6.0 * x)
    upper = 0.65 + 0.1 * np.cos(5.0 * x)
    quads = [
        np.asarray(
            [[x[i], lower[i]], [x[i + 1], lower[i + 1]], [x[i + 1], upper[i + 1]], [x[i], upper[i]]]
        )
        for i in range(len(x) - 1)
    ]
    rgba = (44, 160, 44, 77)
    band = np.vstack([np.stack([x, lower], 1), np.stack([x[::-1], upper[::-1]], 1)])
    agg = _agg([(band, rgba)])
    four, _, _, _ = _render([_fill("visual:band", quads, rgba)], 4)
    # Internal quad diagonals and shared edges are interior in Agg: no seam may show there.
    assert np.abs(four[..., :3] - agg[..., :3])[_interior(agg)].max() <= 2.0
    assert _fractional(four, [_over(rgba, WHITE), WHITE]) > 100


def _over(src, dst):
    a = src[3] / 255.0
    return tuple(a * np.asarray(src[:3], float) + (1.0 - a) * np.asarray(dst[:3], float))


@native
def test_two_translucent_bars_in_both_orders_match_agg():
    _require_native()
    left = (
        np.asarray([[0.103, 0.157], [0.611, 0.157], [0.611, 0.773], [0.103, 0.773]]),
        (31, 119, 180, 128),
    )
    right = (
        np.asarray([[0.387, 0.249], [0.893, 0.249], [0.893, 0.861], [0.387, 0.861]]),
        (255, 127, 14, 153),
    )
    for order in ((left, right), (right, left)):
        agg = _agg(list(order))
        visuals = [_fill(f"visual:{i}", [poly], rgba) for i, (poly, rgba) in enumerate(order)]
        four, _, _, _ = _render(visuals, 4)
        interior = _interior(agg)
        assert np.abs(four[..., :3] - agg[..., :3])[interior].max() <= 2.0
    # The orders differ in the overlap, so the check above is order-sensitive.
    assert not np.array_equal(_agg([left, right]), _agg([right, left]))


@native
def test_unset_and_one_sample_render_identically():
    _require_native()
    visuals = [
        _fill("visual:a", [_ellipse(0.4, 0.5, 0.3, 0.25, 0.3)], (31, 119, 180, 255)),
        _fill("visual:b", _wedges(0.62, 0.45, 0.3, 3), (255, 127, 14, 255)),
    ]
    unset, _, req_unset, ev_unset = _render(visuals, None)
    one, _, req_one, ev_one = _render(visuals, 1)
    assert np.array_equal(unset, one)
    assert req_unset == req_one == {}
    assert ev_unset["texture_samples"] == ev_one["texture_samples"] == [1]


@native
def test_opaque_only_scope_runtime_keeps_single_sample_and_reports_it(monkeypatch):
    """Negative control: a runtime whose MSAA misses the SOURCE pass is not asked for it."""
    _require_native()
    import datoviz

    fill = _fill("visual:ellipse", [_ellipse(0.5, 0.5, 0.35, 0.3, 0.4)], (30, 90, 200, 255))
    baseline, _, _, _ = _render([fill], 1)
    monkeypatch.setattr(datoviz, "dvz_msaa_supported_scopes", lambda: 1)
    image, diagnostics, requested, evidence = _render([fill], 4)
    assert requested == {}
    assert 4 not in evidence["texture_samples"]
    assert np.array_equal(image, baseline)
    assert any(
        item.startswith(PANEL_MSAA_ADAPTATION) and "source_paint_scope_missing(scopes=1)" in item
        for item in diagnostics
    )


def _patch_view_query(monkeypatch, fake):
    """Replace datoviz.dvz_view_capabilities for GSP; _frame_plan_samples keeps the real one."""
    import datoviz

    real = datoviz.dvz_view_capabilities
    monkeypatch.setattr(sys.modules[__name__], "_REAL_VIEW_CAPABILITIES", real)
    monkeypatch.setattr(datoviz, "dvz_view_capabilities", lambda view, out: fake(real, view, out))


def _limit_to(count):
    def fake(real, view, out):
        live = real(view, out)
        out._obj.max_color_sample_count = count  # out is ctypes.byref(snapshot)
        return live

    return fake


@native
@pytest.mark.parametrize(
    ("fake", "reason"),
    [
        (_limit_to(2), "offscreen view view_max_color_sample_count=2"),
        (_limit_to(1), "offscreen view view_max_color_sample_count=1"),
        (lambda real, view, out: False, "offscreen view view_capabilities_unavailable"),
    ],
)
def test_view_device_limit_below_four_keeps_single_sample(monkeypatch, fake, reason):
    """Static caps say 16; a view reporting fewer samples (or nothing) is not asked for 4."""
    _require_native()
    fill = _fill("visual:ellipse", [_ellipse(0.5, 0.5, 0.35, 0.3, 0.4)], (30, 90, 200, 255))
    baseline, _, _, _ = _render([fill], 1)
    _patch_view_query(monkeypatch, fake)
    effective: dict = {}
    image, diagnostics, requested, evidence = _render([fill], 4, effective=effective)
    assert requested == {}
    assert effective == {"offscreen": {"panel:main": 1}}
    assert evidence["device_max_color_sample_count"] >= 4  # the real device could
    assert 4 not in evidence["texture_samples"]
    assert all(s == 1 for s, _ in evidence["pipelines"])
    assert np.array_equal(image, baseline)
    assert any(item.startswith(PANEL_MSAA_ADAPTATION) and reason in item for item in diagnostics)


def test_full_alpha_additive_points_still_require_the_blended_pass():
    scene = SimpleNamespace(
        visuals=[SimpleNamespace(id="visual:glow", blend="additive")],
        attachments=[SimpleNamespace(visual_id="visual:glow", panel_id="panel:main")],
    )
    assert "additive" in view3d_msaa_pass_problem(scene, "panel:main")
    assert view3d_msaa_pass_problem(scene, "other") is None
