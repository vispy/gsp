"""GPU-free scene-call export through the Datoviz recorder (``output.scene_calls.v1``).

Runtime-independent tests (lazy import, negotiation, preflight refusals, limits) always run.
Recording tests need a Datoviz build whose ``datoviz.scene_calls`` schema GSP has reviewed and
are skipped otherwise. They decode packets with the generated wire metadata, re-encode them in C
and apply them to a fresh native scene; no app, view, canvas or GPU device is created.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import struct
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from conformance.p038_support import single_panel_scene
from gsp import Scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    FontRole,
    LegendEntry,
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    MarkerShape,
    MarkerVisual,
    Panel,
    PanelTextGuide,
    PanelTextRole,
    PathVisual,
    PixelVisual,
    PointVisual,
    SegmentVisual,
    TextVisual,
    View2D,
    full_target_panel_layout,
)
from gsp.protocol.dashes import StrokeDash

from gsp_datoviz import scene_calls as export
from gsp_datoviz.scene_calls import SceneCallsCode

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def scene_calls_runtime() -> None:
    """Skip unless the selected Datoviz has a reviewed ``datoviz.scene_calls`` (checked lazily)."""
    status = export.scene_calls_status()
    if not status.available:
        pytest.skip(f"Datoviz build without reviewed scene calls ({status.code})")


needs_runtime = pytest.mark.usefixtures("scene_calls_runtime")

RED = (0.84, 0.15, 0.16, 1.0)
BLUE = (0.12, 0.47, 0.71, 1.0)


# -------------------------------------------------------------------------------------------------
# Scenes
# -------------------------------------------------------------------------------------------------


def _view() -> View2D:
    return View2D("view:sc", "panel:main", x_range=(0.0, 10.0), y_range=(-1.5, 1.5))


def _scene(*visuals: Any, **fields: Any) -> Scene:
    view = _view()
    fields.setdefault("canvas_size", CanvasSize.pixel_exact(320, 240))
    return single_panel_scene(id="scene:sc", view2d=view, visuals=visuals, **fields)


def _points() -> PointVisual:
    pos = np.array([[1.25, 0.5], [3.0, -0.75], [9.5, 1.0]], np.float32)
    rgba = np.array([[200, 10, 20, 255], [0, 128, 0, 255], [1, 2, 3, 4]], np.uint8)
    return PointVisual("visual:points", pos, rgba, 8.0, coordinate_space=CoordinateSpace.DATA)


def _rgba(color: tuple[float, ...], n: int = 1) -> np.ndarray:
    return np.repeat(np.asarray([[round(v * 255) for v in color]], np.uint8), n, axis=0)


@pytest.mark.parametrize("native_math_qualified", [False, True])
@pytest.mark.parametrize(
    "kind",
    [
        "text_visual",
        "axis_label",
        "panel_text",
        "figure_title",
        "colorbar_label",
        "legend_title",
        "legend_entry",
    ],
)
def test_mathtext_is_outside_stage_one_before_loading_native(
    monkeypatch, kind: str, native_math_qualified: bool
) -> None:
    from conformance.text_markup_support import math_scene
    from gsp.protocol import TextMarkup, scene_markup_items
    from gsp_datoviz import _text_markup

    scene = math_scene(TextMarkup.PLAIN)
    scene = replace(scene, canvas_size=CanvasSize.pixel_exact(800, 600))
    math = TextMarkup.MATHTEXT
    if kind == "text_visual":
        scene = replace(
            scene,
            visuals=(
                *scene.visuals[:2],
                replace(scene.visuals[2], markup=math),
                *scene.visuals[3:],
            ),
        )
    elif kind == "axis_label":
        scene = replace(scene, axis_guides=(replace(scene.axis_guides[0], label_markup=math),))
    elif kind == "panel_text":
        scene = replace(
            scene, panel_text_guides=(replace(scene.panel_text_guides[0], markup=math),)
        )
    elif kind == "figure_title":
        scene = replace(
            scene, figure_title_guides=(replace(scene.figure_title_guides[0], markup=math),)
        )
    elif kind == "colorbar_label":
        scene = replace(
            scene, colorbar_guides=(replace(scene.colorbar_guides[0], label_markup=math),)
        )
    elif kind == "legend_title":
        scene = replace(scene, legend_guides=(replace(scene.legend_guides[0], title_markup=math),))
    else:
        legend = scene.legend_guides[0]
        scene = replace(
            scene,
            legend_guides=(replace(legend, entries=(replace(legend.entries[0], markup=math),)),),
        )
    if kind != "colorbar_label":
        scene = replace(scene, colorbar_guides=())
    (item,) = tuple(scene_markup_items(scene))
    assert item.kind == kind
    monkeypatch.setattr(_text_markup, "NATIVE_MATHTEXT_QUALIFIED", native_math_qualified)

    def no_native(_dvz):
        pytest.fail("out-of-scope formula must be refused before loading the native runtime")

    monkeypatch.setattr(export, "_load_scene_calls", no_native)
    with pytest.raises(export.SceneCallsExportUnsupported) as error:
        export.export_scene_calls(scene)
    assert error.value.code is SceneCallsCode.UNSUPPORTED_SCENE_FEATURE
    assert "MATHTEXT" in error.value.detail and item.owner_id in error.value.detail


def test_plain_dollar_text_is_not_refused_as_browser_math(monkeypatch) -> None:
    from gsp.protocol import TextMarkup

    text = TextVisual(
        "text:plain-dollars",
        (r"literal $x^2$",),
        np.array([[0.5, 0.5]]),
        CoordinateSpace.NDC,
        markup=TextMarkup.PLAIN,
    )

    class ReachedNativeLoader(Exception):
        pass

    def reached_native(_dvz):
        raise ReachedNativeLoader

    monkeypatch.setattr(export, "_load_scene_calls", reached_native)
    with pytest.raises(ReachedNativeLoader):
        export.export_scene_calls(_scene(text))


def _full_scene(labels: tuple[str, ...] = ("peak", "trough")) -> Scene:
    """Title, axes with labels, points, markers, segments, paths, text and a legend."""
    view = _view()
    x = np.linspace(0.0, 10.0, 32)
    sine = PathVisual(
        "visual:sin",
        np.stack([x, np.sin(x)], axis=1).astype(np.float32),
        (len(x),),
        _rgba(RED),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    px = np.linspace(0.5, 9.5, 4)
    markers = MarkerVisual(
        "visual:markers",
        np.stack([px, 1.2 + 0 * px], axis=1).astype(np.float32),
        MarkerShape.DISC,
        _rgba(BLUE, len(px)),
        12.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    segments = SegmentVisual(
        "visual:segments",
        np.array([[1.0, -0.9], [4.0, -0.9]], np.float32),
        np.array([[1.6, -0.6], [4.6, -0.6]], np.float32),
        _rgba(RED, 2),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    text = TextVisual(
        "visual:text",
        labels,
        np.asarray([[1.6 + i, 1.0 - i] for i in range(len(labels))], np.float64),
        CoordinateSpace.DATA,
    )
    legend = LegendGuide(
        "guide:legend",
        view.panel_id,
        (LegendEntry("sine", LegendHandle(LegendHandleKind.LINE, RED, 2.0), ("visual:sin",)),),
    )
    return single_panel_scene(
        id="scene:full",
        view2d=view,
        canvas_size=CanvasSize.pixel_exact(640, 480),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, label_text="time (s)"),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, label_text="ampl."),
        ),
        visuals=(sine, _points(), markers, segments, text),
        legend_guides=(legend,),
        panel_text_guides=(
            PanelTextGuide("guide:title", view.panel_id, PanelTextRole.TITLE, "Scene «calls»"),
        ),
    )


def _empty_scene() -> Scene:
    return Scene("scene:empty", (Panel("panel:main"),), full_target_panel_layout("panel:main"))


# -------------------------------------------------------------------------------------------------
# Independent packet decoder (generated wire metadata of the Datoviz build under test)
# -------------------------------------------------------------------------------------------------

NULL = 0xFFFFFFFFFFFFFFFF


def _scalar(desc: tuple[Any, ...], slot: int) -> Any:
    kind = desc[0]
    if kind == "f32":
        assert slot >> 32 == 0
        return struct.unpack("<f", struct.pack("<I", slot))[0]
    if kind == "f64":
        return struct.unpack("<d", struct.pack("<Q", slot))[0]
    if kind == "i":
        return struct.unpack("<q", struct.pack("<Q", slot))[0]
    return slot


def _span(slots: Any, arena: bytes, *, string: bool) -> Any:
    offset, size = next(slots), next(slots)
    if offset == NULL:
        assert size == 0
        return None
    assert offset % 8 == 0 and offset + size + (1 if string else 0) <= len(arena)
    data = arena[offset : offset + size]
    if string:
        assert arena[offset + size] == 0, "strings are NUL-terminated in the arena"
        return data.decode("utf-8")
    return data


def _struct(meta: Any, name: str, slots: Any, arena: bytes) -> dict[str, Any]:
    fields = [f for f in meta.STRUCTS[name] if f[1] != "struct_size"]
    assert next(slots) == len(fields), f"{name}: wire field count"
    out: dict[str, Any] = {}
    for f in fields:
        if f[1] == "fixed":
            out[f[0]] = [_scalar(f[3], next(slots)) for _ in range(f[2])]
        elif f[1] == "struct":
            out[f[0]] = _struct(meta, f[2], slots, arena)
        elif f[1] == "string":
            out[f[0]] = _span(slots, arena, string=True)
        elif f[1] == "object":
            out[f[0]] = next(slots)
        else:
            out[f[0]] = _scalar(f[2], next(slots))
    return out


def _decode(packet: bytes, arena: bytes) -> list[dict[str, Any]]:
    meta = importlib.import_module("datoviz._scene_calls")
    by_id = {info["id"]: (name, info) for name, info in meta.CALLS.items()}
    count = struct.unpack_from("<I", packet, 20)[0]
    pos, records = 56, []
    for _ in range(count):
        call_id, _flags, size, _r, _po, _ps = struct.unpack_from("<IIIIQQ", packet, pos)
        body = packet[pos + 32 : pos + 32 + size]
        pos += 32 + size
        if call_id == meta.SESSION_INFO_ID:
            continue
        name, info = by_id[call_id]
        slots = iter(struct.unpack(f"<{size // 8}Q", body))
        rec: dict[str, Any] = {"name": name}
        if info["class"] in ("create", "get_or_create", "bind_scene"):
            rec["id"] = next(slots)
        for index in info["wire"]:
            p = info["params"][index]
            if p[1] == "object":
                rec[p[0]] = next(slots)
            elif p[1] == "string":
                rec[p[0]] = _span(slots, arena, string=True)
            elif p[1] in ("visual_data", "array"):
                rec[p[0]] = _span(slots, arena, string=False) or b""
            elif p[1] == "struct_array":
                rec[p[0]] = [_struct(meta, p[2], slots, arena) for _ in range(rec[p[3]])]
            elif p[1] == "struct_ptr":
                rec[p[0]] = _struct(meta, p[2], slots, arena) if next(slots) else None
            elif p[1] == "struct_value":
                rec[p[0]] = _struct(meta, p[2], slots, arena)
            else:
                rec[p[0]] = _scalar(p[2], next(slots))
        assert next(slots, None) is None, f"{name}: body fully consumed"
        records.append(rec)
    assert pos == len(packet)
    return records


def _visual_data(records: list[dict[str, Any]], creator: str) -> dict[str, bytes]:
    (visual,) = [r["id"] for r in records if r["name"] == creator]
    return {
        r["attr_name"]: r["data"]
        for r in records
        if r["name"] == "dvz_visual_set_data" and r["visual"] == visual
    }


def _strings(records: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for r in records:
        for key, value in r.items():
            if isinstance(value, str) and key != "name":
                out.append(value)
            elif isinstance(value, dict):
                out.extend(v for v in value.values() if isinstance(v, str))
            elif isinstance(value, list):
                out.extend(i["string"] for i in value if isinstance(i, dict) and "string" in i)
    return out


def _replay(packet: bytes, arena: bytes) -> None:
    """Re-encode in C and apply to a fresh native scene (no app, view or canvas)."""
    from datoviz import raw
    from datoviz import scene_calls as sc

    assert sc.reencode(packet, arena) == (packet, arena)
    scene = raw.dvz_scene()
    try:
        with sc.NativeSession(scene) as session:
            session.apply(packet, arena)
            assert not session.diverged and session.error == ""
            assert session.epoch == 1
    finally:
        raw.dvz_scene_destroy(scene)


def _refusal(scene: Scene, **kwargs: Any) -> export.SceneCallsExportError:
    with pytest.raises(export.SceneCallsExportError) as info:
        export.export_scene_calls(scene, **kwargs)
    error = info.value
    error.__traceback__ = None
    return error


def _run(code: str, **env: str) -> dict[str, Any]:
    """Run ``code`` in a cold interpreter; its last stdout line is JSON."""
    full_env = {**os.environ, **env, "PYTHONDONTWRITEBYTECODE": "1"}
    paths = [str(REPO / "packages" / name / "src") for name in ("gsp-core", "gsp-datoviz")]
    full_env["PYTHONPATH"] = os.pathsep.join([*paths, str(REPO), full_env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=REPO,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


# -------------------------------------------------------------------------------------------------
# Runtime-independent
# -------------------------------------------------------------------------------------------------


def test_importing_the_leaf_does_not_import_datoviz() -> None:
    out = _run(
        """
        import json, sys
        import gsp_datoviz.scene_calls as m
        print(json.dumps({"datoviz": any(n.split(".")[0] == "datoviz" for n in sys.modules),
                          "cap": m.SCENE_CALLS_CAPABILITY}))
        """
    )
    assert out == {"datoviz": False, "cap": "output.scene_calls.v1"}


def test_non_datoviz_facades_are_unavailable_without_raising() -> None:
    for facade in (SimpleNamespace(dvz_scene=lambda: None), ModuleType("gsp_fake_datoviz")):
        status = export.scene_calls_status(facade)
        assert not status.available
        assert status.code == SceneCallsCode.API_ABSENT.value
        assert status.capability_groups == () and status.schema_digest is None
        assert status.as_dict()["limits"] is None
        assert export.scene_calls_capability_extensions(facade) == ()
    assert export.scene_calls_capability_extensions(None) == ()


def test_package_without_compatible_api_is_classified(tmp_path: Path) -> None:
    pkg = tmp_path / "gsp_probe_dvz"
    (pkg / "scene_calls").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "scene_calls" / "__init__.py").write_text("MAGIC = b'DVSCALL\\0'\n")
    sys.path.insert(0, str(tmp_path))
    try:
        module = importlib.import_module("gsp_probe_dvz")
        status = export.scene_calls_status(module)
        assert status.code == SceneCallsCode.API_INCOMPATIBLE.value
        assert "missing Recorder" in status.detail
        (pkg / "scene_calls" / "__init__.py").write_text("raise OSError('no libdatoviz')\n")
        sys.modules.pop("gsp_probe_dvz.scene_calls")
        status = export.scene_calls_status(module)
        assert status.code == SceneCallsCode.API_IMPORT_FAILED.value
        assert "no libdatoviz" in status.detail
    finally:
        sys.path.remove(str(tmp_path))
        for name in [n for n in sys.modules if n.split(".")[0] == "gsp_probe_dvz"]:
            del sys.modules[name]


def test_broken_datoviz_source_reports_unavailable_in_a_cold_process(tmp_path: Path) -> None:
    (tmp_path / "datoviz").mkdir()
    (tmp_path / "datoviz" / "__init__.py").write_text("")
    out = _run(
        """
        import json
        from gsp_datoviz import scene_calls as m
        from conformance.p038_support import single_panel_scene
        from gsp.protocol import View2D
        status = m.scene_calls_status()
        try:
            m.export_scene_calls(single_panel_scene(id="scene:x", view2d=View2D("view:x", "panel:main")))
        except m.SceneCallsUnavailable as exc:
            raised = exc.code.value
        print(json.dumps({"status": status.as_dict(), "raised": raised}))
        """,
        GSP_DATOVIZ_SOURCE=str(tmp_path),
    )
    assert out["status"]["available"] is False
    assert out["status"]["code"] == out["raised"] == SceneCallsCode.DATOVIZ_UNAVAILABLE.value


def test_installed_runtime_without_scene_calls_is_unavailable_in_a_cold_process() -> None:
    """The ordinary installed runtime (no source checkout selected)."""
    out = _run(
        """
        import json
        from gsp_datoviz import scene_calls as m
        from conformance.p038_support import single_panel_scene
        from gsp.protocol import View2D
        status = m.scene_calls_status()
        raised = None
        if not status.available:
            try:
                m.export_scene_calls(
                    single_panel_scene(id="scene:x", view2d=View2D("view:x", "panel:main")))
            except m.SceneCallsUnavailable as exc:
                raised = exc.code.value
        print(json.dumps({"status": status.as_dict(), "raised": raised}))
        """,
        GSP_DATOVIZ_SOURCE="none",
    )
    if out["status"]["available"]:
        pytest.skip("the installed Datoviz runtime already provides reviewed scene calls")
    assert out["raised"] == out["status"]["code"]
    assert out["raised"] in {
        SceneCallsCode.DATOVIZ_UNAVAILABLE.value,
        SceneCallsCode.API_ABSENT.value,
        SceneCallsCode.SCHEMA_UNREVIEWED.value,
    }


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"max_packet_bytes": 0}, ValueError),
        ({"max_arena_bytes": -1}, ValueError),
        ({"max_records": 2**20 + 1}, ValueError),
        ({"max_packet_bytes": 64 * 2**20 + 1}, ValueError),
        ({"max_packet_bytes": True}, TypeError),
        ({"max_arena_bytes": 1024.0}, TypeError),
    ],
)
def test_invalid_limits_are_rejected(kwargs: dict[str, Any], error: type) -> None:
    with pytest.raises(error):
        export.SceneCallsLimits(**kwargs)


def test_limits_cannot_be_loosened_and_default_to_the_contract() -> None:
    assert export.CONTRACT_LIMITS.as_dict() == {
        "max_packet_bytes": 67108864,
        "max_arena_bytes": 1073741824,
        "max_records": 1048576,
    }
    assert dict(export.RECORDER_LIMITS) == {
        "max_objects": 65536,
        "max_string_bytes": 65536,
        "max_struct_array_items": 65536,
    }
    with pytest.raises(TypeError):
        export.export_scene_calls(_scene(), limits={"max_packet_bytes": 10})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), 1e39])
def test_invalid_device_scale_is_rejected_before_recording(bad: float) -> None:
    with pytest.raises(ValueError, match="device_scale"):
        export.export_scene_calls(_scene(), device_scale=bad)


def test_device_scale_conflicting_with_the_canvas_is_rejected() -> None:
    scene = _scene(canvas_size=CanvasSize.pixel_exact(320, 240).with_requested_device_scale(2.0))
    with pytest.raises(ValueError, match="conflicts"):
        export.export_scene_calls(scene, device_scale=1.5)


def test_wrong_argument_types_are_rejected() -> None:
    with pytest.raises(TypeError):
        export.export_scene_calls(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        export.export_scene_calls(_scene(), request=object())  # type: ignore[arg-type]


def _view3d_scene() -> Scene:
    from gsp.protocol import Camera3D, OrthographicProjection3D, View3D

    view = View3D(
        "view:3d",
        "panel:main",
        camera=Camera3D(eye=(0.0, 0.0, 1.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)),
        projection=OrthographicProjection3D(xlim=(-1.0, 1.0), ylim=(-1.0, 1.0), near_far=(0, 2)),
    )
    pts = PointVisual(
        "visual:p",
        np.zeros((2, 3), np.float32),
        np.full((2, 4), 255, np.uint8),
        5.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    return single_panel_scene(id="scene:3d", view3d=view, visuals=(pts,))


def _image_scene() -> Scene:
    from conformance.image_hanning_support import two_texel_scene
    from gsp.protocol import ImageInterpolation

    return two_texel_scene(next(iter(ImageInterpolation)))


def _text_role_scene(role: FontRole) -> Scene:
    text = TextVisual(
        "visual:t", ("x",), np.array([[5.0, 0.0]]), CoordinateSpace.DATA, font_role=role
    )
    return _scene(text)


@pytest.mark.parametrize(
    ("build", "code", "needle"),
    [
        (_view3d_scene, SceneCallsCode.UNSUPPORTED_VIEW3D, "view:3d"),
        (_image_scene, SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY, "ImageVisual"),
        (
            lambda: _scene(
                PixelVisual(
                    "visual:px",
                    np.zeros((2, 2), np.float32),
                    np.full((2, 4), 255, np.uint8),
                    coordinate_space=CoordinateSpace.DATA,
                )
            ),
            SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY,
            "PixelVisual 'visual:px'",
        ),
        (
            lambda: _text_role_scene(FontRole.SERIF),
            SceneCallsCode.UNSUPPORTED_FONT_ROLE,
            "'serif'",
        ),
        (
            lambda: _text_role_scene(FontRole.MONOSPACE),
            SceneCallsCode.UNSUPPORTED_FONT_ROLE,
            "'monospace'",
        ),
        (
            lambda: _scene(_points(), canvas_size=CanvasSize.physical_mm(80, 60)),
            SceneCallsCode.UNSUPPORTED_CANVAS_POLICY,
            "physical_mm",
        ),
    ],
)
def test_out_of_subset_scenes_are_refused_before_recording(
    build: Any, code: SceneCallsCode, needle: str
) -> None:
    error = _refusal(build())
    assert isinstance(error, export.SceneCallsExportUnsupported)
    assert error.code is code and needle in error.detail
    assert str(error).startswith(code.value + ":")


def test_session_takes_the_facade_through_its_constructor() -> None:
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    pytest.importorskip("datoviz")
    facade = object()
    with DatovizSession(request=SessionRequest(), dvz_facade=facade) as session:
        assert session._dvz is facade
    assert not hasattr(export, "_attach")


# -------------------------------------------------------------------------------------------------
# Recording (reviewed Datoviz scene-call runtime)
# -------------------------------------------------------------------------------------------------


@needs_runtime
def test_status_advertises_the_reviewed_contract() -> None:
    import datoviz

    status = export.scene_calls_status()
    assert status.available and status.code is None
    assert status.schema_digest in export.REVIEWED_SCHEMA_DIGESTS
    assert status.capability_groups == ("scene_calls.core2d", "scene_calls.visuals2d")
    assert status.as_dict()["limits"] == export.CONTRACT_LIMITS.as_dict()
    assert export.scene_calls_capability_extensions(datoviz) == ("output.scene_calls.v1",)


@needs_runtime
def test_normal_2d_scene_exports_deterministically_and_replays_natively() -> None:
    first = export.export_scene_calls(_full_scene())
    second = export.export_scene_calls(_full_scene())
    assert (first.packet, first.arena) == (second.packet, second.arena)
    assert first.manifest() == second.manifest()

    assert first.packet[:8] == b"DVSCALL\0"
    assert first.logical_size == (640, 480)
    assert first.device_scale == 1.0 and first.reference_dpi == 96.0
    assert first.capability_groups == ("scene_calls.core2d", "scene_calls.visuals2d")
    assert (first.epoch, first.sequence) == (1, 0)
    assert first.record_count == len(first.calls) + 1
    assert first.scene_id == "scene:full"
    counts = first.call_counts
    assert counts["dvz_panel_axis"] == 2 and counts["dvz_axis_set_label"] == 2
    assert counts["dvz_panel_title"] == 1 and counts["dvz_point"] == 1
    assert counts["dvz_marker"] >= 1 and counts["dvz_segment"] == 1
    assert counts["dvz_path"] >= 2  # the sine and its legend handle
    assert counts["dvz_text"] >= 1
    assert any("legend" in item for item in first.diagnostics)
    manifest = first.manifest()
    assert manifest["packet_sha256"] == first.packet_sha256
    assert json.loads(json.dumps(manifest)) == manifest
    with pytest.raises(TypeError):
        first.call_counts["dvz_point"] = 2  # type: ignore[index]

    _replay(first.packet, first.arena)


@needs_runtime
def test_geometry_and_strings_survive_the_wire() -> None:
    out = export.export_scene_calls(_full_scene())
    records = _decode(out.packet, out.arena)
    assert [r["name"] for r in records] == list(out.calls)

    points = _visual_data(records, "dvz_point")
    expected = _points()
    position = np.frombuffer(points["position"], np.float32).reshape(3, 3)
    np.testing.assert_array_equal(position[:, :2], expected.positions)
    assert np.all(position[:, 2] == 0.0)
    colors = np.frombuffer(points["color"], np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(colors, expected.colors)
    np.testing.assert_array_equal(np.frombuffer(points["diameter_px"], np.float32), [8.0] * 3)

    (path,) = [r["id"] for r in records if r["name"] == "dvz_path"][:1]
    sine = next(v for v in _full_scene().visuals if v.id == "visual:sin")
    path_data = {
        r["attr_name"]: r["data"]
        for r in records
        if r["name"] == "dvz_visual_set_data" and r["visual"] == path
    }
    path_xy = np.frombuffer(path_data["position"], np.float32).reshape(len(sine.positions), -1)
    np.testing.assert_array_equal(path_xy[:, :2], sine.positions)

    strings = _strings(records)
    for text in ("Scene «calls»", "time (s)", "ampl.", "peak", "trough", "sine"):
        assert text in strings, text

    domains = {
        (r["panel"], r["dim"]): (r["min"], r["max"])
        for r in records
        if r["name"] == "dvz_panel_set_domain"
    }
    assert (0.0, 10.0) in domains.values() and (-1.5, 1.5) in domains.values()


@needs_runtime
def test_escaped_strings_are_byte_exact_and_long_strings_are_bounded() -> None:
    labels = ('quote " and \\ backslash', "two\nlines", "µ°–é ∑ 😀", "", "%s {0} \\x00")
    out = export.export_scene_calls(_full_scene(labels))
    strings = _strings(_decode(out.packet, out.arena))
    for label in labels:
        assert label in strings
    for label in labels[:3]:
        encoded = label.encode("utf-8") + b"\0"
        assert encoded in out.arena
    _replay(out.packet, out.arena)

    limit = export.RECORDER_LIMITS["max_string_bytes"]
    at_limit = TextVisual(
        "visual:t", ("é" * (limit // 2),), np.array([[5.0, 0.0]]), CoordinateSpace.DATA
    )
    assert export.export_scene_calls(_scene(at_limit)).call_counts["dvz_text"] == 1
    over = replace(at_limit, texts=("é" * (limit // 2) + "x",))
    error = _refusal(_scene(over))
    assert error.code is SceneCallsCode.UNENCODABLE_VALUE
    assert "longer than 65536 bytes" in error.detail


@needs_runtime
def test_empty_scene_exports_a_figure_and_panel_only() -> None:
    out = export.export_scene_calls(_empty_scene())
    assert {"dvz_scene", "dvz_figure", "dvz_panel"} <= set(out.call_counts)
    assert out.arena == b"" and out.capability_groups == ("scene_calls.core2d",)
    assert not any(
        name in out.call_counts for name in ("dvz_point", "dvz_path", "dvz_text", "dvz_marker")
    )
    _replay(out.packet, out.arena)


@needs_runtime
def test_unlisted_calls_are_refused_with_the_function_name() -> None:
    dashed = PathVisual(
        "visual:dash",
        np.array([[1.0, 0.0], [9.0, 0.0]], np.float32),
        (2,),
        _rgba(RED),
        2.0,
        coordinate_space=CoordinateSpace.DATA,
        dash=StrokeDash((4.0, 2.0)),
    )
    error = _refusal(_scene(dashed))
    assert isinstance(error, export.SceneCallsExportUnsupported)
    assert error.code is SceneCallsCode.UNSUPPORTED_CALL
    assert error.detail.startswith("dvz_stroke_dash:")


@needs_runtime
def test_refusals_the_adapter_catches_are_still_seen() -> None:
    from datoviz import scene_calls as sc

    with sc.Recorder() as recorder:
        facade = export._ObservedFacade(recorder, sc.SceneCallError, sc.SceneCallUnsupported)
        try:
            facade.dvz_image(None, 0)
        except sc.SceneCallUnsupported:
            pass  # what an adapter fallback would do
        assert [r.code for r in facade.refusals] == [SceneCallsCode.UNSUPPORTED_CALL]
        assert not any(isinstance(getattr(facade, n, None), ModuleType) for n in dir(facade))
        assert facade.dvz_image is facade.dvz_image  # observed per export, cached


@needs_runtime
def test_tightened_limits_refuse_instead_of_truncating() -> None:
    full = export.export_scene_calls(_full_scene())
    for limits in (
        export.SceneCallsLimits(max_packet_bytes=len(full.packet) - 1),
        export.SceneCallsLimits(max_arena_bytes=len(full.arena) - 1),
        export.SceneCallsLimits(max_records=full.record_count - 1),
    ):
        error = _refusal(_full_scene(), limits=limits)
        assert error.code is SceneCallsCode.LIMIT_EXCEEDED
    exact = export.SceneCallsLimits(
        max_packet_bytes=len(full.packet),
        max_arena_bytes=len(full.arena),
        max_records=full.record_count,
    )
    assert export.export_scene_calls(_full_scene(), limits=exact).packet == full.packet


@needs_runtime
def test_session_info_carries_the_datoviz_version() -> None:
    out = export.export_scene_calls(_full_scene())
    major, minor, patch = out.manifest()["datoviz_version"]
    assert (major, minor) >= (0, 4) and patch >= 0


@needs_runtime
def test_device_scale_is_carried_in_session_info() -> None:
    scaled = _scene(
        _points(), canvas_size=CanvasSize.pixel_exact(320, 240).with_requested_device_scale(2.0)
    )
    out = export.export_scene_calls(scaled)
    assert out.device_scale == 2.0 and out.logical_size == (320, 240)
    assert export.export_scene_calls(_scene(_points()), device_scale=1.5).device_scale == 1.5


@needs_runtime
def test_supported_font_roles_export_with_the_embedded_face() -> None:
    for role in (FontRole.DEFAULT, FontRole.SANS):
        records = _decode(*_packet(_text_role_scene(role)))
        fonts = [r["desc"] for r in records if r["name"] == "dvz_font"]
        assert all(desc["path"] is None for desc in fonts)


def _packet(scene: Scene) -> tuple[bytes, bytes]:
    out = export.export_scene_calls(scene)
    return out.packet, out.arena


@needs_runtime
def test_export_leaves_no_recorder_session_or_module_change_behind() -> None:
    import datoviz
    from datoviz import raw
    from datoviz import scene_calls as sc

    from gsp_datoviz import session as session_module
    from gsp_datoviz.session import DatovizSession

    def snapshot() -> dict[str, dict[str, int]]:
        modules = {"datoviz": datoviz, "raw": raw, "sc": sc, "session": session_module}
        state = {key: {k: id(v) for k, v in vars(m).items()} for key, m in modules.items()}
        state["DatovizSession"] = {k: id(v) for k, v in vars(DatovizSession).items()}
        return state

    def live() -> tuple[int, int, int]:
        gc.collect()
        objects = gc.get_objects()
        return (
            sum(isinstance(o, sc.Recorder) for o in objects),
            sum(isinstance(o, DatovizSession) for o in objects),
            sum(isinstance(o, export._ObservedFacade) for o in objects),
        )

    export.export_scene_calls(_full_scene())  # warm imports and caches
    before, live_before, modules_before = snapshot(), live(), set(sys.modules)
    export.export_scene_calls(_full_scene())
    _refusal(
        _scene(replace(_points(), id="visual:p2")), limits=export.SceneCallsLimits(max_records=3)
    )
    assert snapshot() == before
    assert live() == live_before
    assert set(sys.modules) == modules_before


@needs_runtime
def test_cold_processes_without_a_vulkan_driver_export_identical_bytes() -> None:
    code = """
        import json, sys
        sys.path.insert(0, "packages/gsp-datoviz/tests")
        from test_scene_calls_export import _full_scene
        from gsp_datoviz.scene_calls import export_scene_calls
        out = export_scene_calls(_full_scene())
        print(json.dumps(out.manifest()))
    """
    env = {"VK_ICD_FILENAMES": "/nonexistent/icd.json", "VK_DRIVER_FILES": "/nonexistent/icd.json"}
    first, second = _run(code, **env), _run(code, **env)
    assert first == second
    assert first == export.export_scene_calls(_full_scene()).manifest()


@needs_runtime
def test_mixed_attachment_roundtrips_without_changing_ordinary_binding():
    from gsp.protocol import CoordinateMapping2D

    runtime = export.scene_calls_status()
    if runtime.schema_digest != "8fcf42c5286185225089de45fbecccabaa6efacd57248056ba4fac763624bd5d":
        pytest.skip("mixed scene-call setter requires the reviewed GSP-VIS-023 runtime")
    path = PathVisual(
        "line:ref",
        np.array([[0.2, 0], [0.8, 0]], np.float64),
        (2,),
        _rgba(RED),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
        coordinate_mapping=CoordinateMapping2D("plot-fraction", "data"),
    )
    result = export.export_scene_calls(_scene(_points(), path))
    assert result.call_counts["dvz_panel_add_visual_mixed"] == 1
    assert result.call_counts["dvz_panel_add_visual"] == 1
    _replay(result.packet, result.arena)
