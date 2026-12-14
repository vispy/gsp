"""PLAN-BROWSER-1 stage-1 acceptance of the GSP scene-call route on the reviewed schema.

These tests check the behaviour the integrated route must keep, independently of how the
adapter lowers a scene:

- the stage-1 2D fixtures export deterministically, decode with the generated wire metadata,
  re-encode identically in C and replay on a fresh native scene with no GPU device;
- behaviour probes never leak their throwaway native scenes into a packet;
- GSP-SCENE-037 grid placement is accepted when equivalent to no placement and otherwise
  refused by name before Datoviz is loaded (PLAN-GRID-ORDER-1 A8); minor ticks, polar
  projections and formulas stay outside stage 1 and are refused by name;
- stale, malformed or foreign packets (including DRP2 packets) are refused by the player
  with no change, and the DRP2 decoder refuses scene-call packets (PLAN-BROWSER-1 A7/A8);
- ``output.scene_calls.v1`` is advertised only for a runtime whose digest GSP reviewed.
"""

from __future__ import annotations

import ctypes
import struct
from types import ModuleType
from typing import Any

import pytest
from test_scene_calls_export import (  # noqa: F401 - the fixture behind needs_runtime
    _decode,
    _full_scene,
    _replay,
    _run,
    needs_runtime,
    scene_calls_runtime,
)

from conformance import scene_calls_support as fixtures
from gsp_datoviz import scene_calls as export
from gsp_datoviz.scene_calls import SceneCallsCode

# The contract digests reviewed before the integrated one; packets carrying them are stale.
STALE_DIGESTS = (
    "a68a6d1a5012a9ad2addf29834a9fcd40aaf39c93705d260cf870c895ab69bb9",  # Datoviz 17e32465a
    "9c89b3081e349e3ca625f2ca27ccb6f01bcb9e9b5c4435f607a60317f24be3dc",  # Datoviz f2bc3d89a
)
SESSION_INFO_DIGEST_AT = export.PACKET_HEADER_SIZE + export.RECORD_PREFIX_SIZE


def _refusal(scene: Any, **kwargs: Any) -> export.SceneCallsExportError:
    with pytest.raises(export.SceneCallsExportError) as info:
        export.export_scene_calls(scene, **kwargs)
    return info.value


# -------------------------------------------------------------------------------------------------
# Reviewed contract
# -------------------------------------------------------------------------------------------------


def test_only_the_reviewed_integrated_contracts_are_accepted() -> None:
    assert export.REVIEWED_SCHEMA_DIGESTS == frozenset(
        {
            "a88a2a8c4f2786571d4c0c530264bf0c01d8a32a1e6ad8dff9dfffccf50078a7",
            "509e84410da387d559248c2783efb072e809ae5d4e4fdf9533c4deb5e6916697",
            "8fcf42c5286185225089de45fbecccabaa6efacd57248056ba4fac763624bd5d",
        }
    )
    assert not export.REVIEWED_SCHEMA_DIGESTS & set(STALE_DIGESTS)
    assert export.SESSION_INFO_BODY_SIZE == 80  # 10 slots, the last one the Datoviz version


def _fake_runtime(tmp_path: Any, digest: str) -> ModuleType:
    """A package exposing the full scene-call API with another schema digest."""
    import importlib
    import sys

    pkg = tmp_path / "gsp_stale_dvz"
    (pkg / "scene_calls").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "scene_calls" / "__init__.py").write_text(
        "MAGIC = b'DVSCALL\\0'\nVERSION = (1, 0)\nPACKET_BUILD = 1\n"
        "class SceneCallError(ValueError): pass\n"
        "class SceneCallUnsupported(SceneCallError): pass\n"
        "class Recorder: pass\n"
        f"def schema_digest(): return {digest!r}\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module("gsp_stale_dvz")
    finally:
        sys.path.remove(str(tmp_path))


@pytest.mark.parametrize("digest", STALE_DIGESTS)
def test_runtime_with_an_unreviewed_digest_is_not_advertised(tmp_path: Any, digest: str) -> None:
    import sys

    try:
        runtime = _fake_runtime(tmp_path, digest)
        status = export.scene_calls_status(runtime)
        assert not status.available
        assert status.code == SceneCallsCode.SCHEMA_UNREVIEWED.value
        assert digest in status.detail
        assert export.scene_calls_capability_extensions(runtime) == ()
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "gsp_stale_dvz"]:
            del sys.modules[name]


@needs_runtime
def test_capability_is_advertised_for_the_reviewed_runtime_only() -> None:
    from types import SimpleNamespace

    import datoviz

    from gsp_datoviz.capabilities import datoviz_v04_capability_snapshot
    from gsp_datoviz.plugin import DatovizProvider

    snapshot = datoviz_v04_capability_snapshot(datoviz)
    assert export.SCENE_CALLS_CAPABILITY in snapshot.extensions
    assert export.SCENE_CALLS_CAPABILITY in DatovizProvider().probe().capabilities
    assert export.SCENE_CALLS_CAPABILITY in DatovizProvider().describe().declared_capabilities
    stand_in = datoviz_v04_capability_snapshot(SimpleNamespace())
    assert export.SCENE_CALLS_CAPABILITY not in stand_in.extensions


# -------------------------------------------------------------------------------------------------
# Stage-1 2D fixtures
# -------------------------------------------------------------------------------------------------


@needs_runtime
@pytest.mark.parametrize("name", sorted(fixtures.STAGE1_SCENES))
def test_stage1_fixture_exports_decodes_and_replays(name: str) -> None:
    build = fixtures.STAGE1_SCENES[name]
    first, second = export.export_scene_calls(build()), export.export_scene_calls(build())
    assert (first.packet, first.arena) == (second.packet, second.arena)
    assert first.schema_digest in export.REVIEWED_SCHEMA_DIGESTS
    assert first.capability_groups == ("scene_calls.core2d", "scene_calls.visuals2d")
    records = _decode(first.packet, first.arena)
    assert [r["name"] for r in records] == list(first.calls)
    # One scene and one figure: throwaway probe scenes never enter the packet.
    assert first.calls[0] == "dvz_scene"
    assert first.call_counts["dvz_scene"] == 1 and first.call_counts["dvz_figure"] == 1
    _replay(first.packet, first.arena)


@needs_runtime
def test_log_fixture_records_the_log_scale_and_auto_log_ticks() -> None:
    out = export.export_scene_calls(fixtures.s1_log_scene())
    records = _decode(out.packet, out.arena)
    scales = [r for r in records if r["name"] == "dvz_panel_set_scale"]
    assert any(r["desc"] and r["desc"]["kind"] != 0 for r in scales), scales
    policies = [r for r in records if r["name"] == "dvz_axis_set_tick_policy"]
    assert policies, "auto-log ticks are generated by the player from the tick policy"
    domains = {
        r["dim"]: (r["min"], r["max"]) for r in records if r["name"] == "dvz_panel_set_domain"
    }
    assert domains[0] == pytest.approx((1e-2, 1e2))


@needs_runtime
def test_behaviour_probes_run_on_the_runtime_not_in_the_recording() -> None:
    import datoviz
    from datoviz import scene_calls as sc

    from gsp_datoviz import _axes2, _axis_scales
    from gsp_datoviz._probe_runtime import probe_runtime

    export.export_scene_calls(fixtures.s1_log_scene())
    with sc.Recorder() as recorder:
        facade = export._ObservedFacade(
            recorder, sc.SceneCallError, sc.SceneCallUnsupported, datoviz
        )
        assert probe_runtime(facade) is datoviz
        assert probe_runtime(datoviz) is datoviz
    for cache in (_axis_scales._ANCHOR_FAMILY_PROBES, _axes2._TWIN_TEXT_PROBES):
        assert not any(isinstance(owner, export._ObservedFacade) for owner, _ in cache.values())


# -------------------------------------------------------------------------------------------------
# Features outside stage 1 (named refusals, no new calls)
# -------------------------------------------------------------------------------------------------


@needs_runtime
def test_equivalent_grid_placement_exports_the_unplaced_packet() -> None:
    placed = export.export_scene_calls(fixtures.grid_scene(0, points_z_order=1))
    unplaced = export.export_scene_calls(fixtures.grid_scene(None, points_z_order=1))
    assert (placed.packet, placed.arena) == (unplaced.packet, unplaced.arena)
    assert "dvz_axis_set_grid" in placed.call_counts
    assert not any("grid_paint" in name for name in placed.call_counts)
    (report,) = [d for d in placed.diagnostics if d.startswith("grid_order_equivalent_below")]
    assert "'guide:x' grid_z_order=0" in report and "supports_grid_z_order=False" in report
    assert not any("grid_order" in d for d in unplaced.diagnostics)


@pytest.mark.parametrize(("grid", "points", "minor"), [(1, 1, False), (2, 1, False), (5, 1, True)])
def test_grid_placed_at_or_above_data_is_refused_by_name(
    grid: int, points: int, minor: bool
) -> None:
    error = _refusal(fixtures.grid_scene(grid, points_z_order=points, minor=minor))
    assert isinstance(error, export.SceneCallsExportUnsupported)
    assert error.code is SceneCallsCode.UNSUPPORTED_GRID_PLACEMENT
    assert error.detail.startswith("GSP_VIEW2D_GRID_ORDER_UNSUPPORTED:")
    assert f"guide:x grid_z_order={grid}" in error.detail
    assert "['visual:points']" in error.detail and "dvz_axis_set_grid_paint" in error.detail


def test_grid_refusal_happens_before_datoviz_is_loaded() -> None:
    out = _run(
        """
        import json, sys
        from conformance.scene_calls_support import grid_scene
        from gsp_datoviz import scene_calls as m
        try:
            m.export_scene_calls(grid_scene(1, points_z_order=1))
            code = None
        except m.SceneCallsExportUnsupported as exc:
            code = exc.code.value
        print(json.dumps({"code": code,
                          "datoviz": any(n.split(".")[0] == "datoviz" for n in sys.modules)}))
        """
    )
    assert out == {"code": SceneCallsCode.UNSUPPORTED_GRID_PLACEMENT.value, "datoviz": False}


@needs_runtime
@pytest.mark.parametrize("kind", ["explicit", "auto_linear"])
def test_minor_ticks_are_refused_by_name(kind: str) -> None:
    from dataclasses import replace

    from gsp.protocol import MinorTickSpec

    scene = fixtures.s1_pick_scene()
    minor = (
        MinorTickSpec.explicit((0.5, 1.5)) if kind == "explicit" else MinorTickSpec.auto_linear()
    )
    guide = scene.axis_guides[0]
    guide = replace(guide, tick_spec=replace(guide.tick_spec, minor=minor))
    error = _refusal(replace(scene, axis_guides=(guide, *scene.axis_guides[1:])))
    assert isinstance(error, export.SceneCallsExportUnsupported)
    assert error.code is SceneCallsCode.ADAPTER_UNSUPPORTED
    assert "GSP_AXIS_MINOR_TICKS_UNSUPPORTED" in error.detail and "guide:x" in error.detail


@needs_runtime
def test_polar_projection_is_refused_by_call_name() -> None:
    from conformance.xform_support import polar_scene

    error = _refusal(polar_scene())
    assert isinstance(error, export.SceneCallsExportUnsupported)
    assert error.code is SceneCallsCode.UNSUPPORTED_CALL
    assert "not in the stage 1 scene-call allow-list" in error.detail


@needs_runtime
def test_formula_text_is_refused_by_name() -> None:
    import numpy as np
    from gsp.protocol import CoordinateSpace, TextMarkup, TextVisual

    from conformance.p038_support import single_panel_scene

    math = TextVisual(
        "visual:math",
        (r"$x^2$",),
        np.array([[0.0, 0.0]]),
        CoordinateSpace.NDC,
        markup=TextMarkup.MATHTEXT,
    )
    error = _refusal(single_panel_scene(id="scene:math", visuals=(math,)))
    assert isinstance(error, export.SceneCallsExportUnsupported)
    assert error.code is SceneCallsCode.UNSUPPORTED_SCENE_FEATURE
    assert "MATHTEXT text_visual 'visual:math'" in error.detail


# -------------------------------------------------------------------------------------------------
# Player and DRP2 separation (no change on refusal)
# -------------------------------------------------------------------------------------------------


def _assert_refused_without_change(packet: bytes, arena: bytes, valid: Any) -> str:
    """Apply a bad packet to a fresh session: it must fail and leave the session unchanged.

    The valid build packet then applies to the same session, which proves the refusal left no
    object, epoch or sequence behind.
    """
    from datoviz import raw
    from datoviz import scene_calls as sc

    scene = raw.dvz_scene()
    try:
        with sc.NativeSession(scene) as session:
            with pytest.raises(sc.SceneCallError):
                session.apply(packet, arena)
            error = session.error
            assert not session.diverged
            assert (session.epoch, session.sequence) == (0, 0)
            assert session._lib.dvz_scene_call_session_object_count(session._ptr) == 0
            session.apply(valid.packet, valid.arena)
            assert (session.epoch, session.diverged) == (1, False)
            assert session._lib.dvz_scene_call_session_object_count(session._ptr) > 0
    finally:
        raw.dvz_scene_destroy(scene)
    return error


def _with_digest(packet: bytes, digest: str) -> bytes:
    out = bytearray(packet)
    out[SESSION_INFO_DIGEST_AT : SESSION_INFO_DIGEST_AT + 32] = bytes.fromhex(digest)
    return bytes(out)


def _patched(packet: bytes, offset: int, fmt: str, value: int) -> bytes:
    out = bytearray(packet)
    struct.pack_into(fmt, out, offset, value)
    return bytes(out)


def _drp2_packet() -> bytes:
    """A DRP2 setup packet with one command, encoded by the native DRP2 encoder."""
    from datoviz import raw

    stream = raw.dvz_drp2_stream()
    raw.dvz_drp2_stream_begin_command_encoder(stream, 1)
    p, ps = ctypes.c_void_p(), ctypes.c_uint64()
    a, size = ctypes.c_void_p(), ctypes.c_uint64()
    vpp = ctypes.POINTER(ctypes.c_void_p)
    ok = raw.dvz_drp2_packet_encode_stream(
        stream,
        raw.DVZ_DRP2_PACKET_SETUP,
        0,
        0,
        ctypes.cast(ctypes.byref(p), vpp),
        ctypes.byref(ps),
        ctypes.cast(ctypes.byref(a), vpp),
        ctypes.byref(size),
    )
    try:
        assert ok and p.value
        return ctypes.string_at(p.value, ps.value)
    finally:
        raw.dvz_drp2_packet_destroy(p)
        raw.dvz_drp2_packet_destroy(a)
        raw.dvz_drp2_stream_destroy(stream)


def _drp2_decodes(packet: bytes, arena: bytes) -> tuple[bool, tuple[int, ...]]:
    from datoviz import raw

    info = raw.DvzDrp2PacketInfo()
    stream = raw.dvz_drp2_packet_decode_stream(
        packet, len(packet), arena or None, len(arena), ctypes.byref(info)
    )
    fields = (info.kind, info.command_count, info.command_bytes, info.arena_size)
    if stream:
        raw.dvz_drp2_stream_destroy(stream)
    return bool(stream), fields


@needs_runtime
def test_drp2_decoder_rejects_scene_call_packets() -> None:
    # Control: the decoder accepts a real DRP2 packet and reports it (setup, one command).
    drp2 = _drp2_packet()
    assert drp2[:8] == b"DVP2PKT\0"
    decoded, (kind, commands, _command_bytes, arena_size) = _drp2_decodes(drp2, b"")
    assert decoded and (kind, commands, arena_size) == (1, 1, 0)
    for name in sorted(fixtures.STAGE1_SCENES):
        out = export.export_scene_calls(fixtures.STAGE1_SCENES[name]())
        assert out.packet[:8] == b"DVSCALL\0"
        for arena in (out.arena, b""):
            decoded, fields = _drp2_decodes(out.packet, arena)
            assert not decoded, name
            assert fields == (0, 0, 0, 0), f"{name}: the DRP2 decoder wrote packet info"


@needs_runtime
def test_scene_call_player_refuses_drp2_packets_without_change() -> None:
    valid = export.export_scene_calls(fixtures.s1_pick_scene())
    _assert_refused_without_change(_drp2_packet(), b"", valid)


@needs_runtime
@pytest.mark.parametrize("digest", STALE_DIGESTS)
def test_stale_schema_packets_are_refused_without_change(digest: str) -> None:
    valid = export.export_scene_calls(fixtures.s1_full_scene())
    error = _assert_refused_without_change(_with_digest(valid.packet, digest), valid.arena, valid)
    assert error


@needs_runtime
@pytest.mark.parametrize(
    "mutation",
    [
        "magic",
        "major_version",
        "kind_view",
        "record_count_plus_one",
        "body_size_short",
        "truncated_record",
        "unknown_call_id",
        "arena_truncated",
        "oversized_arena_claim",
        "zero_logical_width",
        "newer_datoviz_version",
        "unknown_capability_group",
    ],
)
def test_malformed_packets_are_refused_without_change(mutation: str) -> None:
    valid = export.export_scene_calls(fixtures.s1_full_scene())
    packet, arena = valid.packet, valid.arena
    info = SESSION_INFO_DIGEST_AT
    first = export.PACKET_HEADER_SIZE + export.RECORD_PREFIX_SIZE + export.SESSION_INFO_BODY_SIZE
    count = struct.unpack_from("<I", packet, 20)[0]
    version = struct.unpack_from("<Q", packet, info + 72)[0]
    bad = {
        "magic": lambda: b"DVP2PKT\0" + packet[8:],
        "major_version": lambda: _patched(packet, 10, "<H", 2),
        "kind_view": lambda: _patched(packet, 14, "<H", 3),
        "record_count_plus_one": lambda: _patched(packet, 20, "<I", count + 1),
        "body_size_short": lambda: _patched(packet, 24, "<Q", len(packet) - 56 - 8),
        "truncated_record": lambda: packet[:-8],
        "unknown_call_id": lambda: _patched(packet, first, "<I", 0xDEAD),
        "arena_truncated": lambda: packet,
        "oversized_arena_claim": lambda: _patched(packet, 32, "<Q", 2**40),
        "zero_logical_width": lambda: _patched(packet, info + 32, "<Q", 0),
        "newer_datoviz_version": lambda: _patched(packet, info + 72, "<Q", version + (1 << 32)),
        "unknown_capability_group": lambda: _patched(packet, info + 64, "<Q", 0b111),
    }[mutation]()
    if mutation == "arena_truncated":
        assert arena, "the full fixture carries an arena"
        arena = arena[:-8]
    assert bad != packet or arena != valid.arena
    _assert_refused_without_change(bad, arena, valid)


@needs_runtime
def test_full_scene_session_info_carries_the_runtime_version() -> None:
    from datoviz import scene_calls as sc

    out = export.export_scene_calls(_full_scene())
    engine = sc.engine_version()
    assert out.datoviz_version == (engine >> 32, (engine >> 16) & 0xFFFF, engine & 0xFFFF)
