"""Opt-in per-path line representation against a fake native runtime."""

import ctypes
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import gsp
from gsp import PathRenderingOptions, PathRenderingSession, Scene
from gsp.backends import BackendCapabilityError, SessionRequest
from gsp.protocol import (
    CoordinateSpace,
    Panel,
    PathVisual,
    PointVisual,
    QueryStatus,
    View2D,
    VisualAttachment,
    VisualTransformBinding,
    full_target_panel_layout,
)
from gsp_datoviz.query import decode_dvz_query_result
from gsp_datoviz.session import DatovizSession
from test_datoviz_v04_protocol_renderer import FakeDatovizV04

STROKED, ENVELOPE, AUTO = 0, 2, 3


class LineStatus(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in ("struct_size", "requested", "effective", "reason", "status_flags")
    ] + [("emit_serial", ctypes.c_uint64)]


class LineModeDatoviz(FakeDatovizV04):
    DvzPathLineStatus = LineStatus
    DVZ_PATH_LINE_STROKED = STROKED
    DVZ_PATH_LINE_ENVELOPE = ENVELOPE
    DVZ_PATH_LINE_AUTO = AUTO

    def __init__(self):
        super().__init__()
        self.paths = 0
        self.modes = {}
        self.emitted = {}
        self.refuse = False

    def dvz_path(self, scene, flags):
        self.paths += 1
        handle = f"path-visual-{self.paths}"
        self.calls.append(("path", scene, flags))
        return handle

    def dvz_path_set_line_mode(self, visual, mode):
        self.calls.append(("line_mode", visual, mode))
        if self.refuse and mode != STROKED:
            return -1
        self.modes[visual] = mode
        return 0

    def dvz_panel_path_line_status(self, panel, visual, out):
        status = out._obj
        mode = self.modes.get(visual, STROKED)
        committed = self.emitted.get(visual, (mode, mode, 1, 0, 0))
        status.requested, status.effective, status.reason = committed[:3]
        status.status_flags, status.emit_serial = committed[3:]
        return 0

    def emit(self, visual, effective=None, reason=0, serial=1):
        mode = self.modes.get(visual, STROKED)
        self.emitted[visual] = (mode, mode if effective is None else effective, reason, 0, serial)


def path(visual_id="line", count=4000, x=None, **kwargs):
    x = np.linspace(-1, 1, count) if x is None else x
    values = dict(
        positions=np.column_stack((x, np.zeros(len(x)))),
        path_lengths=(len(x),),
        colors=np.array([[255, 0, 0, 255]], np.uint8),
        widths=2.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    values.update(kwargs)
    return PathVisual(visual_id, **values)


def scene_of(*visuals):
    return Scene(
        "scene:main",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        visuals=visuals,
        views2d=(View2D("view:main", "panel:main"),),
        attachments=tuple(
            VisualAttachment(
                v.id,
                "panel:main",
                None if v.coordinate_space is CoordinateSpace.NDC else "view:main",
            )
            for v in visuals
        ),
    )


@pytest.fixture
def open_with(monkeypatch):
    sessions = []

    def opener(mode="envelope", dvz=None):
        dvz = LineModeDatoviz() if dvz is None else dvz
        monkeypatch.setattr("gsp_datoviz.session.import_datoviz_v04", lambda: dvz)
        options = PathRenderingOptions(mode, min_samples=1000, min_samples_per_pixel=2)
        session = DatovizSession(request=SessionRequest(path_rendering=options))
        sessions.append(session)
        return session, dvz

    yield opener
    for session in sessions:
        session.close()


def mode_calls(dvz, start=0):
    return [c[1:] for c in dvz.calls[start:] if c[0] == "line_mode"]


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"mode": "thin"}, ValueError),
        ({"mode": 1}, TypeError),
        ({"min_samples": 0}, ValueError),
        ({"min_samples": 1.5}, TypeError),
        ({"min_samples": True}, TypeError),
        ({"min_samples_per_pixel": 0}, ValueError),
        ({"min_samples_per_pixel": float("nan")}, ValueError),
        ({"min_samples_per_pixel": "1"}, TypeError),
    ],
)
def test_options_are_validated(kwargs, error):
    with pytest.raises(error):
        PathRenderingOptions(**kwargs)


def test_open_session_forwards_options(monkeypatch):
    received = []
    provider = SimpleNamespace(
        probe=lambda: SimpleNamespace(available=True, capabilities=frozenset()),
        open_session=received.append,
    )
    monkeypatch.setattr("gsp.backends._load_provider", lambda entry: provider)
    options = PathRenderingOptions("auto")
    monkeypatch.setattr("gsp.backends._entry_points_by_name", lambda: {"fake": object()})
    gsp.open_session("fake", path_rendering=options)
    gsp.open_session("fake")
    assert received[0].path_rendering is options
    assert received[1].path_rendering == PathRenderingOptions()
    with pytest.raises(TypeError):
        gsp.open_session("fake", path_rendering="auto")


def test_legacy_runtime_rejects_requested_modes_but_reports_by_default(open_with):
    for mode in ("auto", "envelope"):
        dvz = FakeDatovizV04()
        with pytest.raises(BackendCapabilityError):
            open_with(mode, dvz)
        assert dvz.calls == []
    session, _ = open_with("stroked", FakeDatovizV04())
    assert isinstance(session, PathRenderingSession)
    session.render(scene_of(path(), path("ndc", coordinate_space=CoordinateSpace.NDC)))
    line, ndc = session.path_rendering_reports()
    assert line.eligible and line.dense and line.reason == "runtime_line_modes_unavailable"
    assert (line.requested_mode, line.effective_mode) == ("stroked", "stroked")
    assert line.supported_modes == ("stroked",)
    assert line.samples_per_pixel == line.sample_count / line.panel_width_px
    assert not ndc.eligible and ndc.reason == "ineligible_coordinate_space"


def test_default_policy_never_sets_a_mode(open_with):
    session, dvz = open_with("stroked")
    scene = scene_of(path())
    session.render(scene)
    moved = path(x=np.linspace(0, 1, 4000))
    session.update_scene_2d(replace(scene, visuals=(moved,)), expected_revision=0)
    assert mode_calls(dvz) == []
    assert session.path_rendering_reports()[0].reason == "policy_stroked"


def test_policy_is_evaluated_per_visual_after_configuration(open_with):
    x = np.linspace(-1, 1, 4000)
    visuals = (
        path("dense"),
        path("decreasing", x=x[::-1]),
        path("sparse", count=10),
        path("wavy", x=np.sin(x * 10)),
        path("alpha", colors=np.array([[255, 0, 0, 128]], np.uint8)),
        path(
            "styles",
            path_lengths=(2000, 2000),
            colors=np.array([[255, 0, 0, 255], [0, 0, 255, 255]], np.uint8),
        ),
        path(
            "restart",
            x=np.r_[x[::2], x[::2]],
            path_lengths=(2000, 2000),
            colors=np.full((2, 4), 255, np.uint8),
        ),
        path(
            "shear",
            transform=VisualTransformBinding.inline_affine(
                np.array([[1, 0.5, 0], [0, 1, 0], [0, 0, 1]], np.float64)
            ),
        ),
    )
    session, dvz = open_with()
    renderer = session.render(scene_of(*visuals))
    result = {r.visual_id: r for r in session.path_rendering_reports()}
    assert {k: r.requested_mode for k, r in result.items() if r.requested_mode != "stroked"} == {
        "dense": "envelope",
        "decreasing": "envelope",
    }
    assert {k: result[k].reason for k in ("sparse", "wavy", "alpha", "styles", "restart")} == {
        "sparse": "below_density_threshold",
        "wavy": "ineligible_non_monotone_x",
        "alpha": "ineligible_not_opaque",
        "styles": "ineligible_non_uniform_style",
        "restart": "ineligible_non_monotone_x",
    }
    assert result["shear"].reason == "ineligible_transform"
    native = renderer.visuals["dense"]
    own = [c for c in dvz.calls if len(c) > 1 and isinstance(c[1], str) and c[1] == native]
    names = [c[2] if c[0] == "set_data" else c[0] for c in own]
    assert names.index("line_mode") > max(
        names.index(n) for n in ("position", "color", "stroke_width_px")
    )
    # Not yet drawn.
    assert result["dense"].effective_mode is None
    assert result["dense"].reason == "not_emitted"


def test_reports_distinguish_requested_and_effective(open_with):
    session, dvz = open_with("auto")
    renderer = session.render(scene_of(path()))
    native = renderer.visuals["line"]
    assert dvz.modes[native] == AUTO
    dvz.emit(native, effective=STROKED, reason=17)
    report = session.path_rendering_reports(scene_id="scene:main")[0]
    assert (report.policy, report.requested_mode, report.effective_mode) == (
        "auto",
        "auto",
        "stroked",
    )
    assert report.reason == "native_uncalibrated"
    dvz.emit(native, effective=ENVELOPE)
    report = session.path_rendering_reports()[0]
    assert (report.effective_mode, report.reason) == ("envelope", "selected")
    dvz.emit(native, effective=STROKED, reason=14)
    assert session.path_rendering_reports()[0].reason == "native_unsupported_view"


def test_native_refusal_is_a_reported_stroked_fallback(open_with):
    session, dvz = open_with()
    dvz.refuse = True
    renderer = session.render(scene_of(path()))
    dvz.emit(renderer.visuals["line"])
    report = session.path_rendering_reports()[0]
    assert (report.requested_mode, report.effective_mode) == ("envelope", "stroked")
    assert report.reason == "native_request_rejected"


def test_updates_transition_modes_without_replacing_resources(open_with):
    session, dvz = open_with()
    line = path()
    scene = scene_of(line)
    renderer = session.render(scene)
    native = renderer.visuals["line"]
    dvz.emit(native, serial=4)

    def update(visual):
        start = len(dvz.calls)
        session.update_scene_2d(
            replace(scene, visuals=(visual,)), expected_revision=session.scene_revision()
        )
        return start

    wavy = replace(line, positions=np.column_stack((np.sin(np.arange(4000)), np.zeros(4000))))
    start = update(wavy)
    calls = dvz.calls[start:]
    assert mode_calls(dvz, start) == [(native, STROKED)]
    assert calls[0][0] == "line_mode"  # reset precedes any upload
    assert session.path_rendering_reports()[0].reason == "ineligible_non_monotone_x"

    # Eligible again; the previously committed status is stale until redrawn.
    start = update(line)
    assert mode_calls(dvz, start) == [(native, ENVELOPE)]
    dvz.emit(native, serial=4)
    assert session.path_rendering_reports()[0].effective_mode is None
    dvz.emit(native, serial=5)
    assert session.path_rendering_reports()[0].effective_mode == "envelope"

    # Style-only edits reuse cached geometry facts.
    start = update(replace(line, colors=np.array([[0, 0, 255, 128]], np.uint8)))
    assert mode_calls(dvz, start) == [(native, STROKED)]
    assert session.path_rendering_reports()[0].reason == "ineligible_not_opaque"
    assert renderer.visuals["line"] is native


def test_view_updates_and_reports_do_not_rescan(open_with, monkeypatch):
    session, dvz = open_with()
    scene = scene_of(path())
    session.render(scene)

    def forbidden(*args):
        raise AssertionError("source rescanned")

    monkeypatch.setattr("gsp_datoviz.path_lines.geometry_reason", forbidden)
    monkeypatch.setattr("gsp_datoviz.path_lines.style_reason", forbidden)
    start = len(dvz.calls)
    view = replace(scene.views2d[0], x_range=(0, 1))
    session.update_scene_2d(replace(scene, views2d=(view,)), expected_revision=0)
    assert session.path_rendering_reports()[0].eligible
    assert mode_calls(dvz, start) == []


def test_preflight_failure_preserves_and_native_failure_closes(open_with, monkeypatch):
    session, dvz = open_with()
    point = PointVisual(
        "point",
        np.zeros((1, 2), np.float32),
        np.array([[0, 0, 0, 255]], np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    line = path()
    scene = scene_of(line, point)
    renderer = session.render(scene)
    decisions = dict(renderer.path_decisions)
    start = len(dvz.calls)
    wavy = replace(line, positions=np.column_stack((np.sin(np.arange(4000)), np.zeros(4000))))
    bad = replace(point, positions=np.zeros((2, 2), np.float32), colors=np.zeros((2, 4), np.uint8))
    with pytest.raises(ValueError, match="point count"):
        session.update_scene_2d(replace(scene, visuals=(wavy, bad)), expected_revision=0)
    assert dvz.calls[start:] == [] and renderer.path_decisions == decisions

    monkeypatch.setattr(dvz, "dvz_path_set_line_mode", lambda *args: -1)
    with pytest.raises(Exception, match="line mode reset"):
        session.update_scene_2d(replace(scene, visuals=(wavy, point)), expected_revision=0)
    with pytest.raises(RuntimeError, match="closed"):
        session.path_rendering_reports()


def test_envelope_query_status_is_unsupported_without_item_identity():
    result = decode_dvz_query_result(SimpleNamespace(status=13, item_id=7, request_id=1))
    assert result.status is QueryStatus.UNSUPPORTED
    assert not result.hit and result.item_id is None
    assert "unsupported-representation" in result.diagnostic


@pytest.mark.parametrize("code, reason", [(9, "non_planar_z"), (10, "non_monotone_x")])
def test_native_geometry_reason_codes(open_with, code, reason):
    session, dvz = open_with("auto")
    renderer = session.render(scene_of(path()))
    dvz.emit(renderer.visuals["line"], effective=STROKED, reason=code)
    assert session.path_rendering_reports()[0].reason == "native_" + reason
