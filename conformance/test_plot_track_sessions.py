"""Atomic capture and replacement of a consumed, offscreen track layout."""

from dataclasses import replace
import os

import pytest

from conformance.plot_tracks_support import candidate
from gsp.backends import SessionRequest
from gsp.protocol.plot_tracks import LAYOUT_PLOT_TRACKS_CAPABILITY, TrackBoxV1


@pytest.fixture(params=["datoviz", "matplotlib"])
def run(request):
    if request.param == "datoviz":
        if os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1":
            pytest.skip("native axis qualification requires the shared GPU lock")
        from gsp_datoviz.session import DatovizSession as Session
    else:
        from gsp_matplotlib.session import MatplotlibSession as Session

    with Session(request=SessionRequest()) as session:
        yield session


def test_replacement_is_atomic_and_uses_actual_target(run, tmp_path):
    scene, _, _ = candidate()
    target = tmp_path / "frame.png"
    saved = run.capabilities
    assert saved.supports_extension(LAYOUT_PLOT_TRACKS_CAPABILITY)
    run.capabilities = replace(
        saved,
        extensions=tuple(cap for cap in saved.extensions if cap != LAYOUT_PLOT_TRACKS_CAPABILITY),
    )
    with pytest.raises(ValueError, match="capability must occur exactly once"):
        run.render(scene, target=target)
    assert not target.exists()
    run.capabilities = saved
    first = run.render(scene, target=target)
    original = run.capture()
    assert original == target.read_bytes()
    frame = first.track_proof.frame if run.backend_name == "datoviz" else run._track_proof[0]
    assert frame.panels[0].plot_px == TrackBoxV1(60, 390, 160, 540)
    from gsp._plot_track_profile import consumed_snapshot

    expected = consumed_snapshot(frame)
    if run.backend_name == "datoviz":
        assert first.panel_layout == scene.panel_layout
        assert (
            first.authoritative_layout_snapshot()
            == first.resolve_partial_layout_snapshot()
            == expected
        )
    else:
        assert first.layout_snapshot == expected
    changed, _, _ = candidate(weighted=True, width=864, height=864, dpi=144)
    with pytest.raises(ValueError, match="stale/equal"):
        run.render(changed, target=target)
    with pytest.raises((ValueError, RuntimeError), match="offscreen"):
        run.display(scene)
    assert run.scene_revision() == 0 and run.capture() == original == target.read_bytes()
    changed = replace(changed, panel_layout=replace(changed.panel_layout, revision=1))
    with pytest.raises(FileNotFoundError):
        run.render(changed, target=tmp_path / "absent" / "frame.png")
    assert run.scene_revision() == 0 and run.capture() == original == target.read_bytes()
    second = run.render(changed, target=target)
    assert run.scene_revision() == 1 and run.capture() == target.read_bytes() != original
    if run.backend_name == "datoviz":
        assert first._closed and not second._closed and run._renderers == [second]
        next_frame = second.track_proof.frame
    else:
        assert not first.figure.axes and len(second.figure.axes) == 4 and run._results == [second]
        next_frame = run._track_proof[0]
    assert next_frame.measurements.request.generation == 1
    assert next_frame.measurements.request.target.dpi == 144
    assert next_frame.measurements.round_index >= 2


def test_reentrant_and_stale_candidate_preserve_previous_capture(run, monkeypatch, tmp_path):
    scene, _, _ = candidate(weighted=True)
    target = tmp_path / "frame.png"
    run.render(scene, target=target)
    original = target.read_bytes()
    from pathlib import Path

    original_write = Path.write_bytes

    def write(path, data):
        with pytest.raises(RuntimeError, match="busy"):
            run.close()
        with pytest.raises(RuntimeError, match="busy"):
            run.render(replace(scene, id="other"))
        # Restored input replaced after measurement, before export.
        object.__setattr__(scene.figure_title_guides[0], "text", "changed")
        return original_write(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)
    with pytest.raises(ValueError, match="stale"):
        run.render(scene, target=target)
    assert run.scene_revision() == 0 and run.capture() == original == target.read_bytes()


def test_agg_stale_mapping_and_observer_retirement(tmp_path):
    from gsp_matplotlib.session import MatplotlibSession

    scene, _, _ = candidate()
    target = tmp_path / "figure.png"
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene, target=target)
        original = target.read_bytes()
        for key, bad in (
            ("layout_snapshot", None),
            ("layout_was_consumed", False),
            ("axes", result.figure.axes[1]),
            ("panel_axes", tuple(reversed(result.panel_axes))),
            ("resolved_canvas", None),
        ):
            value = getattr(result, key)
            object.__setattr__(result, key, bad)
            with pytest.raises(ValueError, match="stale"):
                session.capture()
            object.__setattr__(result, key, value)
            assert session.capture() == original
        calls = []

        def stop(*args):
            calls.append(1)
            session.close()
            raise RuntimeError("retired observer")

        result.figure.add_axobserver(stop)
        changed, _, _ = candidate(weighted=True)
        changed = replace(changed, panel_layout=replace(changed.panel_layout, revision=1))
        session.render(changed, target=target)
        assert not calls and not result.figure.axes
        assert (
            session.scene_revision() == 1 and session.capture() == target.read_bytes() != original
        )
    session.close()


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native qualification requires the shared GPU lock",
)
def test_native_frame_owner_and_retirement(monkeypatch, tmp_path):
    from gsp_datoviz.session import DatovizSession

    scene, _, _ = candidate()
    target = tmp_path / "figure.png"
    with DatovizSession(request=SessionRequest()) as session:
        old = session.render(scene, target=target)
        original = target.read_bytes()
        state = old._panel_states[scene.panels[1].id]
        view = state.view
        for wrong in (None, old.view):
            old._panel_states[scene.panels[1].id].view = wrong
            with pytest.raises(ValueError, match="wrong primary"):
                session.capture()
            old._panel_states[scene.panels[1].id].view = view
            assert session.capture() == original
        close = type(old).close

        def fail(renderer):
            close(renderer)
            if renderer is old:
                with pytest.raises(RuntimeError, match="busy"):
                    session.close()
                raise RuntimeError("late cleanup")

        monkeypatch.setattr(type(old), "close", fail)
        changed, _, _ = candidate(weighted=True)
        changed = replace(changed, panel_layout=replace(changed.panel_layout, revision=1))
        session.render(changed, target=target)
        assert (
            session.scene_revision() == 1 and session.capture() == target.read_bytes() != original
        )
        with pytest.raises(ValueError, match="retirement failure"):
            session.render(changed, target=target)
