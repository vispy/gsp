"""Bounded hosted operations do not rebuild scenes or use pyplot's event loop."""

import pytest
import gsp
from matplotlib._pylab_helpers import Gcf
from test_figure_layers import snapshot


def test_show_and_pump_existing_managed_figure_without_rebuilding(monkeypatch):
    from dataclasses import replace

    scene = replace(snapshot(), figure_layers=())
    with gsp.open_session("matplotlib") as session:
        result = session.render(scene)
        assert isinstance(session, gsp.HostedSession)
        assert gsp.HOST_EVENTS_CAPABILITY in session.capabilities.extensions
        manager = result.figure.canvas.manager
        calls = []
        monkeypatch.setattr(manager, "show", lambda: calls.append("show"))
        monkeypatch.setattr(result.figure.canvas, "flush_events", lambda: calls.append("pump"))
        assert session.show(scene_id=scene.id) is result
        assert session.process_events() is True
        assert calls == ["show", "pump"]
        assert session.scene_revision(scene.id) == 0
        Gcf.destroy(manager.num)
        assert session.process_events() is False


def test_offscreen_frame_requires_explicit_gui_presentation():
    with gsp.open_session("matplotlib") as session:
        scene = snapshot()
        session.render(scene)
        session.on_prepare_frame(lambda request: None)
        assert session.process_events() is False
        with pytest.raises(ValueError, match="GUI-capable"):
            session.show(scene_id=scene.id)


def test_hosted_calls_cannot_reenter_frame_transaction():
    from gsp import FrameUpdate

    with gsp.open_session("matplotlib") as session:
        scene = snapshot()
        session.render(scene)

        def prepare(request):
            for call in (session.show, session.process_events):
                with pytest.raises(RuntimeError, match="busy"):
                    call()
            return FrameUpdate.from_request(request, scene.figure_layers)

        session.on_prepare_frame(prepare)
        assert session.refresh_frame(expected_revision=0, source_generation=0)


def test_empty_and_closed_session_pump():
    session = gsp.open_session("matplotlib")
    assert session.process_events() is False
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.process_events()
