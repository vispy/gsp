"""A bounded pump polls each live app once and retains routers until owner close."""

from types import SimpleNamespace
import threading
import pytest
from gsp.backends import SessionRequest
from gsp_datoviz.session import DatovizSession
from gsp_datoviz import session as module
from test_datoviz_frames import FrameFacade


def test_pump_polls_live_apps_only_and_reports_window_close(monkeypatch):
    monkeypatch.setattr(module, "import_datoviz_v04", FrameFacade)
    session = DatovizSession(request=SessionRequest())
    calls = []
    exits = set()
    facade = SimpleNamespace(
        dvz_app_should_exit=lambda app: app in exits,
        dvz_app_run=lambda app, count: calls.append((app, count)),
    )

    def renderer(app, live):
        return SimpleNamespace(
            _closed=False,
            app=app,
            live_view=live,
            dvz=facade,
            live_layout_flush=None,
            close=lambda: None,
        )

    session._renderers[:] = [
        renderer("a", "window-a"),
        renderer("b", "window-b"),
        renderer("offscreen", None),
    ]
    session._scene_renderers = {str(i): (None, r) for i, r in enumerate(session._renderers)}
    assert session.process_events() is True
    assert calls == [("a", 1), ("b", 1)]
    exits.add("a")
    calls.clear()
    assert session.process_events() is True
    assert calls == [("b", 1)]
    exits.add("b")
    assert session.process_events() is False
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.process_events()


def test_empty_pump_and_frame_busy_guard(monkeypatch):
    from gsp import FrameUpdate
    from test_datoviz_figure_layers import snapshot

    monkeypatch.setattr(module, "import_datoviz_v04", FrameFacade)
    with DatovizSession(request=SessionRequest()) as session:
        assert session.process_events() is False
        scene = snapshot()
        session.render(scene)

        def prepare(request):
            with pytest.raises(RuntimeError, match="busy"):
                session.process_events()
            return FrameUpdate.from_request(request, scene.figure_layers)

        session.on_prepare_frame(prepare)
        assert session.refresh_frame(expected_revision=0, source_generation=0)
        errors = []

        def wrong_thread():
            try:
                session.process_events()
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=wrong_thread)
        thread.start()
        thread.join()
        assert len(errors) == 1 and "owning" in str(errors[0])
