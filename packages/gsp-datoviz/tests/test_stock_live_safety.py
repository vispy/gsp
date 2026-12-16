"""Live stock markers: linked growth, length limits, lost frames, retirement and drag reversal."""

from dataclasses import replace

import numpy as np
import pytest

import gsp.protocol as gp
from gsp_datoviz import _stock_live as live
from gsp_datoviz import _stock_markers as stock
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer

from test_datoviz_v04_protocol_renderer import _emit_fake_datoviz_pointer
from test_stock_marker_live import LiveFake, View, _batch, _scene, shown  # noqa: F401

POINTER = LiveFake.DvzPointerEventType
LEFT = LiveFake.DvzPointerButton.DVZ_POINTER_BUTTON_LEFT
OTHER = gp.View2D("other", "right", x_range=(0.0, 1.0), y_range=(0.0, 1.0))


@pytest.fixture
def linked():
    """Two X-linked live panels that a larger target makes too imprecise on both axes."""
    renderer = DatovizV04ProtocolRenderer(dvz=LiveFake(), view=View, panel_id="main")
    renderer.add_retained_panel(
        panel_id="right",
        view=OTHER,
        view3d=None,
        panel_layout=gp.full_target_panel_layout("right"),
    )
    renderer.view2d_links = (gp.View2DLink("link", ("view", "other"), gp.AxisDimension.X),)
    renderer.stock_scene = True
    batches = {"main": (((0.0, 6.0), (0.0, 1.0)),), "right": (((0.0, 1.0), (0.0, 9.0)),)}
    renderer.stock_live = live.StockLive(renderer, batches, (800.0, 600.0))
    for view in (View, OTHER):
        renderer.enable_gsp_view2d_navigation(view, controller_id=f"nav:{view.id}")
    return renderer


def _views(renderer):
    """Views of the navigations, which must match those of the native panels."""
    renderer.activate_panel(renderer.panel_id)
    views = {panel: nav.view for panel, nav in renderer.live_navigations.items()}
    assert views == {panel: state.view for panel, state in renderer._panel_states.items()}
    return views


def _grow(renderer):
    """Choose a target that the right Y range cannot fit, even after the left panel widens."""
    state = renderer.stock_live
    assert all(state.excess(view) <= 1.0 for view in (View, OTHER))
    state.set_target(80000, 60000)
    assert state._ratio(View) > 1.0 and state._ratio(OTHER, (False, True)) > 1.0
    return state


def test_growth_widens_linked_panels_together(linked):
    state = _grow(linked)
    state.fit()
    views = _views(linked)
    assert views["main"].x_range == views["right"].x_range != View.x_range
    assert all(state.excess(view) <= 1.0 for view in views.values())


@pytest.mark.parametrize("error", [RuntimeError("native"), live.StockViewRefused("late")])
def test_failed_growth_restores_every_changed_panel(linked, monkeypatch, error):
    before = _views(linked)
    apply, applied = linked.apply_retained_view2d_navigation, []

    def fail_second(view):
        applied.append(view)
        if len(applied) == 2:
            raise error
        return apply(view)

    monkeypatch.setattr(linked, "apply_retained_view2d_navigation", fail_second)
    with pytest.raises(type(error), match=str(error)):
        _grow(linked).fit()
    # The old view no longer fits the target, but the native panel must still get it back.
    assert applied[2:] == [View]
    assert _views(linked) == before


def test_growth_that_no_view_can_fit_changes_nothing(linked):
    before, calls = _views(linked), len(linked.dvz.calls)
    linked.stock_live.set_target(float("inf"), 600)
    with pytest.raises(DatovizV04Unsupported, match="cannot fit"):
        linked.stock_live.fit()
    assert _views(linked) == before and len(linked.dvz.calls) == calls


def test_failed_rollback_is_not_reported_as_a_refusal(linked, monkeypatch):
    linked.activate_panel("main")

    def action():
        linked.apply_retained_view2d_navigation(replace(View, x_range=(0.0, 2.0)))
        monkeypatch.setattr(linked.dvz, "dvz_panel_set_view2d", lambda *args: -1)
        raise live.StockViewRefused("late")

    with pytest.raises(DatovizV04Unsupported, match="rollback failed") as caught:
        linked.stock_live.transact(action)
    assert not isinstance(caught.value, live.StockViewRefused)


def test_value_error_while_applying_a_gesture_fails_the_scene(shown, monkeypatch):  # noqa: F811
    session, renderer, fake = shown
    session.show()

    def broken(*args):
        raise ValueError("broken adapter")

    monkeypatch.setattr(renderer, "propagate_view2d_links", broken)
    _emit_fake_datoviz_pointer(fake, POINTER.DVZ_POINTER_EVENT_WHEEL, 400, 300, wheel_y=1.0)
    assert renderer.live_navigation.view == renderer.view == View
    with pytest.raises(DatovizV04Unsupported, match="broken adapter"):
        session.process_events()


def test_refused_pan_reverses_from_the_last_pointer_position(shown):  # noqa: F811
    session, renderer, fake = shown
    session.show()
    nav = renderer.live_navigation

    def drag(kind, x):
        _emit_fake_datoviz_pointer(fake, kind, x, 300, button=LEFT)

    drag(POINTER.DVZ_POINTER_EVENT_PRESS, 400)
    drag(POINTER.DVZ_POINTER_EVENT_DRAG, 1e8)
    assert nav.view == View
    assert live.LIMIT_DIAGNOSTIC in renderer.live_layout_diagnostics
    drag(POINTER.DVZ_POINTER_EVENT_DRAG, 1e8 - 80)
    assert nav.view.x_range == pytest.approx((0.1, 1.1))
    assert session.process_events() is True


def _sized(size=6.0, stroke=0.0, profile=gp.StockMarkerProfile.DISC):
    batch = _batch([[0.5, 0.5]])
    return replace(
        batch,
        nominal_sizes_px=np.array([size]),
        style=gp.StockMarkerStyleV1(profile, stroke_width_px=stroke),
        face_rgba8=None if profile is gp.StockMarkerProfile.OPEN_PLUS else batch.face_rgba8,
        edge_rgba8=np.full((1, 4), 255, np.uint8) if stroke else None,
    )


def _drawable(scale, *args, **kwargs):
    return live._batch_lengths(_sized(*args, **kwargs), 1.0).drawable(scale)


def test_physical_lengths_follow_the_native_limits():
    assert _drawable(1.0) and _drawable(3.0, stroke=1.0)
    assert not _drawable(4.0, size=1e18)  # Beyond the native reach.
    assert not _drawable(0.1, size=1e-37)  # A denormal radius.
    plus = gp.StockMarkerProfile.OPEN_PLUS
    assert not _drawable(0.1, stroke=1e-37, profile=plus)  # A denormal stroke.
    # A stroke lost in the radius leaves no ring, but an open plus has none.
    assert not _drawable(1.0, stroke=1e-8)
    assert _drawable(1.0, stroke=1e-8, profile=plus)
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        assert not _drawable(scale)


def test_device_scale_that_breaks_the_lengths_stops_the_scene(shown):  # noqa: F811
    session, renderer, fake = shown
    session.show()
    renderer.stock_live.lengths = (live._batch_lengths(_sized(1e18), 1.0),)
    assert session.process_events() is True
    fake.size.device_scale_x = fake.size.device_scale_y = 4.0
    with pytest.raises(DatovizV04Unsupported, match="device scale 4"):
        session.process_events()


@pytest.mark.parametrize("status", [-1, 0, 1])
def test_frame_that_was_not_submitted_is_checked_once(shown, monkeypatch, status):  # noqa: F811
    session, _, fake = shown
    session.show()
    probes = []

    def render_once(view):
        probes.append(view)
        fake.serial += status == 0
        return status

    monkeypatch.setattr(fake, "dvz_view_render_once", render_once, raising=False)
    assert session.process_events() is True and not probes
    monkeypatch.setattr(fake, "dvz_app_run", lambda app, count: None)
    if status < 0:
        with pytest.raises(DatovizV04Unsupported, match="could not render"):
            session.process_events()
    else:  # Recovered, or the surface is unavailable.
        assert session.process_events() is True
    assert probes == ["live-view"]


def test_finite_show_notices_one_lost_frame(shown, monkeypatch):  # noqa: F811
    session, renderer, fake = shown
    monkeypatch.delenv("GSP_TEST", raising=False)
    session.show()
    monkeypatch.setattr(fake, "dvz_app_run", lambda app, count: setattr(fake, "serial", count - 1))
    monkeypatch.setattr(fake, "dvz_view_render_once", lambda view: -1, raising=False)
    with pytest.raises(DatovizV04Unsupported, match="could not render"):
        renderer.show(frame_count=3)


def test_failed_navigation_retires_the_new_window(shown, monkeypatch):  # noqa: F811
    session, renderer, fake = shown
    destroyed = []
    monkeypatch.setattr(fake, "dvz_app_destroy", destroyed.append, raising=False)
    monkeypatch.setattr(fake, "dvz_view_input", lambda view: None)
    with pytest.raises(RuntimeError, match="input router"):
        session.show()
    assert renderer._closed and len(destroyed) == 1
    assert renderer.stock_live is None and not renderer.live_navigations
    assert session.process_events() is False
    with pytest.raises(RuntimeError, match="closed"):
        session.show()
    with pytest.raises(RuntimeError, match="closed"):
        with live.live_stock_scene(renderer, _scene()):
            pass


@pytest.mark.parametrize(
    ("size", "stroke", "expected"),
    [(6.0, 0.0, True), (6.0, 1.0, True), (6.0, 1e-8, False), (1e18, 0.0, True)],
)
def test_length_check_agrees_with_the_native_attachment(size, stroke, expected):
    """CPU oracle: attaching a batch runs the native length checks."""
    datoviz = pytest.importorskip("datoviz")
    if not stock.stock_marker_capabilities(datoviz):
        pytest.skip("installed Datoviz has no stock markers")
    batch = _sized(size, stroke)
    with DatovizV04ProtocolRenderer(width=640, height=480, view=View, panel_id="main") as renderer:
        renderer.apply_datoviz_data_view2d(View)
        try:
            stock.add_stock_marker_visual(renderer, batch)
            native = True
        except (ValueError, RuntimeError):
            native = False
    assert live._batch_lengths(batch, 1.0).drawable(1.0) is native is expected
