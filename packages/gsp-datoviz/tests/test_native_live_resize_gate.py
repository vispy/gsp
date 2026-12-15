"""Live resize hit-rect gate: input resumes after the first native frame solved after a resize.

Regression for i3 fullscreen: the resize callback and the next pointer callback both precede
the native frame, so a size-equality check cached the old rectangle and dropped input outside it.
"""

import logging
from types import SimpleNamespace

import pytest
from gsp.protocol import (
    Camera3D,
    LogicalPixelRect,
    NavigationPointerEvent,
    NavigationPointerEventKind,
    PerspectiveProjection3D,
    PixelOrigin,
    View2D,
    View3D,
)
from gsp_datoviz.navigation import _DatovizLiveView2DNavigation, _DatovizLiveView3DNavigation

from gsp_datoviz._state import (  # noqa: E402
    DVZ_POINTER_BUTTON_LEFT as LEFT,
    DVZ_POINTER_EVENT_DRAG as DRAG,
    DVZ_POINTER_EVENT_PRESS as PRESS,
    DVZ_POINTER_EVENT_RELEASE as RELEASE,
)

MARGIN = (70.0, 50.0, 90.0, 40.0)  # left, top, right, bottom


class Native:
    """Fake native view: a frame solves the requested logical target and bumps the serial."""

    def __init__(self, width, height, *, with_serial=True):
        self.serial = 0
        self.target = (width, height)  # solved by the last frame
        self.resolved = SimpleNamespace(host_logical_width=width, host_logical_height=height)
        self.requests = 0
        dvz = dict(
            dvz_panel_resolve_frame=lambda panel: None,
            dvz_view_resolved_size=lambda view: self.resolved,
            dvz_view_request_frame=self._request,
        )
        if with_serial:
            dvz["dvz_view_render_serial"] = lambda view: self.serial
        self.dvz = SimpleNamespace(**dvz)

    def _request(self, view):
        self.requests += 1

    def frame(self, width, height, *, resolved=None):
        self.target = (width, height)
        rw, rh = resolved or (width, height)
        self.resolved.host_logical_width, self.resolved.host_logical_height = rw, rh
        self.serial += 1

    def rect(self):
        width, height = self.target
        left, top, right, bottom = MARGIN
        return LogicalPixelRect(left, top, width - left - right, height - top - bottom)

    def snapshot(self):
        width, height = self.target
        return SimpleNamespace(
            render_target=SimpleNamespace(
                logical_width_px=width, logical_height_px=height, pixel_origin=PixelOrigin.TOP_LEFT
            ),
            panel=lambda panel_id: SimpleNamespace(plot_rect_px=self.rect()),
        )

    def renderer(self):
        applied = []
        return SimpleNamespace(
            dvz=self.dvz,
            live_view="live",
            _panel_states={"panel:p": object()},
            resolve_partial_layout_snapshot=self.snapshot,
            update_view2d_axes=lambda view: None,
            apply_retained_view2d_navigation=applied.append,
            applied=applied,
            resolved_canvas=SimpleNamespace(
                host_logical_width=self.target[0], host_logical_height=self.target[1]
            ),
        )


def _nav(native):
    renderer = native.renderer()
    nav = _DatovizLiveView2DNavigation(
        renderer=renderer,
        router=None,
        live_view="live",
        view=View2D("view:p", "panel:p", x_range=(0.0, 10.0), y_range=(0.0, 10.0)),
        controller_id="nav:p",
        layout_snapshot_id="layout:p",
    )
    return nav, renderer


def _pointer(nav, kind, x, y, height):
    nav.handle_pointer_event(
        None, SimpleNamespace(type=kind, pos=(x, y), button=LEFT, window_size=(0, height)), None
    )


def _drag(nav, x, y, dx, height, steps=4):
    before = nav.view.x_range
    _pointer(nav, PRESS, x, y, height)
    for i in range(1, steps + 1):
        _pointer(nav, DRAG, x + dx * i / steps, y, height)
    _pointer(nav, RELEASE, x + dx, y, height)
    return before, nav.view.x_range


def _resize(nav, width, height, **extra):
    nav.handle_resize_event(SimpleNamespace(window_width=width, window_height=height, **extra))


def _expected_rect(native):
    width, height = native.target
    left, top, right, bottom = MARGIN
    return LogicalPixelRect(left, bottom, width - left - right, height - top - bottom)


@pytest.mark.parametrize("old,new", [((796, 960), (1600, 1000)), ((1600, 1000), (796, 960))])
def test_input_waits_for_the_solved_frame_then_uses_the_new_rect_and_scale(old, new):
    native = Native(*old)
    nav, _ = _nav(native)
    assert nav.panel_rect == _expected_rect(native)
    _resize(nav, *new)
    # The resize and pointer callbacks precede the native frame: old target, old resolved size.
    x = new[0] * 0.6
    before, after = _drag(nav, x, new[1] / 2, 40.0, new[1])
    assert after == before  # Refused while no frame has been solved since the resize.
    assert nav._refresh_panel_rect
    native.frame(*new)
    before, after = _drag(nav, x, new[1] / 2, 40.0, new[1])
    assert nav.panel_rect == _expected_rect(native)
    plot_width = native.rect().width
    shift = before[0] - after[0]
    assert shift == pytest.approx(40.0 / plot_width * (before[1] - before[0]))


@pytest.mark.parametrize("scale", [1.25, 1.5, 2.0])
@pytest.mark.parametrize("with_serial", [True, False])
def test_fractional_content_scale_matches_within_one_logical_pixel(scale, with_serial, caplog):
    native = Native(796, 960, with_serial=with_serial)
    nav, _ = _nav(native)
    framebuffer = (2001, 1251)
    logical = (framebuffer[0] / scale, framebuffer[1] / scale)  # e.g. 1334.0, 834.0 or 1600.8
    nav.handle_resize_event(
        SimpleNamespace(
            window_width=0,
            window_height=0,
            framebuffer_width=framebuffer[0],
            framebuffer_height=framebuffer[1],
            content_scale_x=scale,
            content_scale_y=scale,
        )
    )
    solved = (int(logical[0]), int(logical[1]))  # native uint32 target: truncation
    with caplog.at_level(logging.DEBUG, logger="gsp_datoviz.navigation"):
        native.frame(*solved)
        assert nav.panel_rect == _expected_rect(native)
    assert not nav._refresh_panel_rect
    assert not [r for r in caplog.records if "adopts solved target" in r.message]


def test_window_manager_refusal_adopts_the_solved_target_and_resumes_input(caplog):
    native = Native(796, 960)
    nav, _ = _nav(native)
    _resize(nav, 1600, 1000)  # The window manager then keeps the window at 796x960.
    with caplog.at_level(logging.DEBUG, logger="gsp_datoviz.navigation"):
        native.frame(796, 960)
        before, after = _drag(nav, 400, 480, 40.0, 960)
    assert after != before
    assert nav.panel_rect == _expected_rect(native)
    assert len([r for r in caplog.records if "adopts solved target" in r.message]) == 1


def test_frame_whose_snapshot_lags_the_resolved_size_keeps_waiting_and_requests_another():
    native = Native(796, 960)
    nav, _ = _nav(native)
    _resize(nav, 1600, 1000)
    requests = native.requests
    native.frame(796, 960, resolved=(1600, 1000))  # Resolved size moved, snapshot did not.
    before, after = _drag(nav, 1000, 500, 40.0, 1000)
    assert after == before and nav._refresh_panel_rect
    assert native.requests > requests
    native.frame(1600, 1000)
    before, after = _drag(nav, 1000, 500, 40.0, 1000)
    assert after != before and nav.panel_rect == _expected_rect(native)


@pytest.mark.parametrize(
    "burst,final",
    [
        ([(1000, 700), (1300, 900), (1600, 1000)], (1600, 1000)),
        ([(1600, 1000), (1200, 980), (796, 960)], (796, 960)),
    ],
)
def test_burst_uses_the_latest_event(burst, final, caplog):
    native = Native(796, 960)
    nav, _ = _nav(native)
    for size in burst:
        _resize(nav, *size)
    assert nav._pending_resize.size == tuple(map(float, final))
    with caplog.at_level(logging.DEBUG, logger="gsp_datoviz.navigation"):
        native.frame(*final)
        assert nav.panel_rect == _expected_rect(native)
    assert not [r for r in caplog.records if "adopts solved target" in r.message]


def test_frame_solved_between_burst_events_does_not_satisfy_the_later_event():
    native = Native(796, 960)
    nav, _ = _nav(native)
    _resize(nav, 1000, 700)
    native.frame(1000, 700)
    _resize(nav, 1600, 1000)  # Newer event after that frame.
    before, after = _drag(nav, 1200, 500, 40.0, 1000)
    assert after == before and nav._refresh_panel_rect
    native.frame(1600, 1000)
    assert nav.panel_rect == _expected_rect(native)


def test_resize_during_a_held_drag_does_not_jump_and_the_next_press_works():
    native = Native(796, 960)
    nav, _ = _nav(native)
    _pointer(nav, PRESS, 400, 480, 960)
    _pointer(nav, DRAG, 420, 480, 960)
    held = nav.view.x_range
    assert held != (0.0, 10.0)
    _resize(nav, 1600, 1000)
    native.frame(1600, 1000)
    _pointer(nav, DRAG, 1200, 480, 1000)  # Button still held: far from the old position.
    assert nav.view.x_range == held
    _pointer(nav, RELEASE, 1200, 480, 1000)
    before, after = _drag(nav, 800, 500, 40.0, 1000)
    assert after != before


def test_view3d_gate_waits_for_the_solved_frame():
    native = Native(796, 960)
    renderer = native.renderer()
    view3d = View3D(
        id="view:p3",
        panel_id="panel:p",
        camera=Camera3D(eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)),
        projection=PerspectiveProjection3D(fov_y_degrees=60.0, near_far=(0.1, 20.0)),
    )
    nav = _DatovizLiveView3DNavigation(
        renderer=renderer,
        router=None,
        live_view="live",
        view3d=view3d,
        controller_id="nav:p3",
        layout_snapshot_id="layout:p3",
    )
    old = nav.panel_rect
    nav._drag_last_px, nav._drag_mode = (10.0, 10.0), "orbit"
    nav.handle_resize_event(SimpleNamespace(window_width=1600, window_height=1000))
    assert nav._drag_last_px is None and nav._drag_mode is None
    assert nav.panel_rect == old and nav._refresh_panel_rect
    native.frame(1600, 1000)
    assert nav.panel_rect == _expected_rect(native)
    assert not nav._refresh_panel_rect


def test_window_sized_without_a_resize_callback_refreshes_the_rect_at_the_next_press():
    native = Native(900, 300)  # Navigation created against the requested figure size.
    nav, _ = _nav(native)
    native.frame(796, 960)  # Tiling WM sized the window at map time; no resize callback.
    before, after = _drag(nav, 400, 480, 40.0, 960)
    assert nav.panel_rect == _expected_rect(native)
    assert before[0] - after[0] == pytest.approx(
        40.0 / native.rect().width * (before[1] - before[0])
    )


def test_gesture_start_keeps_the_cached_rect_while_the_snapshot_is_unsolved():
    native = Native(796, 960)
    nav, _ = _nav(native)
    cached = nav.panel_rect
    native.resolved.host_logical_width = 1600  # Resolved size moved; snapshot not solved yet.
    _pointer(nav, PRESS, 400, 480, 960)
    assert nav.panel_rect == cached


@pytest.mark.parametrize("hook", ["frame_navigation", "frame_resize"])
def test_gesture_start_refresh_leaves_the_frame_coordinated_rect_alone(hook):
    native = Native(900, 300)
    nav, renderer = _nav(native)
    coordinated = LogicalPixelRect(10.0, 20.0, 300.0, 200.0)
    nav._panel_rect = coordinated  # As installed by the coordinator's accept.
    setattr(renderer, hook, lambda *args: True)
    renderer.activate_panel = lambda panel_id: None
    native.frame(796, 960)
    nav._refresh_rect_at_gesture_start(
        NavigationPointerEvent(kind=NavigationPointerEventKind.BUTTON_PRESS, x_px=50.0, y_px=50.0)
    )
    assert nav._panel_rect == coordinated


def test_gesture_start_resolves_the_snapshot_once_per_render_serial():
    native = Native(796, 960)
    nav, renderer = _nav(native)
    calls = []
    snapshot = renderer.resolve_partial_layout_snapshot
    renderer.resolve_partial_layout_snapshot = lambda: calls.append(1) or snapshot()
    native.frame(796, 960)
    for _ in range(5):
        _pointer(nav, PRESS, 400, 480, 960)
        _pointer(nav, RELEASE, 400, 480, 960)
    assert len(calls) == 1
    native.frame(796, 960)
    _pointer(nav, PRESS, 400, 480, 960)
    assert len(calls) == 2
