"""Native infinite lines: private capability, attach and the committed-state check (A1)."""

import os

import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    INFINITE_LINE_CAPABILITY,
    CanvasSize,
    CoordinateSpace,
    InfiniteLineSpace,
    InfiniteLineSpec,
    PathVisual,
    View2D,
    infinite_line_segment,
)
from gsp_datoviz.capabilities import _infinite_line_ready
from gsp_datoviz.session import DatovizSession


def test_missing_infinite_line_api_defaults_to_no_capability():
    assert not _infinite_line_ready(object())


def _scene(spec, view, positions=None):
    if positions is None:
        _, start, stop = infinite_line_segment(spec, view.x_range, view.y_range)
        positions = [start, stop]
    path = PathVisual(
        "line:inf",
        np.asarray(positions, np.float64),
        (2,),
        np.array([[240, 20, 20, 255]], np.uint8),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
        infinite_line=spec,
    )
    return single_panel_scene(
        id="scene:inf", view2d=view, visuals=(path,), canvas_size=CanvasSize.pixel_exact(480, 360)
    )


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
@pytest.mark.parametrize(
    "spec",
    [
        InfiniteLineSpec((0.0, 0.5), slope=0.25),
        InfiniteLineSpec((0.0, 0.5), slope=0.0),
        InfiniteLineSpec((2.0, 0.0), through=(2.0, 1.0)),
        InfiniteLineSpec((0.1, 0.2), InfiniteLineSpace.PLOT_FRACTION, through=(0.9, 0.7)),
        InfiniteLineSpec((0.123, 0.0), InfiniteLineSpace.PLOT_FRACTION, slope=0.5),
    ],
)
def test_native_infinite_line_committed_state(spec):
    view = View2D("view:ref", "panel:main", x_range=(-10.0, 10.0), y_range=(-0.05, 1.05))
    with DatovizSession(request=SessionRequest()) as session:
        if INFINITE_LINE_CAPABILITY not in session.capabilities.extensions:
            pytest.skip("native infinite lines unavailable")
        renderer = session.render(_scene(spec, view))
        state = renderer.infinite_line_states["line:inf"]
        assert state["status"] == 1 and state["generation"] >= 1
        assert state["view_x"] == (-10.0, 10.0) and state["view_y"] == (-0.05, 1.05)
        assert state["worst_ratio"] <= 1
        if spec.space is InfiniteLineSpace.DATA:
            assert state["worst_ratio"] == 0
        png = bytes(session.capture())
        assert png.startswith(b"\x89PNG")
        committed = renderer.infinite_line_states["line:inf"]
        assert committed["committed_generation"] >= 1
        assert committed["committed_worst_ratio"] <= 1


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_infinite_line_fails_stale_after_view_change():
    from gsp_datoviz._state import DatovizV04Unsupported

    spec = InfiniteLineSpec((0.0, 0.5), slope=0.25)
    view = View2D("view:ref", "panel:main", x_range=(-10.0, 10.0), y_range=(-0.05, 1.05))
    with DatovizSession(request=SessionRequest()) as session:
        if INFINITE_LINE_CAPABILITY not in session.capabilities.extensions:
            pytest.skip("native infinite lines unavailable")
        renderer = session.render(_scene(spec, view))
        assert renderer.dvz.dvz_panel_set_domain_at(renderer.panel, 0, 0, -1.0, 3.0) == 0
        with pytest.raises(DatovizV04Unsupported, match="infinite_line_stale"):
            session.capture()


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_infinite_line_ill_conditioned_edge_anchor_refuses():
    from gsp_datoviz._state import DatovizV04Unsupported

    # Matplotlib's witness for a corner anchor (see gsp-core segment_matches): ill-conditioned.
    spec = InfiniteLineSpec((1.0, 0.0), InfiniteLineSpace.PLOT_FRACTION, slope=0.5)
    view = View2D("view:ref", "panel:main", x_range=(-3.3, 0.7), y_range=(123.456, 789.012))
    witness = [[0.6999999999999718, 123.456], [0.7, 123.45600000000002]]
    with DatovizSession(request=SessionRequest()) as session:
        if INFINITE_LINE_CAPABILITY not in session.capabilities.extensions:
            pytest.skip("native infinite lines unavailable")
        with pytest.raises((DatovizV04Unsupported, ValueError)):
            session.render(_scene(spec, view, witness))
