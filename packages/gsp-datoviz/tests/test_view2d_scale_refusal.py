"""GSP-SCENE-029: the Datoviz adapter refuses View2D scales it does not realize."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    AxisScale,
    LayoutCapability,
    TransformDiagnosticCode,
    View2D,
)
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.session import DatovizSession

CODE = TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value


def _session(*advertised: str) -> SimpleNamespace:
    caps = SimpleNamespace(layout_capability=LayoutCapability(view2d_scales=advertised))
    return SimpleNamespace(capabilities=caps)


def _refuse(session: SimpleNamespace, *views: View2D) -> None:
    DatovizSession._refuse_unrealized_view2d_scales(session, views)


def _view(**scales: AxisScale) -> View2D:
    return View2D("view:a", "panel:a", x_range=(1.0, 100.0), y_range=(1.0, 10.0), **scales)


def test_linear_views_need_no_scale_capability():
    _refuse(_session(), _view(), _view())


@pytest.mark.parametrize(
    "scales",
    [
        {"y_scale": AxisScale.log()},
        {"x_scale": AxisScale.log(2.0, "mask")},
        {"x_scale": AxisScale.symlog()},
    ],
)
def test_nonlinear_views_are_refused_with_the_stable_code(scales):
    with pytest.raises(DatovizV04Unsupported, match=CODE):
        _refuse(_session(), _view(), _view(**scales))


def test_an_advertised_scale_is_accepted_and_others_still_refused():
    log_only = _session(AxisScale.log().capability)
    _refuse(log_only, _view(x_scale=AxisScale.log(), y_scale=AxisScale.log(2.0)))
    with pytest.raises(DatovizV04Unsupported, match="symlog"):
        _refuse(log_only, _view(x_scale=AxisScale.symlog()))


def test_advertised_scales_follow_the_runtime_probe():
    """Log needs the native scale probe; symlog also needs the minor-tick contract r2."""
    from gsp.protocol import VIEW2D_SCALE_LOG_CAPABILITY, VIEW2D_SCALE_SYMLOG_CAPABILITY
    from gsp_datoviz._axis_scales import auto_log_ticks_ready, symlog_ready
    from gsp_datoviz.capabilities import datoviz_v04_capability_snapshot

    datoviz = pytest.importorskip("datoviz")
    advertised = set(datoviz_v04_capability_snapshot(None).layout_capability.view2d_scales)
    assert advertised <= {VIEW2D_SCALE_LOG_CAPABILITY, VIEW2D_SCALE_SYMLOG_CAPABILITY}
    assert (VIEW2D_SCALE_LOG_CAPABILITY in advertised) == auto_log_ticks_ready(datoviz)
    assert (VIEW2D_SCALE_SYMLOG_CAPABILITY in advertised) == symlog_ready(datoviz)


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_render_draws_or_refuses_a_log_view_never_linear():
    from conformance.p038_support import single_panel_scene
    from gsp.backends import SessionRequest
    import datoviz
    from gsp.protocol import CanvasSize, CoordinateSpace, PointVisual
    from gsp_datoviz._axis_scales import auto_log_ticks_ready

    scene = single_panel_scene(
        id="scene:log-refusal",
        view2d=View2D(
            "view:axes",
            "panel:main",
            x_range=(1.0, 100.0),
            y_range=(0.0, 1.0),
            x_scale=AxisScale.log(),
        ),
        canvas_size=CanvasSize.reference_px(320, 240),
        visuals=(
            PointVisual(
                "visual:p",
                np.asarray([[10.0, 0.5]], dtype=np.float32),
                colors=np.asarray([[0, 0, 0, 255]], dtype=np.uint8),
                sizes=4,
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
    )
    with DatovizSession(request=SessionRequest()) as session:
        if auto_log_ticks_ready(datoviz):  # Native scales: the log view renders.
            session.render(scene).capture_png_bytes()
        else:
            with pytest.raises(DatovizV04Unsupported, match=CODE):
                session.render(scene)


def test_linear_scenes_do_not_consult_layout_capabilities():
    _refuse(SimpleNamespace(capabilities=object()), _view())
    with pytest.raises(DatovizV04Unsupported, match=CODE):
        _refuse(SimpleNamespace(capabilities=object()), _view(y_scale=AxisScale.log()))
