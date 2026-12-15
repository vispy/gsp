"""GSP-SCENE-019 fixed data aspect lowered onto native Datoviz panel geometry."""

from io import BytesIO
import os

import numpy as np
import pytest
from conformance.fixed_aspect_support import fixed_aspect_scene
from gsp.protocol import AspectAdjustable, AspectPolicy
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def test_capability_is_adapted_only_with_the_native_apis() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.layout_capability.view2d_fixed_aspect == "adapted"
    bare = gsp_capability_snapshot_from_datoviz(None, dvz=None)
    assert bare.layout_capability.view2d_fixed_aspect == "unsupported"


def _circle_bbox(png: bytes) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the blue circle stroke in a capture."""
    from PIL import Image

    rgba = np.asarray(Image.open(BytesIO(png)).convert("RGBA")).astype(int)
    r, g, b = rgba[..., 0], rgba[..., 1], rgba[..., 2]
    ys, xs = np.nonzero((b > 140) & (r < 110) & (b - r > 60) & (b - g > 20))
    assert len(xs) > 100, "circle stroke not found in the capture"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _render(scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        plot = native_plot_rect(renderer.dvz, renderer.panel)
        png = renderer.capture_png_bytes()
        shown = session.view2d_snapshot()[0]
        assert any(d.startswith("view2d_fixed_aspect_adapted") for d in session.diagnostics)
    return plot, png, shown


@native
@pytest.mark.parametrize("data_aspect", [1.0, 0.5])
def test_native_box_plot_rect_has_the_data_aspect(data_aspect: float) -> None:
    plot, png, shown = _render(fixed_aspect_scene(data_aspect=data_aspect))
    assert plot.height == pytest.approx(data_aspect * plot.width, abs=1.0)
    assert shown.x_range == (-3.0, 3.0) and shown.y_range == (-3.0, 3.0)
    x0, y0, x1, y1 = _circle_bbox(png)
    # The circle spans the whole plot: its captured extent is the aspect-true plot box.
    assert (y1 - y0) == pytest.approx(data_aspect * (x1 - x0), abs=3.0)
    assert (x0 + x1) / 2 == pytest.approx(plot.x + plot.width / 2, abs=2.0)


@native
def test_native_box_anchor_moves_the_plot_left() -> None:
    centred, _, _ = _render(fixed_aspect_scene())
    left, _, _ = _render(fixed_aspect_scene(anchor=(0.0, 0.5)))
    assert left.width == pytest.approx(centred.width, abs=1.0)
    assert left.x < centred.x - 20.0


@native
def test_native_datalim_expands_limits_and_keeps_the_circle_round() -> None:
    plot, png, shown = _render(fixed_aspect_scene(AspectAdjustable.DATALIM))
    assert shown.y_range == (-3.0, 3.0)
    x0, x1 = shown.x_range
    assert x0 < -3.0 and x1 > 3.0 and x0 == pytest.approx(-x1)
    assert plot.height / 6.0 == pytest.approx(plot.width / (x1 - x0), rel=1e-3)
    cx0, cy0, cx1, cy1 = _circle_bbox(png)
    assert cy1 - cy0 == pytest.approx(cx1 - cx0, abs=3.0)


def test_retained_update_of_fixed_aspect_view_is_refused(monkeypatch) -> None:
    from gsp_datoviz import retained

    scene = fixed_aspect_scene()
    monkeypatch.setattr(retained, "target", lambda session, scene_id: (scene, object()))
    with pytest.raises(ValueError, match="GSP_VIEW2D_ASPECT_UNSUPPORTED"):
        retained.update(object(), scene, 0, scene.id)  # type: ignore[arg-type]
    assert scene.views2d[0].aspect_policy is AspectPolicy.EQUAL
