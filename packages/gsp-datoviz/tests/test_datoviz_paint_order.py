"""GSP-SCENE-031: Datoviz realizes 2D painter order with the panel SOURCE paint order."""

from __future__ import annotations

import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    SCENE_PAINT_ORDER_2D_CAPABILITY,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    MarkerShape,
    MarkerVisual,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_datoviz._paint_order import paint_order_ready, set_source_paint_order
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)

RED_HALF = (255, 0, 0, 128)
BLUE = (0, 0, 255, 255)


def _fake_dvz(result=0, current=0):
    calls = []
    state = {"order": current}

    def set_order(panel, value):
        calls.append((panel, value))
        state["order"] = value
        return result

    dvz = SimpleNamespace(
        DVZ_PANEL_PAINT_ORDER_PHASED=0,
        DVZ_PANEL_PAINT_ORDER_SOURCE=1,
        dvz_panel_set_paint_order=set_order,
        dvz_panel_paint_order=lambda panel: state["order"],
    )
    return dvz, calls


def test_probe_needs_both_symbols():
    dvz, _ = _fake_dvz()
    assert paint_order_ready(dvz)
    assert not paint_order_ready(None)
    assert not paint_order_ready(SimpleNamespace(dvz_panel_set_paint_order=lambda p, v: 0))


def test_source_is_set_once_and_older_runtimes_are_left_phased():
    dvz, calls = _fake_dvz()
    assert set_source_paint_order(dvz, "panel")
    assert set_source_paint_order(dvz, "panel")  # navigation: no second frame-plan request
    assert calls == [("panel", 1)]
    assert not set_source_paint_order(SimpleNamespace(), "panel")


def test_native_errors_are_not_ignored():
    dvz, _ = _fake_dvz(result=1)
    with pytest.raises(DatovizV04Unsupported, match="SOURCE paint order"):
        set_source_paint_order(dvz, "panel")


def test_capability_follows_the_runtime_api():

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.supports_extension(SCENE_PAINT_ORDER_2D_CAPABILITY) == paint_order_ready(datoviz)


def _rect(visual_id: str, x0: float, x1: float, rgba: tuple[int, ...]) -> PrimitiveVisual:
    positions = np.asarray(
        [[x0, 0.2], [x1, 0.2], [x1, 0.8], [x0, 0.2], [x1, 0.8], [x0, 0.8]], dtype=np.float64
    )
    colors = np.tile(np.asarray(rgba, dtype=np.uint8), (6, 1))
    return PrimitiveVisual(visual_id, PrimitiveTopology.TRIANGLE_LIST, positions, colors)


def _scene(visuals) -> Scene:
    view = View2D("view:main", "panel:main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    return Scene(
        "scene:paint-order",
        (Panel("panel:main"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=tuple(visuals),
        views2d=(view,),
        attachments=tuple(VisualAttachment(v.id, "panel:main", view.id) for v in visuals),
        canvas_size=CanvasSize.pixel_exact(200, 100),
    )


def _render(visuals) -> np.ndarray:
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        png = session.render(_scene(visuals)).capture_png_bytes()
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(float)


def _px(rgba: np.ndarray, fx: float, fy: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    return rgba[int(fy * h), int(fx * w), :3]


def _over(src: tuple[int, ...], dst: tuple[float, ...]) -> np.ndarray:
    # LEGACY_SRGB_BLEND (gsp-datoviz default for 2D): blend on encoded values.
    a = src[3] / 255.0
    return a * np.asarray(src[:3], float) + (1.0 - a) * np.asarray(dst[:3], float)


@native
def test_opaque_after_translucent_covers_it_and_the_reverse_tints():
    import datoviz

    if not paint_order_ready(datoviz):
        pytest.skip("Datoviz wheel lacks the panel paint order")
    white = (255.0, 255.0, 255.0)
    translucent_first = _render(
        [_rect("visual:a", 0.1, 0.6, RED_HALF), _rect("visual:b", 0.4, 0.9, BLUE)]
    )
    opaque_first = _render(
        [_rect("visual:b", 0.4, 0.9, BLUE), _rect("visual:a", 0.1, 0.6, RED_HALF)]
    )
    # Overlap x in [0.4, 0.6]: the later visual wins, whatever its alpha (Agg order).
    assert np.allclose(_px(translucent_first, 0.5, 0.5), BLUE[:3], atol=2)
    assert np.allclose(_px(opaque_first, 0.5, 0.5), _over(RED_HALF, BLUE), atol=2)
    # Outside the overlap each rectangle keeps its own colour over the white panel.
    for rgba in (translucent_first, opaque_first):
        assert np.allclose(_px(rgba, 0.2, 0.5), _over(RED_HALF, white), atol=2)
        assert np.allclose(_px(rgba, 0.8, 0.5), BLUE[:3], atol=2)


@native
def test_mixed_families_keep_attachment_order():
    import datoviz

    if not paint_order_ready(datoviz):
        pytest.skip("Datoviz wheel lacks the panel paint order")
    line = PathVisual(
        "visual:line",
        np.asarray([[0.0, 0.5], [1.0, 0.5]]),
        (2,),
        np.asarray([BLUE], dtype=np.uint8),
        12.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    marker = MarkerVisual(
        "visual:marker",
        np.asarray([[0.75, 0.5]]),
        MarkerShape.SQUARE,
        np.asarray([RED_HALF], dtype=np.uint8),
        40.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    fill = _rect("visual:fill", 0.1, 0.4, RED_HALF)
    under = _render([fill, line, marker])  # opaque line over the fill, marker over the line
    over = _render([line, fill])  # translucent fill over the line
    assert np.allclose(_px(under, 0.25, 0.5), BLUE[:3], atol=2)
    assert np.allclose(_px(under, 0.75, 0.5), _over(RED_HALF, BLUE), atol=3)
    assert np.allclose(_px(over, 0.25, 0.5), _over(RED_HALF, BLUE), atol=2)


@native
def test_phased_control_paints_opaque_first(monkeypatch):
    """Negative control: without SOURCE the translucent fill tints the later opaque one."""
    import datoviz
    import gsp_datoviz._paint_order as paint_order

    if not paint_order_ready(datoviz):
        pytest.skip("Datoviz wheel lacks the panel paint order")
    monkeypatch.setattr(paint_order, "set_source_paint_order", lambda dvz, panel: False)
    phased = _render([_rect("visual:a", 0.1, 0.6, RED_HALF), _rect("visual:b", 0.4, 0.9, BLUE)])
    assert not np.allclose(_px(phased, 0.5, 0.5), BLUE[:3], atol=2)
