"""GSP-SCENE-037 lowering: grid lines placed in the native SOURCE paint order."""

from __future__ import annotations

import ctypes
import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PrimitiveTopology,
    PrimitiveVisual,
    TextVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_datoviz._grid_order import (
    apply_grid_paint,
    grid_band,
    grid_order_ready,
    native_grid_cuts,
    panel_grid_cuts,
    require_grid_orders,
)
from gsp_datoviz._state import DatovizV04Unsupported

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)

GRID_STYLE = AxisGuideStyle(grid_rgba=(1.0, 1.0, 1.0, 1.0), grid_width_px=3.0)


def _rect(visual_id: str) -> PrimitiveVisual:
    positions = np.asarray(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 1.0], [0.0, 0.0], [10.0, 1.0], [0.0, 1.0]],
        dtype=np.float64,
    )
    colors = np.tile(np.asarray((0, 0, 255, 255), dtype=np.uint8), (6, 1))
    return PrimitiveVisual(visual_id, PrimitiveTopology.TRIANGLE_LIST, positions, colors)


def _scene(x_order=None, y_order=None, visuals=None, z_orders=None) -> Scene:
    view = View2D("view:a", "panel:a", x_range=(0.0, 10.0), y_range=(0.0, 1.0))
    visuals = visuals if visuals is not None else (_rect("rect"),)
    z_orders = z_orders or [0] * len(visuals)
    return Scene(
        "scene:grid-order",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        visuals=tuple(visuals),
        views2d=(view,),
        attachments=tuple(
            VisualAttachment(v.id, "panel:a", view.id, z_order=z)
            for v, z in zip(visuals, z_orders, strict=True)
        ),
        axis_guides=(
            AxisGuide(
                "g:x",
                view.id,
                AxisDimension.X,
                AxisSide.BOTTOM,
                grid_visible=True,
                style=GRID_STYLE,
                grid_z_order=x_order,
            ),
            AxisGuide(
                "g:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                grid_visible=True,
                style=GRID_STYLE,
                grid_z_order=y_order,
            ),
        ),
        canvas_size=CanvasSize.pixel_exact(400, 300),
    )


class _Desc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mode", ctypes.c_int),
        ("z_layer", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class _State(ctypes.Structure):
    _fields_ = [("requested", _Desc), ("effective", ctypes.c_bool)]


def _fake_dvz(result=0, effective=True):
    calls = []

    def set_paint(axis, desc_ref):
        desc = ctypes.cast(desc_ref, ctypes.POINTER(_Desc)).contents
        calls.append((axis, desc.mode, desc.z_layer))
        return result

    def state(axis, out_ref):
        ctypes.cast(out_ref, ctypes.POINTER(_State)).contents.effective = effective
        return True

    dvz = SimpleNamespace(
        DVZ_GRID_PAINT_ORDERED=1,
        DvzGridPaintState=_State,
        dvz_grid_paint_desc=_Desc,
        dvz_axis_set_grid_paint=set_paint,
        dvz_axis_grid_paint_state=state,
        dvz_panel_set_paint_order=lambda panel, value: 0,
        dvz_panel_paint_order=lambda panel: 1,
    )
    return dvz, calls


def test_bands_put_each_attachment_on_its_side_of_every_placed_grid():
    cuts = (0, 3)
    assert [grid_band(cuts, z) for z in (-2, 0, 1, 3, 4)] == [0, 0, 1, 1, 2]
    assert grid_band((), 7) == 0  # no placed grid: every visual keeps z-layer 0


def test_cuts_skip_hidden_and_default_grids():
    assert panel_grid_cuts(_scene(), "panel:a") == ()
    assert panel_grid_cuts(_scene(x_order=2, y_order=0), "panel:a") == (0, 2)
    assert panel_grid_cuts(_scene(x_order=1, y_order=1), "panel:a") == (1,)


def test_placement_is_refused_without_the_native_api():
    require_grid_orders(SimpleNamespace(), _scene())
    with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_GRID_ORDER_UNSUPPORTED"):
        require_grid_orders(SimpleNamespace(), _scene(x_order=0))
    dvz, _ = _fake_dvz()
    assert grid_order_ready(dvz)
    require_grid_orders(dvz, _scene(x_order=0))


def test_old_runtime_accepts_only_cuts_below_every_attachment():
    old = SimpleNamespace()
    scene = _scene(x_order=-2, y_order=-1)
    diagnostics = require_grid_orders(old, scene)
    assert len(diagnostics) == 2
    assert all("grid_order_equivalent_below" in item for item in diagnostics)
    assert all("supports_grid_z_order=False" in item for item in diagnostics)
    assert "grid_z_order=-2" in diagnostics[0]
    assert "grid_z_order=-1" in diagnostics[1]
    assert native_grid_cuts(old, scene, "panel:a") == ()
    for guide in scene.axis_guides:
        # No missing ordered-grid symbol is needed; both data and grids keep
        # their original native bands, rather than shifting data above cut bands.
        apply_grid_paint(old, "unused", guide, ())
    with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_GRID_ORDER_UNSUPPORTED"):
        require_grid_orders(old, _scene(x_order=-2, y_order=0))


def test_modern_runtime_reports_the_requested_guide_cut_and_capability():
    dvz, _ = _fake_dvz()
    scene = _scene(x_order=0)
    diagnostics = require_grid_orders(dvz, scene)
    assert len(diagnostics) == 1
    assert "grid_order_applied" in diagnostics[0]
    assert "grid_z_order=0" in diagnostics[0]
    assert "supports_grid_z_order=True" in diagnostics[0]
    assert native_grid_cuts(dvz, scene, "panel:a") == (0,)


@native
def test_old_runtime_equivalent_below_keeps_the_default_pixels(monkeypatch):
    import datoviz
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    baseline = _render(_scene())
    monkeypatch.setattr(datoviz, "dvz_axis_set_grid_paint", None)
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(_scene(x_order=-2, y_order=-1))
        png = renderer.capture_png_bytes()
        actual = np.asarray(Image.open(io.BytesIO(png)))
        assert np.array_equal(actual[:, :, :3], np.asarray(baseline))
        diagnostics = session.diagnostics
        assert sum("grid_order_equivalent_below" in item for item in diagnostics) == 2


def test_a_grid_above_overlay_text_is_refused():
    dvz, _ = _fake_dvz()
    text = TextVisual("label", ("a",), np.asarray([[1.0, 0.5]]), CoordinateSpace.DATA)
    scene = _scene(x_order=0, visuals=(_rect("rect"), text), z_orders=[0, 5])
    require_grid_orders(dvz, scene)  # the text draws after the grid, as natively
    scene = _scene(x_order=5, visuals=(_rect("rect"), text), z_orders=[0, 5])
    with pytest.raises(DatovizV04Unsupported, match="above TextVisual label"):
        require_grid_orders(dvz, scene)


def test_each_placed_axis_gets_the_ordered_mode_at_its_band():
    dvz, calls = _fake_dvz()
    x, y = _scene(x_order=4, y_order=1).axis_guides
    apply_grid_paint(dvz, "x-axis", x, (1, 4))
    apply_grid_paint(dvz, "y-axis", y, (1, 4))
    apply_grid_paint(dvz, "unused", _scene().axis_guides[0], (1, 4))
    assert calls == [("x-axis", 1, 1), ("y-axis", 1, 0)]


def test_rejected_or_ineffective_placements_are_refused():
    x = _scene(x_order=0).axis_guides[0]
    dvz, _ = _fake_dvz(result=1)
    with pytest.raises(DatovizV04Unsupported, match="rejected the grid placement"):
        apply_grid_paint(dvz, "axis", x, (0,))
    dvz, _ = _fake_dvz(effective=False)
    with pytest.raises(DatovizV04Unsupported, match="does not honour"):
        apply_grid_paint(dvz, "axis", x, (0,))


def test_capability_follows_the_runtime_api():
    from gsp_datoviz.capabilities import datoviz_v04_axis_provider_capability

    datoviz = pytest.importorskip("datoviz")
    capability = datoviz_v04_axis_provider_capability(datoviz)
    assert capability.supports_grid_z_order == grid_order_ready(datoviz)


def _render(scene: Scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    session = DatovizSession(request=SessionRequest())
    try:
        png = session.render(scene).capture_png_bytes()
    finally:
        session.close()
    return Image.open(io.BytesIO(bytes(png))).convert("RGB")


def _white_in_row(image) -> int:
    """White grid pixels across the blue plot area, on its middle row."""
    row = [image.getpixel((x, image.height // 2)) for x in range(image.width)]
    blue = [x for x, p in enumerate(row) if p[2] > 200 and p[0] < 60]
    return sum(1 for x in range(blue[0], blue[-1]) if min(row[x]) > 220)


@native
def test_native_placed_grid_draws_over_the_data_below_it():
    import datoviz

    if not grid_order_ready(datoviz):
        pytest.skip("Datoviz wheel predates dvz_axis_set_grid_paint")
    below = _render(_scene())
    above = _render(_scene(x_order=0, y_order=0))
    under_later = _render(_scene(x_order=-1, y_order=-1))
    assert _white_in_row(below) == 0  # default: the opaque rectangle covers the grid
    assert _white_in_row(above) >= 6  # placed after z_order 0: x grid lines on top
    assert _white_in_row(under_later) == 0  # placed before z_order 0: covered again
