"""Anchored legends in the Datoviz adapter: geometry, panel limits and clipping (no GPU)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from conformance.legend_support import legend_scene
from gsp.protocol import LegendFrame, LegendLocation
from gsp_datoviz import legends, native_api
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.legends import _TextMetrics, require_legend_in_panel, resolve_legend_box

PLOT = (60.0, 40.0, 400.0, 380.0)
METRICS = _TextMetrics((30.0, 50.0, 40.0), 0.0)


def _guide(location, anchor, **changes):
    return replace(legend_scene(location).legend_guides[0], anchor=anchor, **changes)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_upper_left_at_the_top_right_corner_sits_beside_the_plot(scale) -> None:
    guide = _guide(LegendLocation.UPPER_LEFT, (1.0, 0.0))
    box = resolve_legend_box(guide, PLOT, METRICS, scale)
    pad = guide.layout.border_axes_pad_px * scale
    assert box.x == pytest.approx(PLOT[0] + PLOT[2] + pad)
    assert box.y == pytest.approx(PLOT[1] + pad)


@pytest.mark.parametrize("location", list(LegendLocation))
def test_named_point_of_the_box_sits_at_the_anchor(location) -> None:
    guide = _guide(location, (0.4, 0.7))
    box = resolve_legend_box(guide, PLOT, METRICS, 1.0)
    pad = guide.layout.border_axes_pad_px
    fx, fy = location.fractions
    assert box.x + fx * box.width == pytest.approx(PLOT[0] + 0.4 * PLOT[2] + pad * (1 - 2 * fx))
    assert box.y + fy * box.height == pytest.approx(PLOT[1] + 0.7 * PLOT[3] + pad * (1 - 2 * fy))


def test_anchored_legend_must_fit_in_its_panel() -> None:
    guide = _guide(LegendLocation.UPPER_LEFT, (1.0, 0.0), frame=LegendFrame(edge_width_px=2.0))
    box = resolve_legend_box(guide, PLOT, METRICS, 1.0)
    right = box.x + box.width + 1.0  # Half of the frame edge lies outside the box.
    require_legend_in_panel(guide, box, (right, 480.0), 1.0)
    with pytest.raises(DatovizV04Unsupported, match="outside its panel"):
        require_legend_in_panel(guide, box, (right - 2.0, 480.0), 1.0)
    shadowed = replace(guide, frame=LegendFrame(edge_width_px=2.0, shadow_offset_px=3.0))
    with pytest.raises(DatovizV04Unsupported, match="3.0 px"):
        require_legend_in_panel(shadowed, box, (right, 480.0), 1.0)
    # Unanchored legends keep their previous behaviour.
    require_legend_in_panel(replace(guide, anchor=None), box, (10.0, 10.0), 1.0)


def test_refusal_comes_before_any_native_visual(monkeypatch) -> None:
    guide = _guide(LegendLocation.UPPER_LEFT, (1.0, 0.0))
    monkeypatch.setattr(legends, "_panel_local_rects", lambda dvz, panel: (PLOT, (470.0, 480.0)))
    monkeypatch.setattr(legends, "_measure", lambda *args, **kwargs: METRICS)
    for name in ("_add_triangles", "_add_path", "_add_marker", "_add_text"):
        monkeypatch.setattr(legends, name, lambda *args, **kwargs: pytest.fail("drew a part"))
    renderer = SimpleNamespace(dvz=None, panel=None, scene=None, _canvas_px_scale=lambda: 1.0)
    with pytest.raises(DatovizV04Unsupported, match="guide:legend"):
        legends.add_legend_guide(renderer, guide)


def test_legend_visuals_use_the_panel_scissor(monkeypatch) -> None:
    attached = []
    monkeypatch.setattr(
        native_api, "_visual_attach_desc", lambda dvz, **kwargs: SimpleNamespace(clip_rect=0)
    )
    monkeypatch.setattr(
        native_api, "_add_visual_to_panel", lambda dvz, panel, visual, desc: attached.append(desc)
    )
    dvz = SimpleNamespace(DVZ_VISUAL_CLIP_PANEL=1)
    legends._attach(SimpleNamespace(dvz=dvz, panel=None), object(), 5)
    assert attached[0].clip_rect == 1
