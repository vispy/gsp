"""Optional title rendering must preserve resolved plot placement."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from conformance.p038_support import resolved_single_panel_fixture
from gsp.protocol import (
    LogicalPixelRect,
    PanelTextGuide,
    PanelTextRole,
    PixelOrigin,
    RenderTarget,
    ResolvedGuideBox,
)
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz._titles import add_panel_title, title_api_ready


def _renderer() -> Any:
    def panel(figure: Any, desc: Any) -> Any:
        return desc

    dvz = SimpleNamespace(
        dvz_panel_desc=lambda: SimpleNamespace(x=0, y=0, width=0, height=0),
        dvz_panel=panel,
        dvz_panel_title_desc=lambda: SimpleNamespace(text=None, gap_px=6),
        dvz_panel_title=lambda panel, desc: (panel, desc.text, desc.gap_px),
        dvz_panel_title_set_style=lambda title, style: 0,
        dvz_text_style=lambda: SimpleNamespace(size_px=18, color=[255] * 4),
    )
    return SimpleNamespace(dvz=dvz, panel=object(), figure=object(), panel_title_handles={})


def _guide() -> PanelTextGuide:
    return PanelTextGuide("guide:title", "panel:main", PanelTextRole.TITLE, "Measured signal")


def test_title_probe_keeps_rc3_optional() -> None:
    assert not title_api_ready(None)
    assert not title_api_ready(SimpleNamespace())
    assert title_api_ready(_renderer().dvz)


def test_unconsumed_title_uses_existing_panel_and_copies_utf8() -> None:
    renderer = _renderer()
    add_panel_title(renderer, _guide(), None)
    panel, title = renderer.panel_title_handles["guide:title"]
    assert panel is renderer.panel
    assert title[1:] == (b"Measured signal", 6)


@pytest.mark.parametrize("origin", [PixelOrigin.TOP_LEFT, PixelOrigin.BOTTOM_LEFT])
def test_consumed_title_uses_separate_panel_without_moving_plot(origin: PixelOrigin) -> None:
    renderer = _renderer()
    original_panel = renderer.panel
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:title",
        render_target=RenderTarget(800, 600, pixel_origin=origin),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 72, 620, 462),
    )
    y = 15 if origin is PixelOrigin.TOP_LEFT else 565
    box = ResolvedGuideBox("guide:title", "title", LogicalPixelRect(300, y, 200, 20))
    layout = replace(layout, panels=(replace(layout.only_panel(), title_boxes=(box,)),))
    add_panel_title(renderer, _guide(), layout)
    panel, title = renderer.panel_title_handles["guide:title"]
    assert renderer.panel is original_panel
    assert panel is not original_panel
    assert (panel.x, panel.y, panel.width) == pytest.approx((0, 15 / 600, 1))
    assert title[2] == 0
    assert layout.only_panel().plot_rect_px == LogicalPixelRect(100, 72, 620, 462)


def test_missing_consumed_title_box_fails_explicitly() -> None:
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:title",
        render_target=RenderTarget(800, 600),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 72, 620, 462),
    )
    with pytest.raises(DatovizV04Unsupported, match="matching title box"):
        add_panel_title(_renderer(), _guide(), layout)


def test_title_capability_is_adapted_without_query_or_strict_layout_claims() -> None:
    from gsp_datoviz.capabilities import datoviz_v04_capability_snapshot

    caps = datoviz_v04_capability_snapshot(_renderer().dvz)
    assert caps.guide_layout_capability.panel_text_title == "adapted"
    assert not caps.guide_layout_capability.panel_text_query
    assert not caps.layout_capability.layout_strict


@pytest.mark.parametrize("origin", [PixelOrigin.TOP_LEFT, PixelOrigin.BOTTOM_LEFT])
@pytest.mark.parametrize("y", [-0.15625, -0.5, -0.6])
def test_consumed_title_snap_only_for_subpixel_top_overhang(origin, y):
    renderer = _renderer()
    layout = resolved_single_panel_fixture(
        snapshot_id="layout:rounded",
        render_target=RenderTarget(800, 600, pixel_origin=origin),
        panel_rect_px=LogicalPixelRect(0, 0, 800, 600),
        plot_rect_px=LogicalPixelRect(100, 72, 620, 462),
    )
    box_y = y if origin is PixelOrigin.TOP_LEFT else 600 - 16 - y
    box = ResolvedGuideBox("guide:title", "title", LogicalPixelRect(300, box_y, 200, 16))
    layout = replace(layout, panels=(replace(layout.only_panel(), title_boxes=(box,)),))
    if y < -0.5:
        with pytest.raises(DatovizV04Unsupported, match="outside the canvas"):
            add_panel_title(renderer, _guide(), layout)
        return
    add_panel_title(renderer, _guide(), layout)
    panel, _ = renderer.panel_title_handles["guide:title"]
    assert panel.y == 0
    assert layout.only_panel().plot_rect_px == LogicalPixelRect(100, 72, 620, 462)
