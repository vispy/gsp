"""Explicit panel-title sizes are GSP canvas px, converted to Datoviz logical px once."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from gsp.protocol import PanelTextGuide, PanelTextGuideStyle, PanelTextRole
from gsp_datoviz._titles import add_panel_title


def _renderer(scale: float):  # type: ignore[no-untyped-def]
    calls: dict = {}

    def title(panel, desc):  # type: ignore[no-untyped-def]
        calls["gap"] = desc.contents.gap_px if hasattr(desc, "contents") else desc.gap_px
        return "title"

    def set_style(handle, style):  # type: ignore[no-untyped-def]
        calls["size"] = (style.contents if hasattr(style, "contents") else style).size_px
        return 0

    dvz = SimpleNamespace(
        dvz_panel_title_desc=lambda: SimpleNamespace(text=b"", gap_px=-1.0, title_flags=0),
        dvz_panel_title=title,
        dvz_text_style=lambda: SimpleNamespace(size_px=0.0, color=[0, 0, 0, 0], renderer=0),
        dvz_panel_title_set_style=set_style,
        DVZ_OK=0,
    )
    renderer = SimpleNamespace(
        dvz=dvz,
        panel="panel",
        figure=object(),
        panel_title_handles={},
        _scale_canvas_px=lambda value: float(value * scale),
        _native_theme_scale=lambda: 1.0,
    )
    return renderer, calls


@pytest.mark.parametrize("scale", [1.0, 2.0, 0.5])
def test_explicit_title_size_and_gap_follow_the_canvas_scale(monkeypatch, scale) -> None:
    import gsp_datoviz.native_api as native_api
    import gsp_datoviz.text as text

    monkeypatch.setattr(native_api, "_ctypes_pointer_arg", lambda value: value)
    monkeypatch.setattr(native_api, "_require_datoviz_success", lambda result, message: None)
    monkeypatch.setattr(text, "_text_renderer_value", lambda dvz: 0)
    renderer, calls = _renderer(scale)
    style = PanelTextGuideStyle(title_font_size_px=20.0, guide_margin_px=6.0)
    guide = PanelTextGuide("title:a", "panel:a", PanelTextRole.TITLE, "Title", style=style)
    add_panel_title(renderer, guide, None)
    assert calls["size"] == pytest.approx(20.0 * scale)
    assert calls["gap"] == pytest.approx(6.0 * scale)
