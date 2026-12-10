"""GSP-SCENE-022 multi-line panel titles on native Datoviz."""

from __future__ import annotations

import dataclasses
import os

import pytest
from conformance.view_links_support import shared_x_scene
from gsp.protocol import PanelTextGuide, PanelTextRole
from gsp_datoviz._state import DatovizV04Unsupported

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def _top_plot(text: str):  # type: ignore[no-untyped-def]
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    title = PanelTextGuide("title:top", "panel:top", PanelTextRole.TITLE, text)
    scene = dataclasses.replace(shared_x_scene(), panel_text_guides=(title,))
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        renderer.activate_panel("panel:top")
        return native_plot_rect(renderer.dvz, renderer.panel)


@native
def test_a_second_title_line_grows_the_band_by_one_line_advance() -> None:
    single = _top_plot("one")
    try:
        double = _top_plot("one\ntwo")
    except DatovizV04Unsupported as exc:
        assert "multi-line" in str(exc)
        pytest.skip("Datoviz wheel lacks multi-line panel titles")
    font_size = PanelTextGuide("t", "p", PanelTextRole.TITLE, "x").style.title_font_size_px
    advance = 1.2 * (font_size if font_size is not None else 18.0)
    assert single.height - double.height == pytest.approx(advance, abs=1.0)
    assert double.y - single.y == pytest.approx(advance, abs=1.0)
