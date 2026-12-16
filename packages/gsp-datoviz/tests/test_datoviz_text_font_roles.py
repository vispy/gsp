"""Check availability of generic text faces before drawing."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conformance.panel_clip_text_support import edge_text_scene
from gsp.protocol import ClipScope, FontRole


@pytest.mark.parametrize("role", [FontRole.SERIF, FontRole.MONOSPACE])
def test_generic_font_roles_follow_advertised_support(role: FontRole) -> None:
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession
    from gsp_datoviz.visual_lowering import DatovizV04Unsupported

    pytest.importorskip("datoviz")
    scene = edge_text_scene(ClipScope.PLOT)
    scene = replace(
        scene,
        visuals=tuple(
            replace(v, font_role=role) if v.id == "visual:text" else v for v in scene.visuals
        ),
    )
    with DatovizSession(request=SessionRequest()) as session:
        if session.capabilities.supports_extension(f"textvisual.font.{role.value}.v1"):
            session.render(scene)
        else:
            with pytest.raises(DatovizV04Unsupported, match="font role"):
                session.render(scene)


def test_generic_font_reuse_and_missing_api():
    from types import SimpleNamespace
    from gsp_datoviz._font_roles import text_font
    from gsp_datoviz._state import DatovizV04Unsupported

    renderer = SimpleNamespace(scene=object(), dvz=SimpleNamespace())
    with pytest.raises(DatovizV04Unsupported):
        text_font(renderer, "monospace")
    dvz = pytest.importorskip("datoviz")
    calls = []
    renderer.dvz = SimpleNamespace(
        DvzTextStyle=dvz.DvzTextStyle,
        DvzFontDesc=dvz.DvzFontDesc,
        dvz_font=lambda scene, desc: calls.append(scene) or 42,
    )
    assert text_font(renderer, "monospace") == text_font(renderer, "monospace") == 42
    assert calls == [renderer.scene]
