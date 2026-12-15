"""Datoviz refuses serif/monospace TextVisual roles instead of drawing its sans face."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conformance.panel_clip_text_support import edge_text_scene
from gsp.protocol import ClipScope, FontRole


@pytest.mark.parametrize("role", [FontRole.SERIF, FontRole.MONOSPACE])
def test_serif_and_monospace_roles_are_refused(role: FontRole) -> None:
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
        with pytest.raises(DatovizV04Unsupported, match="font role"):
            session.render(scene)
