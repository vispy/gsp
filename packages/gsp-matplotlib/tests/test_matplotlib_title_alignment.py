"""GSP-SCENE-022 title alignment realized by Matplotlib title locations."""

import dataclasses

import matplotlib.pyplot as plt
from conformance.view_links_support import shared_x_scene
from gsp.backends import SessionRequest
from gsp.protocol import PanelTextGuide, PanelTextRole, TitleAlignment
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def test_left_centre_and_right_titles_use_matplotlib_locations() -> None:
    assert capability_snapshot().guide_layout_capability.panel_text_title_alignment
    titles = tuple(
        PanelTextGuide(f"title:{a.value}", "panel:top", PanelTextRole.TITLE, a.value, alignment=a)
        for a in TitleAlignment
    )
    scene = dataclasses.replace(shared_x_scene(), panel_text_guides=titles)
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    try:
        axes = result.axes_for_panel("panel:top")
        assert axes.title.get_text() == "center"
        assert axes._left_title.get_text() == "left"
        assert axes._right_title.get_text() == "right"
    finally:
        plt.close(result.figure)
        session.close()


def test_multi_line_titles_keep_their_lines() -> None:
    titles = (PanelTextGuide("title:ml", "panel:top", PanelTextRole.TITLE, "one\ntwo"),)
    scene = dataclasses.replace(shared_x_scene(), panel_text_guides=titles)
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    try:
        assert result.axes_for_panel("panel:top").title.get_text() == "one\ntwo"
    finally:
        plt.close(result.figure)
        session.close()
