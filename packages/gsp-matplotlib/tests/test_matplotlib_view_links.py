"""GSP-SCENE-020/021 realized natively by Matplotlib tick parameters and limit callbacks."""

import matplotlib.pyplot as plt
from conformance.view_links_support import shared_x_scene
from gsp.backends import SessionRequest
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def _render(scene):
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    result.figure.canvas.draw()
    return session, result


def test_capabilities_are_native() -> None:
    caps = capability_snapshot()
    assert caps.layout_capability.view2d_links == "native"
    assert caps.axis_providers and all(p.supports_tick_visibility for p in caps.axis_providers)


def test_hidden_tick_labels_keep_tick_marks_and_free_their_space() -> None:
    session, result = _render(shared_x_scene())
    try:
        top = result.axes_for_panel("panel:top")
        bottom = result.axes_for_panel("panel:bottom")
        top_ticks = top.xaxis.get_major_ticks()
        assert top_ticks and all(t.tick1line.get_visible() for t in top_ticks)
        assert not any(t.label1.get_visible() for t in top_ticks)
        assert all(t.label1.get_visible() for t in bottom.xaxis.get_major_ticks())
        assert [t.get_text() for t in top.get_yticklabels()]  # y labels unaffected
    finally:
        plt.close(result.figure)
        session.close()


def test_linked_x_ranges_follow_each_other_but_y_stays() -> None:
    session, result = _render(shared_x_scene())
    try:
        top = result.axes_for_panel("panel:top")
        bottom = result.axes_for_panel("panel:bottom")
        bottom.set_xlim(2.0, 4.0)
        assert top.get_xlim() == (2.0, 4.0)
        top.set_xlim(1.0, 9.0)
        assert bottom.get_xlim() == (1.0, 9.0)
        assert top.get_ylim() == (-1.2, 1.2) and bottom.get_ylim() == (-2.5, 2.5)
    finally:
        plt.close(result.figure)
        session.close()


def test_unlinked_scene_keeps_ranges_independent() -> None:
    session, result = _render(shared_x_scene(linked=False))
    try:
        result.axes_for_panel("panel:bottom").set_xlim(2.0, 4.0)
        assert result.axes_for_panel("panel:top").get_xlim() == (0.0, 10.0)
    finally:
        plt.close(result.figure)
        session.close()
