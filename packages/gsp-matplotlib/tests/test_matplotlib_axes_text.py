"""GSP-SCENE-023 AXES text realized with Matplotlib transAxes."""

import matplotlib.pyplot as plt
import numpy as np
from conformance.axes_text_support import FRACTIONS, LABELS, axes_text_scene
from gsp.backends import SessionRequest
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession


def test_axes_text_stays_at_plot_fractions_under_navigation() -> None:
    assert capability_snapshot().layout_capability.axes_text
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(axes_text_scene())
    try:
        axes = result.axes_for_panel("panel:top")
        texts = {t.get_text(): t for t in axes.texts}
        assert set(LABELS) <= set(texts)
        for label, fraction in zip(LABELS, FRACTIONS):
            artist = texts[label]
            assert artist.get_transform() is axes.transAxes
            assert np.allclose(artist.get_position(), fraction)
        before = texts[LABELS[0]].get_window_extent().bounds
        axes.set_xlim(3.0, 4.0)
        axes.set_ylim(-0.1, 0.1)
        assert np.allclose(texts[LABELS[0]].get_window_extent().bounds, before)
    finally:
        plt.close(result.figure)
        session.close()
