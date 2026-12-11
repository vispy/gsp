"""GSP-VIEW-013: View2D.plot_background_rgba."""

import pytest
from gsp.protocol import LayoutCapability, View2D


def test_plot_background_validates_and_defaults_to_none():
    assert View2D("v", "p").plot_background_rgba is None
    view = View2D("v", "p", plot_background_rgba=(1, 0.5, 0, 1))
    assert view.plot_background_rgba == (1.0, 0.5, 0.0, 1.0)
    for bad in ((1, 0, 0), (2, 0, 0, 1), (True, 0, 0, 1), (float("nan"), 0, 0, 1)):
        with pytest.raises(ValueError, match="plot_background_rgba"):
            View2D("v", "p", plot_background_rgba=bad)


def test_plot_background_capability_values():
    assert LayoutCapability().view2d_plot_background == "unsupported"
    assert LayoutCapability(view2d_plot_background="opaque").view2d_plot_background == "opaque"
    with pytest.raises(ValueError, match="view2d_plot_background"):
        LayoutCapability(view2d_plot_background="yes")
