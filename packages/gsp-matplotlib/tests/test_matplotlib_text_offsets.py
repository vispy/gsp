"""GSP-VIS-020 Matplotlib realization: display-plane logical-pixel text offsets."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from gsp.protocol import (
    TEXT_VISUAL_PIXEL_OFFSET_CAPABILITY,
    CoordinateSpace,
    TextVisual,
    View2D,
)
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.protocol_renderer import render_text_visual


def _visual(offset: np.ndarray | None, rotation: float = 0.0) -> TextVisual:
    return TextVisual(
        id="visual:text",
        texts=("a", "b"),
        positions=np.array([[0.25, 0.5], [0.75, 0.5]]),
        coordinate_space=CoordinateSpace.DATA,
        rotation_rad=rotation,
        offset_px=offset,
    )


def test_capability_is_advertised() -> None:
    assert TEXT_VISUAL_PIXEL_OFFSET_CAPABILITY in capability_snapshot().view3d_capabilities


@pytest.mark.parametrize("rotation", [0.0, np.pi / 3])
def test_offset_shifts_anchor_on_screen_unrotated(rotation: float) -> None:
    view = View2D("view", "panel", (0.0, 1.0), (0.0, 1.0))
    fig, ax = plt.subplots(dpi=100)
    try:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        base = render_text_visual(ax, _visual(None, rotation), view=view)
        moved = render_text_visual(
            ax, _visual(np.array([[12.0, -6.0], [0.0, 0.0]]), rotation), view=view
        )
        fig.canvas.draw()
        start = base[0].get_transform().transform(base[0].get_position())
        end = moved[0].get_transform().transform(moved[0].get_position())
        scale = fig.dpi / 100.0
        np.testing.assert_allclose(end - start, [12.0 * scale, -6.0 * scale], atol=1e-6)
        np.testing.assert_allclose(
            base[1].get_transform().transform(base[1].get_position()),
            moved[1].get_transform().transform(moved[1].get_position()),
        )
    finally:
        plt.close(fig)
