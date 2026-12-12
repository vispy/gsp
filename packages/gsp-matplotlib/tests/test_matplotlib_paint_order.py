"""GSP-SCENE-031 painter order realized by the Matplotlib reference session."""

import numpy as np
from gsp.backends import SessionRequest
from gsp.protocol import (
    PANEL_MSAA_ADAPTATION,
    PANEL_MSAA_CAPABILITY,
    SCENE_PAINT_ORDER_2D_CAPABILITY,
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PathVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_matplotlib.capabilities import capability_snapshot
from gsp_matplotlib.session import MatplotlibSession

RED_HALF = (255, 0, 0, 128)
BLUE = (0, 0, 255, 255)


def _fill() -> PrimitiveVisual:
    positions = np.asarray([[0.1, 0.2], [0.6, 0.2], [0.6, 0.8], [0.1, 0.2], [0.6, 0.8], [0.1, 0.8]])
    colors = np.tile(np.asarray(RED_HALF, dtype=np.uint8), (6, 1))
    return PrimitiveVisual("visual:fill", PrimitiveTopology.TRIANGLE_LIST, positions, colors)


def _line() -> PathVisual:
    return PathVisual(
        "visual:line",
        np.asarray([[0.0, 0.5], [1.0, 0.5]]),
        (2,),
        np.asarray([BLUE], dtype=np.uint8),
        12.0,
        coordinate_space=CoordinateSpace.DATA,
    )


def _render(
    visuals, panel: Panel | None = None, diagnostics: list[str] | None = None
) -> np.ndarray:
    view = View2D("view:main", "panel:main", x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    scene = Scene(
        "scene:paint-order",
        (panel or Panel("panel:main"),),
        ExplicitPanelLayoutV1(
            (PanelPlacement("panel:main", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
        ),
        visuals=tuple(visuals),
        views2d=(view,),
        attachments=tuple(VisualAttachment(v.id, "panel:main", view.id) for v in visuals),
        canvas_size=CanvasSize.pixel_exact(200, 100),
    )
    session = MatplotlibSession(request=SessionRequest())
    result = session.render(scene)
    result.figure.canvas.draw()
    if diagnostics is not None:
        diagnostics.extend(session.diagnostics)
    return np.asarray(result.figure.canvas.buffer_rgba())[..., :3].astype(float)


def test_matplotlib_advertises_2d_paint_order() -> None:
    assert capability_snapshot().supports_extension(SCENE_PAINT_ORDER_2D_CAPABILITY)


def test_attachment_order_beats_artist_default_zorders() -> None:
    # The reference axes have margins: locate the line row from a line-only render.
    column = int(0.3 * 200)
    line_only = _render([_line()])[:, column]
    row = int(np.flatnonzero(np.all(np.abs(line_only - BLUE[:3]) <= 2, axis=1)).mean())
    # Matplotlib's defaults would draw a line (zorder 2) above a patch (zorder 1).
    assert np.allclose(_render([_fill(), _line()])[row, column], BLUE[:3], atol=2)
    over = 0.5 * np.asarray(RED_HALF[:3], float) + 0.5 * np.asarray(BLUE[:3], float)
    assert np.allclose(_render([_line(), _fill()])[row, column], over, atol=3)


def test_reference_declares_the_msaa_hint_instead_of_honouring_it() -> None:
    """GSP-SCENE-058: Agg keeps its own antialiasing; the hint is a declared adaptation."""
    assert not capability_snapshot().supports_extension(PANEL_MSAA_CAPABILITY)
    plain: list[str] = []
    hinted: list[str] = []
    one = _render([_fill(), _line()], Panel("panel:main"), plain)
    four = _render([_fill(), _line()], Panel("panel:main", msaa_samples=4), hinted)
    assert np.array_equal(one, four)
    assert not any(item.startswith(PANEL_MSAA_ADAPTATION) for item in plain)
    assert [item for item in hinted if item.startswith(PANEL_MSAA_ADAPTATION)] == [
        f"{PANEL_MSAA_ADAPTATION}: panel 'panel:main' requested 4 samples; the Matplotlib "
        "reference keeps Agg's analytic antialiasing and draws triangle fills "
        "without edge antialiasing (GSP-SCENE-058)"
    ]
