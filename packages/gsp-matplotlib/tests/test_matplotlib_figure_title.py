"""GSP-SCENE-017 Matplotlib realization: centred in the band, clear of panels."""

import numpy as np
import pytest
from gsp import Scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    FigureTitleGuide,
    FigureTitleGuideStyle,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PanelTextGuide,
    PanelTextRole,
    PointVisual,
    View2D,
    VisualAttachment,
)
from gsp_matplotlib._figure_title import FIGURE_TITLE_GID_PREFIX
from gsp_matplotlib.session import MatplotlibSession

BAND = 0.1


def _scene(style: FigureTitleGuideStyle | None = None, titled: bool = True) -> Scene:
    panels, placements, views, visuals, attachments = [], [], [], [], []
    for index in range(2):
        panel_id, view_id, visual_id = f"panel:{index}", f"view:{index}", f"visual:{index}"
        panels.append(Panel(panel_id))
        top = BAND + index * (1 - BAND) / 2
        placements.append(
            PanelPlacement(panel_id, NormalizedRenderTargetRect(0.0, top, 1.0, (1 - BAND) / 2))
        )
        views.append(View2D(view_id, panel_id, (0, 1), (0, 1)))
        visuals.append(
            PointVisual(
                visual_id,
                np.asarray([[0.5, 0.5]], np.float32),
                colors=np.asarray([[30, 90, 200, 255]], np.uint8),
                sizes=8,
                coordinate_space=CoordinateSpace.DATA,
            )
        )
        attachments.append(VisualAttachment(visual_id, panel_id, view_id))
    guide = FigureTitleGuide(
        "guide:figure-title",
        "Overview",
        NormalizedRenderTargetRect(0.0, 0.0, 1.0, BAND),
        style=style or FigureTitleGuideStyle(),
    )
    return Scene(
        "scene:titled",
        tuple(panels),
        ExplicitPanelLayoutV1(tuple(placements)),
        visuals=tuple(visuals),
        views2d=tuple(views),
        attachments=tuple(attachments),
        panel_text_guides=(PanelTextGuide("guide:p0", "panel:0", PanelTextRole.TITLE, "Upper"),),
        figure_title_guides=(guide,) if titled else (),
        canvas_size=CanvasSize.reference_px(640, 480, reference_dpi=100),
    )


def _titles(figure):
    return [t for t in figure.texts if (t.get_gid() or "").startswith(FIGURE_TITLE_GID_PREFIX)]


def test_title_is_centred_in_band_and_clear_of_panel_guides() -> None:
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(_scene())
        figure = result.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        (title,) = _titles(figure)
        assert title.get_text() == "Overview"
        assert title.get_gid() == f"{FIGURE_TITLE_GID_PREFIX}guide:figure-title"
        box = title.get_window_extent(renderer)
        height = figure.bbox.height
        assert (box.x0 + box.x1) / 2 == pytest.approx(figure.bbox.width / 2, abs=1)
        assert (box.y0 + box.y1) / 2 == pytest.approx(height * (1 - BAND / 2), abs=1)
        assert box.y0 > height * (1 - BAND)
        for axes in figure.axes:
            tight = axes.get_tightbbox(renderer)
            assert tight.y1 <= height * (1 - BAND) + 0.5
        assert title.get_fontweight() == "normal"


def test_style_is_realized_and_untitled_scenes_add_no_text() -> None:
    style = FigureTitleGuideStyle(font_size_px=25.0, bold=True, color_rgba=(1, 0, 0, 1))
    with MatplotlibSession(request=SessionRequest()) as session:
        (title,) = _titles(session.render(_scene(style)).figure)
        assert title.get_fontsize() == pytest.approx(25.0 * 72 / 100)
        assert title.get_fontweight() == "bold"
        assert title.get_color() == (1.0, 0.0, 0.0, 1.0)
        assert _titles(session.render(_scene(titled=False)).figure) == []
