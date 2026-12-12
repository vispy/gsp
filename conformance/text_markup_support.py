"""Shared PLAN-MATH-1 M4 fixtures: one panel whose every text family can carry MATHTEXT.

``math_scene(markup)`` holds, with the same strings for PLAIN and MATHTEXT:
- an AXES ``TextVisual`` formula and a DATA ``TextVisual`` with literal dollars;
- x and y axis labels with mixed text and math (W1);
- a panel title, a figure title, a colour-bar title, a legend title and two legend entries.

``corpus()`` returns ``fixtures/math/markup_cases.json``: approved-scope strings every
MATHTEXT renderer must accept, refused constructs with the native refusal codes, and the
protocol-level cases (dollar parity, multiline math) GSP refuses itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisSide,
    CanvasSize,
    ColorbarGuide,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    FigureTitleGuide,
    LegendEntry,
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    LinearNormalize,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PanelTextGuide,
    PanelTextRole,
    PathVisual,
    TextMarkup,
    TextVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene

CORPUS_PATH = Path(__file__).parent / "fixtures" / "math" / "markup_cases.json"
BAND = 0.1
RED = (0.84, 0.15, 0.16, 1.0)
BLUE = (0.12, 0.47, 0.71, 1.0)

FORMULA = r"$\sum_{i=1}^{n} x_i^2$"
X_LABEL = r"Phase $\phi$ (rad)"
Y_LABEL = r"Energy $E = \frac{1}{2} m v^2$"
PANEL_TITLE = r"Decay $e^{-\lambda t}$"
FIGURE_TITLE = r"Overview: $\alpha \to \beta$"
COLORBAR_TITLE = r"$\sqrt{x^2 + y^2}$ (m)"
LEGEND_TITLE = r"Model $\mathcal{M}$"
LEGEND_ENTRIES = (r"$\sin(x)$", r"$\binom{n}{k} p^k$")
# A PLAIN string with dollars, and a MATHTEXT string whose only dollar is escaped (W1).
PRICE = r"Price: $5 and $7"
ESCAPED = r"Cost \$5"


def corpus() -> dict[str, Any]:
    """The shared accepted/refused formula corpus."""
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def math_scene(markup: TextMarkup = TextMarkup.MATHTEXT, *, data_text: bool = True) -> Scene:
    """One panel with every label family set to ``markup`` (strings identical for both)."""
    view = View2D("view:math", "panel:math", x_range=(0.0, 10.0), y_range=(-1.0, 1.0))
    x = np.linspace(0.0, 10.0, 64)
    visuals: list[Any] = [
        PathVisual(
            f"visual:{name}",
            np.stack([x, amp * np.sin(x)], axis=1).astype(np.float32),
            (len(x),),
            np.asarray([[round(c * 255) for c in rgba]], dtype=np.uint8),
            2.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for name, amp, rgba in (("a", 0.8, RED), ("b", 0.4, BLUE))
    ]
    visuals.append(
        TextVisual(
            "visual:formula",
            [FORMULA],
            np.asarray([[0.05, 0.9]], dtype=np.float64),
            CoordinateSpace.AXES,
            font_size_px=16.0,
            markup=markup,
        )
    )
    attachments = [VisualAttachment(v.id, view.panel_id, view.id) for v in visuals[:2]]
    attachments.append(VisualAttachment("visual:formula", view.panel_id, view.id))
    if data_text:
        visuals.append(
            TextVisual(
                "visual:price",
                [PRICE if markup is TextMarkup.PLAIN else ESCAPED],
                np.asarray([[1.0, -0.8]], dtype=np.float64),
                CoordinateSpace.DATA,
                markup=markup,
            )
        )
        attachments.append(VisualAttachment("visual:price", view.panel_id, view.id))
    legend = LegendGuide(
        "guide:legend",
        view.panel_id,
        tuple(
            LegendEntry(
                label,
                LegendHandle(LegendHandleKind.LINE, rgba, 2.0),
                (visual_id,),
                markup=markup,
            )
            for label, rgba, visual_id in zip(
                LEGEND_ENTRIES, (RED, BLUE), ("visual:a", "visual:b"), strict=True
            )
        ),
        title=LEGEND_TITLE,
        title_markup=markup,
    )
    scale = ColorScale(
        id="scale:math",
        colormap=ColorMapRef(ColorMapId.VIRIDIS),
        normalize=LinearNormalize(vmin=0.0, vmax=1.0),
    )
    return Scene(
        "scene:math",
        (Panel(view.panel_id),),
        ExplicitPanelLayoutV1(
            (PanelPlacement(view.panel_id, NormalizedRenderTargetRect(0.0, BAND, 1.0, 1.0 - BAND)),)
        ),
        visuals=tuple(visuals),
        views2d=(view,),
        attachments=tuple(attachments),
        axis_guides=(
            AxisGuide(
                "guide:x",
                view.id,
                AxisDimension.X,
                AxisSide.BOTTOM,
                label_text=X_LABEL,
                label_markup=markup,
            ),
            AxisGuide(
                "guide:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                label_text=Y_LABEL,
                label_markup=markup,
            ),
        ),
        panel_text_guides=(
            PanelTextGuide(
                "guide:title", view.panel_id, PanelTextRole.TITLE, PANEL_TITLE, markup=markup
            ),
        ),
        color_scales=(scale,),
        colorbar_guides=(
            ColorbarGuide(
                "guide:colorbar",
                view.panel_id,
                scale.id,
                label=COLORBAR_TITLE,
                label_markup=markup,
            ),
        ),
        legend_guides=(legend,),
        figure_title_guides=(
            FigureTitleGuide(
                "guide:figure-title",
                FIGURE_TITLE,
                NormalizedRenderTargetRect(0.0, 0.0, 1.0, BAND),
                markup=markup,
            ),
        ),
        canvas_size=CanvasSize.reference_px(800, 600, reference_dpi=100),
    )
