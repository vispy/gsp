"""GSP-SCENE-023 TextVisual in CoordinateSpace.AXES on the shared-x support scene."""

from __future__ import annotations

import dataclasses

import numpy as np
from gsp import Scene
from gsp.protocol import CoordinateSpace, TextAnchorX, TextAnchorY, TextVisual, VisualAttachment

from conformance.view_links_support import shared_x_scene

LABELS = ("(a)", "corner")
FRACTIONS = ((0.05, 0.9), (0.95, 0.1))


def axes_text_scene() -> Scene:
    """Two labels in the top panel at plot fractions (0.05, 0.9) and (0.95, 0.1)."""
    base = shared_x_scene(hide_top_labels=False, linked=False)
    visual = TextVisual(
        "text:axes",
        LABELS,
        np.asarray(FRACTIONS, dtype=np.float64),
        CoordinateSpace.AXES,
        anchor_x=TextAnchorX.LEFT,
        anchor_y=TextAnchorY.BASELINE,
    )
    return dataclasses.replace(
        base,
        visuals=(*base.visuals, visual),
        attachments=(
            *base.attachments,
            VisualAttachment(visual.id, "panel:top", "view:top"),
        ),
    )
