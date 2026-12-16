"""Matplotlib realization of the semantic figure title guide."""

from __future__ import annotations

from typing import Any

from matplotlib import rcParams

from gsp_matplotlib._text_markup import text_kwargs
from gsp.protocol import FigureTitleGuide, ResolvedCanvas, logical_px_to_points

FIGURE_TITLE_GID_PREFIX = "gsp-figure-title:"


def render_figure_title_guides(figure: Any, guides: tuple[FigureTitleGuide, ...]) -> None:
    """Draw each title aligned in its reserved band (normalized top-left rect)."""
    for guide in guides:
        rect = guide.rect
        kwargs: dict[str, Any] = {
            "ha": guide.alignment.value,
            "va": "center",
            "fontweight": "bold" if guide.style.bold else "normal",
        }
        if guide.style.font_size_px is not None:
            kwargs["fontsize"] = _px_to_points(figure, guide.style.font_size_px)
        else:
            kwargs["fontsize"] = rcParams["figure.titlesize"]
        if guide.style.color_rgba is not None:
            kwargs["color"] = guide.style.color_rgba
        text = figure.text(
            rect.left
            + rect.width * {"left": 0.0, "center": 0.5, "right": 1.0}[guide.alignment.value],
            1.0 - (rect.top + rect.height / 2),
            guide.text,
            **kwargs,
            **text_kwargs(guide.markup),
        )
        text.set_gid(f"{FIGURE_TITLE_GID_PREFIX}{guide.id}")


def _px_to_points(figure: Any, logical_px: float) -> float:
    resolved = getattr(figure, "_gsp_resolved_canvas", None)
    if isinstance(resolved, ResolvedCanvas):
        return resolved.canvas_px_to_points(logical_px)
    return logical_px_to_points(logical_px, float(figure.dpi))
