"""Semantic figure-level title guide (one aligned line above all panels)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .guides import GuideQueryPolicy, TitleAlignment
from .ids import validate_id
from .layout import NormalizedRenderTargetRect
from .text_markup import TextMarkup, markup_field


@dataclass(frozen=True, slots=True)
class FigureTitleGuideStyle:
    """Logical-pixel style hints for a figure title.

    ``None`` selects the backend theme value. ``color_rgba`` components are in [0, 1].
    """

    font_size_px: float | None = None
    bold: bool = False
    color_rgba: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.font_size_px is not None:
            if not math.isfinite(self.font_size_px) or self.font_size_px <= 0.0:
                raise ValueError("font_size_px must be positive and finite")
        if not isinstance(self.bold, bool):
            raise TypeError("bold must be a bool")
        if self.color_rgba is not None:
            color = tuple(float(c) for c in self.color_rgba)
            if len(color) != 4 or not all(0.0 <= c <= 1.0 for c in color):
                raise ValueError("color_rgba must hold four components in [0, 1]")
            object.__setattr__(self, "color_rgba", color)


@dataclass(frozen=True, slots=True)
class FigureTitleGuide:
    """One single-line title for the whole figure.

    ``rect`` is the band the producer reserves for the title, in normalized top-left
    render-target coordinates. The text is vertically centred and aligned to the band.
    The band must not intersect any panel allocation, so panel guides keep their own
    reserves below it.
    """

    id: str
    text: str
    rect: NormalizedRenderTargetRect
    query_policy: GuideQueryPolicy = GuideQueryPolicy.NON_QUERYABLE
    style: FigureTitleGuideStyle = field(default_factory=FigureTitleGuideStyle)
    # PLAN-MATH-1 M4 (GSP-SCENE-056): how ``text`` is read; PLAIN draws it literally.
    markup: TextMarkup = TextMarkup.PLAIN
    alignment: TitleAlignment = field(default=TitleAlignment.CENTER, kw_only=True)

    def __post_init__(self) -> None:
        validate_id(self.id)
        if not isinstance(self.alignment, TitleAlignment):
            object.__setattr__(self, "alignment", TitleAlignment(self.alignment))
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("figure title text must be a non-empty string")
        if "\n" in self.text or "\r" in self.text:
            raise ValueError("figure title text must be a single line")
        object.__setattr__(
            self, "markup", markup_field(self.markup, self.text, field_name="FigureTitleGuide text")
        )
        if not isinstance(self.rect, NormalizedRenderTargetRect):
            raise TypeError("FigureTitleGuide rect must be a NormalizedRenderTargetRect")
        if not isinstance(self.style, FigureTitleGuideStyle):
            raise TypeError("FigureTitleGuide style must be a FigureTitleGuideStyle")
        if self.query_policy is not GuideQueryPolicy.NON_QUERYABLE:
            raise ValueError("figure titles are non-queryable in this protocol version")


def rects_intersect(a: NormalizedRenderTargetRect, b: NormalizedRenderTargetRect) -> bool:
    """Return whether two rectangles share interior area (touching edges do not)."""
    eps = 1e-9
    return (
        a.left + eps < b.left + b.width
        and b.left + eps < a.left + a.width
        and a.top + eps < b.top + b.height
        and b.top + eps < a.top + a.height
    )
