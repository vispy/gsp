"""Semantic legend guide (``guide.legend.v1``).

A legend is a panel guide listing labelled entries. Each entry carries a
backend-neutral handle description (a line, a filled patch or a marker) and the
ids of the plotted visuals it describes. The legend box sits inside the panel's
plot rectangle at one of ten named locations, or against an anchor point in plot
fractions, which may lie in the panel's margin. Sizes are canvas pixels at the
scene's reference canvas size, like ``ColorbarGuideStyle``; adapters scale them
with the canvas exactly as they scale visual stroke widths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

from .dashes import StrokeDash, validate_optional_stroke_dash
from .guides import GuideQueryPolicy
from .ids import validate_id
from .text_markup import TextMarkup, markup_field
from .visuals import MarkerShape, StrokeCap

LEGEND_GUIDE_CONTRACT = "guide.legend.v1"

RGBA = tuple[float, float, float, float]


class LegendLocation(str, Enum):
    """Placement of the legend box inside the plot rectangle."""

    UPPER_RIGHT = "upper-right"
    UPPER_LEFT = "upper-left"
    LOWER_LEFT = "lower-left"
    LOWER_RIGHT = "lower-right"
    RIGHT = "right"
    CENTER_LEFT = "center-left"
    CENTER_RIGHT = "center-right"
    LOWER_CENTER = "lower-center"
    UPPER_CENTER = "upper-center"
    CENTER = "center"

    @property
    def fractions(self) -> tuple[float, float]:
        """Return the (x, y) anchor fractions, x from left, y from top."""
        return _LOCATION_FRACTIONS[self]


_LOCATION_FRACTIONS = {
    LegendLocation.UPPER_RIGHT: (1.0, 0.0),
    LegendLocation.UPPER_LEFT: (0.0, 0.0),
    LegendLocation.LOWER_LEFT: (0.0, 1.0),
    LegendLocation.LOWER_RIGHT: (1.0, 1.0),
    LegendLocation.RIGHT: (1.0, 0.5),
    LegendLocation.CENTER_LEFT: (0.0, 0.5),
    LegendLocation.CENTER_RIGHT: (1.0, 0.5),
    LegendLocation.LOWER_CENTER: (0.5, 1.0),
    LegendLocation.UPPER_CENTER: (0.5, 0.0),
    LegendLocation.CENTER: (0.5, 0.5),
}


class LegendHandleKind(str, Enum):
    """Shape family drawn in an entry's handle box."""

    LINE = "line"
    PATCH = "patch"
    MARKER = "marker"


@dataclass(frozen=True, slots=True)
class LegendMarker:
    """One marker drawn at the centre of a handle box (GSP-VIS-008 stroke placement)."""

    shape: MarkerShape
    size_px: float
    face_rgba: RGBA
    edge_rgba: RGBA = (0.0, 0.0, 0.0, 0.0)
    edge_width_px: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.shape, MarkerShape):
            raise TypeError("LegendMarker shape must be a MarkerShape")
        _positive("size_px", self.size_px)
        _nonnegative("edge_width_px", self.edge_width_px)
        object.__setattr__(self, "face_rgba", _rgba("face_rgba", self.face_rgba))
        object.__setattr__(self, "edge_rgba", _rgba("edge_rgba", self.edge_rgba))


@dataclass(frozen=True, slots=True)
class LegendStroke:
    """One solid segment behind a line sample in handle-centred canvas px (+Y up)."""

    start: tuple[float, float]
    end: tuple[float, float]
    width_px: float
    rgba: RGBA
    cap: StrokeCap = StrokeCap.BUTT

    def __post_init__(self) -> None:
        for point in (self.start, self.end):
            if (
                not isinstance(point, tuple)
                or len(point) != 2
                or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in point)
            ):
                raise ValueError("legend stroke endpoints must be finite pairs")
        if self.start == self.end:
            raise ValueError("legend stroke needs distinct endpoints")
        _positive("width_px", self.width_px)
        object.__setattr__(self, "rgba", _rgba("rgba", self.rgba))
        if not isinstance(self.cap, StrokeCap):
            raise TypeError("LegendStroke cap must be a StrokeCap")


@dataclass(frozen=True, slots=True)
class LegendHandle:
    """Backend-neutral description of an entry handle.

    ``LINE`` draws a horizontal stroke across the handle box with ``rgba``,
    ``width_px`` and ``cap`` (caps extend past the box as stroke caps do),
    plus an optional centred marker; ``dash`` (GSP-VIS-022, canvas pixels like
    ``width_px``) dashes that stroke from the box's left edge. ``PATCH`` fills the handle
    box with ``rgba`` and strokes it with ``edge_rgba``/``edge_width_px``.
    ``MARKER`` draws only ``marker`` at the box centre.
    """

    kind: LegendHandleKind
    rgba: RGBA = (0.0, 0.0, 0.0, 0.0)
    width_px: float = 0.0
    edge_rgba: RGBA = (0.0, 0.0, 0.0, 0.0)
    edge_width_px: float = 0.0
    marker: LegendMarker | None = None
    cap: StrokeCap = StrokeCap.SQUARE
    dash: StrokeDash | None = None
    strokes: tuple[LegendStroke, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.cap, StrokeCap):
            raise TypeError("LegendHandle cap must be a StrokeCap")
        if not isinstance(self.strokes, tuple) or not all(
            isinstance(s, LegendStroke) for s in self.strokes
        ):
            raise TypeError("legend strokes must be a tuple of LegendStroke")
        if self.strokes and (self.kind is not LegendHandleKind.LINE or len(self.strokes) > 8):
            raise ValueError("only line handles support up to eight additional strokes")
        validate_optional_stroke_dash("LegendHandle dash", self.dash)
        if self.dash is not None and not (
            self.kind is LegendHandleKind.LINE and self.width_px > 0.0
        ):
            raise ValueError("only a stroked line handle can carry a dash")
        if not isinstance(self.kind, LegendHandleKind):
            raise TypeError("LegendHandle kind must be a LegendHandleKind")
        object.__setattr__(self, "rgba", _rgba("rgba", self.rgba))
        object.__setattr__(self, "edge_rgba", _rgba("edge_rgba", self.edge_rgba))
        _nonnegative("width_px", self.width_px)
        _nonnegative("edge_width_px", self.edge_width_px)
        if self.marker is not None and not isinstance(self.marker, LegendMarker):
            raise TypeError("LegendHandle marker must be a LegendMarker")
        if (
            self.kind is LegendHandleKind.LINE
            and not self.width_px > 0.0
            and self.marker is None
            and not self.strokes
        ):
            raise ValueError("a line handle needs a positive width or a marker or strokes")
        if self.kind is LegendHandleKind.MARKER and self.marker is None:
            raise ValueError("a marker handle needs a marker")
        if self.kind is LegendHandleKind.PATCH and self.marker is not None:
            raise ValueError("a patch handle cannot carry a marker")


@dataclass(frozen=True, slots=True)
class LegendEntry:
    """One legend row: a handle and its label, in display order.

    ``text_rgba`` colours this label; ``None`` uses the guide's ``text_rgba``.
    """

    label: str
    handle: LegendHandle
    linked_visual_ids: tuple[str, ...] = ()
    # PLAN-MATH-1 M4 (GSP-SCENE-056): how ``label`` is read; PLAIN draws it literally.
    markup: TextMarkup = TextMarkup.PLAIN
    text_rgba: RGBA | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _legend_text("label", self.label, multiline=self.markup == TextMarkup.PLAIN)
        if self.text_rgba is not None:
            object.__setattr__(self, "text_rgba", _rgba("text_rgba", self.text_rgba))
        object.__setattr__(
            self, "markup", markup_field(self.markup, self.label, field_name="LegendEntry label")
        )
        if not isinstance(self.handle, LegendHandle):
            raise TypeError("LegendEntry handle must be a LegendHandle")
        object.__setattr__(self, "linked_visual_ids", tuple(self.linked_visual_ids))
        for visual_id in self.linked_visual_ids:
            validate_id(visual_id)


@dataclass(frozen=True, slots=True)
class LegendFrame:
    """Legend box background and border."""

    visible: bool = True
    face_rgba: RGBA = (1.0, 1.0, 1.0, 0.8)
    edge_rgba: RGBA = (0.8, 0.8, 0.8, 0.8)
    edge_width_px: float = 1.0
    corner_radius_px: float = 0.0
    shadow_offset_px: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "face_rgba", _rgba("face_rgba", self.face_rgba))
        object.__setattr__(self, "edge_rgba", _rgba("edge_rgba", self.edge_rgba))
        _nonnegative("edge_width_px", self.edge_width_px)
        _nonnegative("corner_radius_px", self.corner_radius_px)
        _nonnegative("shadow_offset_px", self.shadow_offset_px)
        if self.shadow_offset_px and not self.visible:
            raise ValueError("A legend shadow requires a visible frame")


@dataclass(frozen=True, slots=True)
class LegendLayout:
    """Legend box geometry in canvas pixels.

    The box is inset ``border_axes_pad_px`` from the plot rectangle edges named
    by the location. Inside it: ``border_pad_px`` padding, an optional centred
    title, then one row per entry separated by ``label_spacing_px``. Each row
    holds a ``handle_length_px`` x ``handle_height_px`` handle box, a gap of
    ``handle_text_pad_px`` and the left-aligned label.

    ``columns`` (GSP-SCENE-027) splits the entries, in order, into at most that
    many top-aligned columns separated by ``column_spacing_px``; the first
    ``len(entries) % columns`` columns hold one extra entry and empty columns are
    dropped. Each column is as wide as its widest row.
    """

    font_size_px: float = 13.8889
    title_font_size_px: float = 13.8889
    border_pad_px: float = 5.5556
    label_spacing_px: float = 6.9444
    handle_length_px: float = 27.7778
    handle_height_px: float = 9.7222
    handle_text_pad_px: float = 11.1111
    border_axes_pad_px: float = 6.9444
    columns: int = 1
    column_spacing_px: float = 27.7778

    def __post_init__(self) -> None:
        if isinstance(self.columns, bool) or not isinstance(self.columns, int):
            raise TypeError("LegendLayout columns must be an int")
        if self.columns < 1:
            raise ValueError("LegendLayout columns must be at least 1")
        _positive("font_size_px", self.font_size_px)
        _positive("title_font_size_px", self.title_font_size_px)
        _positive("handle_length_px", self.handle_length_px)
        _positive("handle_height_px", self.handle_height_px)
        for name in (
            "border_pad_px",
            "label_spacing_px",
            "handle_text_pad_px",
            "border_axes_pad_px",
            "column_spacing_px",
        ):
            _nonnegative(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class LegendGuide:
    """Semantic legend drawn in one panel.

    Without ``anchor`` the box sits inside the plot rectangle at ``location``.
    ``anchor`` is a point in plot fractions, x from the left and y from the top, and
    may lie outside [0, 1]. The box corner, edge midpoint or centre named by
    ``location`` then sits at that point, offset by ``border_axes_pad_px`` so that each
    named edge keeps that distance from it. The whole box must stay in the panel:
    adapters refuse an anchored box that does not fit and never clip it, move it or
    resize the plot.

    ``text_rgba`` colours the labels and the title, except entries with their own
    ``text_rgba`` and a title with ``title_rgba``.
    """

    id: str
    panel_id: str
    entries: tuple[LegendEntry, ...]
    location: LegendLocation = LegendLocation.UPPER_RIGHT
    title: str | None = None
    text_rgba: RGBA = (0.0, 0.0, 0.0, 1.0)
    frame: LegendFrame = field(default_factory=LegendFrame)
    layout: LegendLayout = field(default_factory=LegendLayout)
    query_policy: GuideQueryPolicy = GuideQueryPolicy.NON_QUERYABLE
    # PLAN-MATH-1 M4 (GSP-SCENE-056): markup of ``title``; each entry carries its own.
    title_markup: TextMarkup = TextMarkup.PLAIN
    anchor: tuple[float, float] | None = field(default=None, kw_only=True)
    title_rgba: RGBA | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.anchor is not None:
            object.__setattr__(self, "anchor", _anchor(self.anchor))
        validate_id(self.id)
        validate_id(self.panel_id)
        object.__setattr__(self, "entries", tuple(self.entries))
        if not self.entries:
            raise ValueError("a legend guide needs at least one entry")
        if any(not isinstance(entry, LegendEntry) for entry in self.entries):
            raise TypeError("LegendGuide entries must be LegendEntry values")
        if not isinstance(self.location, LegendLocation):
            raise TypeError("LegendGuide location must be a LegendLocation")
        if self.title is not None:
            _legend_text("title", self.title)
        object.__setattr__(
            self,
            "title_markup",
            markup_field(self.title_markup, self.title, field_name="LegendGuide title"),
        )
        object.__setattr__(self, "text_rgba", _rgba("text_rgba", self.text_rgba))
        if self.title_rgba is not None:
            if self.title is None:
                raise ValueError("LegendGuide title_rgba requires a title")
            object.__setattr__(self, "title_rgba", _rgba("title_rgba", self.title_rgba))
        if not isinstance(self.frame, LegendFrame):
            raise TypeError("LegendGuide frame must be a LegendFrame")
        if not isinstance(self.layout, LegendLayout):
            raise TypeError("LegendGuide layout must be a LegendLayout")
        if self.query_policy is not GuideQueryPolicy.NON_QUERYABLE:
            raise ValueError("guide.legend.v1 legends are non-queryable")

    @property
    def linked_visual_ids(self) -> tuple[str, ...]:
        """Return every linked visual id, in entry order, without duplicates."""
        return tuple(dict.fromkeys(v for entry in self.entries for v in entry.linked_visual_ids))


def _anchor(value: object) -> tuple[float, float]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("LegendGuide anchor must be an (x, y) tuple")
    if any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in value):
        raise TypeError("LegendGuide anchor must hold two numbers")
    x, y = float(value[0]), float(value[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("LegendGuide anchor must be finite")
    return x, y


def _rgba(name: str, value: RGBA) -> RGBA:
    try:
        rgba = tuple(float(c) for c in value)
    except TypeError as exc:
        raise TypeError(f"{name} must be four floats") from exc
    if len(rgba) != 4 or not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in rgba):
        raise ValueError(f"{name} must be four finite floats in [0, 1]")
    return rgba


def _positive(name: str, value: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be positive and finite")


def _nonnegative(name: str, value: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be non-negative and finite")


def _legend_text(name: str, value: object, *, multiline: bool = False) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    if multiline and "\r" not in value:
        if any(not line.strip() for line in value.split("\n")):
            raise ValueError(f"{name} must not contain blank lines")
        return
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a single line in guide.legend.v1")
