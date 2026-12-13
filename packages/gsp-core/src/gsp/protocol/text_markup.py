"""PLAN-MATH-1 stage M4: text markup for ``TextVisual`` and guide labels (GSP-SCENE-056).

``TextMarkup.PLAIN`` (the default everywhere) draws a string literally: a ``$`` is a dollar
sign. ``TextMarkup.MATHTEXT`` reads the string as Matplotlib mathtext, restricted to the
approved v1 subset (FORMULA_ENGINE_SPEC plus PLAN-MATH-SCOPE-1):

- Characters outside ``$...$`` are plain text, ``\\$`` is a literal dollar, and a string
  with no unescaped ``$`` is all plain text (W1). Strings are never rewritten: the producer
  string is the stored string.
- A MATHTEXT string holds math only when it has a positive, even number of unescaped dollars
  (Matplotlib ``cbook.is_math_text``). An odd count (a lone ``$``) is refused by the
  protocol with ``GSP_TEXT_MARKUP_UNCLOSED_MATH``: Matplotlib would draw it as plain text
  while a native engine refuses ``syntax.unclosed_math``, so neither reading is portable.
- A MATHTEXT string that holds math must be one line: multiline math is refused (MC1).
- Axis tick labels use the plain path. Color-plan guides may explicitly opt each
  major or minor colorbar tick label into the same restricted markup subset.

A renderer draws MATHTEXT items only when it advertises ``text.markup.mathtext.v1`` in
``FontLayoutCapability.text_markups``. Otherwise it refuses by that capability name; it
never draws the dollars literally, rasterizes the formula, or substitutes Unicode.
Glyph runs, glyph indices and atlas data stay renderer-internal (ADR-0043 revising
ADR-0016): there is no public glyph-run capability.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
import re
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from gsp.scene import Scene

TEXT_MARKUP_MATHTEXT_CAPABILITY = "text.markup.mathtext.v1"
TEXT_MARKUP_CAPABILITIES = (TEXT_MARKUP_MATHTEXT_CAPABILITY,)
# Matplotlib commands that are outside text.markup.mathtext.v1 although Matplotlib parses
# them: N4 and N5 of PLAN-MATH-SCOPE-1 are deferred, so every renderer refuses them with the
# command name as the construct.
MATHTEXT_V1_DEFERRED_COMMANDS = ("substack", "widebar", "widehat", "widetilde")
FORMULA_REFUSAL_CODE_UNSUPPORTED = "text.mathtext.unsupported"
_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")
_DEFERRED = re.compile(r"\\(" + "|".join(MATHTEXT_V1_DEFERRED_COMMANDS) + r")(?![A-Za-z])")


class TextMarkup(str, Enum):
    """How a renderer reads a text string."""

    PLAIN = "plain"
    MATHTEXT = "mathtext"


class TextMarkupDiagnosticCode(str, Enum):
    """Stable diagnostic codes of text markup validation and negotiation."""

    MARKUP_INVALID = "GSP_TEXT_MARKUP_INVALID"
    UNCLOSED_MATH = "GSP_TEXT_MARKUP_UNCLOSED_MATH"
    MULTILINE_MATH = "GSP_TEXT_MARKUP_MULTILINE_MATH"
    # The renderer does not advertise text.markup.mathtext.v1.
    UNSUPPORTED = "GSP_TEXT_MARKUP_UNSUPPORTED"
    # The renderer advertises the capability but refuses this formula (construct, limit,
    # missing glyph); the message carries the renderer code, construct and byte offset.
    FORMULA_REFUSED = "GSP_TEXT_MARKUP_FORMULA_REFUSED"
    # A DATA-placed formula on a panel whose text anchors the renderer cannot transform.
    DATA_ANCHOR_UNSUPPORTED = "GSP_TEXT_MARKUP_DATA_ANCHOR_UNSUPPORTED"


class TextMarkupError(ValueError):
    """A text markup record or negotiation refusal with a stable code."""

    def __init__(self, code: TextMarkupDiagnosticCode, message: str) -> None:
        self.code = code
        super().__init__(f"{code.value}: {message}")


def coerce_text_markup(value: object, *, field_name: str = "markup") -> TextMarkup:
    """Return a ``TextMarkup`` from an enum member or its string value; refuse anything else."""
    if isinstance(value, TextMarkup):
        return value
    if isinstance(value, str):
        try:
            return TextMarkup(value)
        except ValueError:
            pass
    raise TextMarkupError(
        TextMarkupDiagnosticCode.MARKUP_INVALID,
        f"{field_name} must be a TextMarkup ('plain' or 'mathtext'), got {value!r}",
    )


def unescaped_dollar_count(text: str) -> int:
    """Number of ``$`` not written ``\\$`` (Matplotlib's count, byte for byte)."""
    return text.count("$") - text.count(r"\$")


def is_math_text(text: str) -> bool:
    """Whether a MATHTEXT string holds math: a positive, even unescaped dollar count."""
    count = unescaped_dollar_count(text)
    return count > 0 and count % 2 == 0


def is_formula(text: str, markup: TextMarkup) -> bool:
    """Whether a renderer must lay this item out as a formula (not as plain text)."""
    return markup is TextMarkup.MATHTEXT and is_math_text(text)


def validate_markup_text(text: str, markup: TextMarkup, *, field_name: str) -> None:
    """Refuse a MATHTEXT string whose reading would differ between renderers."""
    if markup is not TextMarkup.MATHTEXT:
        return
    count = unescaped_dollar_count(text)
    if count % 2:
        raise TextMarkupError(
            TextMarkupDiagnosticCode.UNCLOSED_MATH,
            f"{field_name} {text!r} has an odd number of unescaped '$'; write a literal "
            "dollar as '\\$'",
        )
    if count and ("\n" in text or "\r" in text):
        raise TextMarkupError(
            TextMarkupDiagnosticCode.MULTILINE_MATH,
            f"{field_name} {text!r}: a MATHTEXT string holding math must be one line",
        )


def markup_field(value: object, text: str | None, *, field_name: str) -> TextMarkup:
    """Coerce a record's markup field and validate its string against it."""
    markup = coerce_text_markup(value, field_name=field_name)
    if text is not None:
        validate_markup_text(text, markup, field_name=field_name)
    return markup


def math_segments(text: str) -> tuple[tuple[int, int], ...]:
    """Character spans ``(start, end)`` of the math inside each ``$...$`` pair, in order.

    Matplotlib's reading: a dollar written ``\\$`` is escaped and never delimits math. An
    item that is not math text (see ``is_math_text``) has no segment.
    """
    if not is_math_text(text):
        return ()
    dollars = [match.start() for match in _UNESCAPED_DOLLAR.finditer(text)]
    return tuple((dollars[i] + 1, dollars[i + 1]) for i in range(0, len(dollars) - 1, 2))


def utf8_offset(text: str, char_index: int) -> int:
    """UTF-8 byte offset of a character index (renderer diagnostics count bytes)."""
    return len(text[:char_index].encode("utf-8"))


@dataclass(frozen=True, slots=True)
class FormulaRefusal:
    """Why a renderer refuses one formula: its code, construct and UTF-8 byte offset."""

    code: str
    construct: str
    byte_offset: int
    detail: str = ""


def deferred_construct(text: str) -> FormulaRefusal | None:
    """The first deferred (N4/N5) command inside the math of ``text``, if any."""
    for start, end in math_segments(text):
        match = _DEFERRED.search(text, start, end)
        if match is not None:
            return FormulaRefusal(
                FORMULA_REFUSAL_CODE_UNSUPPORTED,
                match.group(1),
                utf8_offset(text, match.start()),
                f"\\{match.group(1)} is deferred in text.markup.mathtext.v1",
            )
    return None


def formula_refusal_message(kind: str, owner_id: str, refusal: FormulaRefusal) -> str:
    """The stable ``GSP_TEXT_MARKUP_FORMULA_REFUSED`` message every renderer emits."""
    message = (
        f"{TextMarkupDiagnosticCode.FORMULA_REFUSED.value}: {kind} {owner_id!r}: "
        f"{refusal.code} construct {refusal.construct!r} at byte {refusal.byte_offset}"
    )
    return f"{message} ({refusal.detail})" if refusal.detail else message


@dataclass(frozen=True, slots=True)
class MarkupItem:
    """One non-plain text item of a scene, for negotiation and backend pre-checks."""

    kind: str
    owner_id: str
    text: str
    markup: TextMarkup
    # Logical-pixel font size the record asks for; None means the renderer's default size.
    # Backends measure formulas at this size before drawing (font-dependent refusals).
    size_px: float | None = None


def _item_size(values: Any, index: int) -> float | None:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return None
    return float(array[index] if array.size > 1 else array[0])


def scene_markup_items(scene: Scene) -> Iterator[MarkupItem]:
    """Yield every MATHTEXT item of a scene, in record order (plain items are skipped)."""
    math = TextMarkup.MATHTEXT
    for visual in scene.visuals:
        if getattr(visual, "markup", TextMarkup.PLAIN) is math:
            sizes = getattr(visual, "font_size_px", None)
            for index, text in enumerate(getattr(visual, "texts", ())):
                size = _item_size(sizes, index) if sizes is not None else None
                yield MarkupItem("text_visual", visual.id, text, math, size)
    for axis in scene.axis_guides:
        if axis.label_markup is math and axis.label_text:
            size = axis.style.axis_label_font_size_px
            yield MarkupItem("axis_label", axis.id, axis.label_text, math, size)
    for title in scene.panel_text_guides:
        if title.markup is math:
            size = title.style.title_font_size_px
            yield MarkupItem("panel_text", title.id, title.text, math, size)
    for figure_title in scene.figure_title_guides:
        if figure_title.markup is math:
            size = figure_title.style.font_size_px
            yield MarkupItem("figure_title", figure_title.id, figure_title.text, math, size)
    for colorbar in scene.colorbar_guides:
        if colorbar.label_markup is math and colorbar.label:
            yield MarkupItem("colorbar_label", colorbar.id, colorbar.label, math)
        for kind, modes, labels, ticks, size in (
            (
                "colorbar_tick",
                colorbar.tick_label_markups,
                colorbar.tick_labels,
                colorbar.ticks,
                None,
            ),
            (
                "colorbar_minor_tick",
                colorbar.minor_tick_label_markups,
                colorbar.minor_tick_labels,
                colorbar.minor_ticks,
                colorbar.style.minor_tick_label_size_px,
            ),
        ):
            if modes is None:
                continue
            texts = (
                labels
                if labels is not None
                else tuple(format(float(value), ".6g") for value in ticks)
            )
            for index, (mode, text) in enumerate(zip(modes, texts)):
                if mode is math and text:
                    yield MarkupItem(kind, f"{colorbar.id}[{index}]", text, math, size)
    for legend in scene.legend_guides:
        if legend.title_markup is math and legend.title:
            size = legend.layout.title_font_size_px
            yield MarkupItem("legend_title", legend.id, legend.title, math, size)
        for index, entry in enumerate(legend.entries):
            if entry.markup is math:
                owner = f"{legend.id}[{index}]"
                size = legend.layout.font_size_px
                yield MarkupItem("legend_entry", owner, entry.label, math, size)
    for guide in scene.axes3d_guides:
        for name, axis3d in zip("xyz", guide.axes, strict=True):
            if axis3d.label_markup is math and axis3d.label_text:
                yield MarkupItem(
                    "axis3d_label",
                    f"{guide.id}.{name}",
                    axis3d.label_text,
                    math,
                    guide.style.axis_label_font_size_px,
                )


def scene_uses_text_markup(scene: Scene) -> bool:
    """Whether any text item of the scene asks for MATHTEXT."""
    return next(scene_markup_items(scene), None) is not None


def negotiate_text_markup(scene: Scene, advertised: tuple[str, ...]) -> tuple[str, ...]:
    """Refusal messages for MATHTEXT items a renderer without the capability would get."""
    if TEXT_MARKUP_MATHTEXT_CAPABILITY in advertised:
        return ()
    code = TextMarkupDiagnosticCode.UNSUPPORTED.value
    return tuple(
        f"{code}: {item.kind} {item.owner_id!r} needs {TEXT_MARKUP_MATHTEXT_CAPABILITY}"
        for item in scene_markup_items(scene)
    )


def require_text_markup(scene: Scene, advertised: tuple[str, ...]) -> None:
    """Raise ``TextMarkupError`` when the scene needs a markup the renderer lacks."""
    missing = negotiate_text_markup(scene, advertised)
    if missing:
        raise TextMarkupError(
            TextMarkupDiagnosticCode.UNSUPPORTED,
            "; ".join(message.split(": ", 1)[1] for message in missing),
        )


__all__ = [
    "FORMULA_REFUSAL_CODE_UNSUPPORTED",
    "MATHTEXT_V1_DEFERRED_COMMANDS",
    "TEXT_MARKUP_CAPABILITIES",
    "TEXT_MARKUP_MATHTEXT_CAPABILITY",
    "MarkupItem",
    "TextMarkup",
    "TextMarkupDiagnosticCode",
    "TextMarkupError",
    "FormulaRefusal",
    "coerce_text_markup",
    "deferred_construct",
    "formula_refusal_message",
    "is_formula",
    "is_math_text",
    "markup_field",
    "math_segments",
    "negotiate_text_markup",
    "require_text_markup",
    "scene_markup_items",
    "scene_uses_text_markup",
    "unescaped_dollar_count",
    "utf8_offset",
    "validate_markup_text",
]
