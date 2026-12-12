"""PLAN-MATH-1 M4 reference: Matplotlib mathtext for MATHTEXT, literal text for PLAIN.

Matplotlib parses ``$...$`` in every ``Text`` by default (``parse_math=True``). The GSP
reference turns that off for PLAIN strings and tick labels, so a ``$`` stays a dollar, and
turns it on (with ``usetex`` off) only for MATHTEXT strings. Before drawing, every MATHTEXT
item is checked against the approved v1 subset: the deferred N4/N5 commands and anything
Matplotlib's parser refuses are refused by construct name with the shared
``GSP_TEXT_MARKUP_FORMULA_REFUSED`` message. Nothing is drawn approximately.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any

from gsp.protocol import (
    FORMULA_REFUSAL_CODE_UNSUPPORTED,
    FormulaRefusal,
    TextMarkup,
    TextMarkupDiagnosticCode,
    TextMarkupError,
    deferred_construct,
    formula_refusal_message,
    is_formula,
    math_segments,
    scene_markup_items,
    utf8_offset,
)

_AT_CHAR = re.compile(r"\(at char (\d+)\)")
_UNKNOWN_SYMBOL = re.compile(r"Unknown symbol: \\([A-Za-z]+)")
_BEGIN_ENV = re.compile(r"\\begin\s*\{([A-Za-z*]+)\}")
SYNTAX_REFUSAL_CODE = "text.mathtext.syntax"
UNKNOWN_COMMAND_REFUSAL_CODE = f"{FORMULA_REFUSAL_CODE_UNSUPPORTED}.unknown_command"


def text_kwargs(markup: TextMarkup) -> dict[str, Any]:
    """``Text`` keyword arguments that read a string with the given GSP markup."""
    return {"parse_math": markup is TextMarkup.MATHTEXT, "usetex": False}


PLAIN_TEXT_KWARGS = text_kwargs(TextMarkup.PLAIN)


def apply_markup(artist: Any, markup: TextMarkup) -> None:
    """Set an existing ``Text`` artist to read its string with ``markup``."""
    artist.set_parse_math(markup is TextMarkup.MATHTEXT)
    artist.set_usetex(False)


@lru_cache(maxsize=1)
def _parser() -> Any:
    from matplotlib.mathtext import MathTextParser

    return MathTextParser("path")


def mathtext_refusal(text: str) -> FormulaRefusal | None:
    """Why the v1 reference refuses this MATHTEXT string, or ``None`` when it draws it."""
    deferred = deferred_construct(text)
    if deferred is not None:
        return deferred
    for start, end in math_segments(text):
        segment = text[start:end]
        try:
            _parser().parse(f"${segment}$")
        except ValueError as error:
            return _parse_refusal(text, start, segment, str(error))
    return None


def _parse_refusal(text: str, start: int, segment: str, message: str) -> FormulaRefusal:
    at = _AT_CHAR.search(message)
    char = int(at.group(1)) if at else 0
    offset = utf8_offset(text, start + min(char, len(segment)))
    detail = message.strip().splitlines()[-1][:160]
    unknown = _UNKNOWN_SYMBOL.search(message)
    if unknown is None:
        return FormulaRefusal(SYNTAX_REFUSAL_CODE, "syntax", offset, detail)
    name = unknown.group(1)
    if name == "begin":
        env = _BEGIN_ENV.search(segment, min(char, len(segment)))
        construct = env.group(1) if env else "begin"
    elif name == "newcommand":
        construct = "newcommand"
    else:
        # Same code as the native engine: unsupported.unknown_command.
        return FormulaRefusal(UNKNOWN_COMMAND_REFUSAL_CODE, "unknown_command", offset, detail)
    return FormulaRefusal(FORMULA_REFUSAL_CODE_UNSUPPORTED, construct, offset, detail)


def refuse_unrealized_text_markup(scene: Any) -> None:
    """Refuse, by construct, every MATHTEXT item the v1 reference does not draw."""
    for item in scene_markup_items(scene):
        if not is_formula(item.text, item.markup):
            continue
        refusal = mathtext_refusal(item.text)
        if refusal is not None:
            message = formula_refusal_message(item.kind, item.owner_id, refusal)
            raise TextMarkupError(
                TextMarkupDiagnosticCode.FORMULA_REFUSED, message.split(": ", 1)[1]
            )


def mathtext_width_px(text: str, font_size_px: float) -> float:
    """Logical-pixel width of a MATHTEXT string at ``font_size_px`` (72 dpi: 1 pt = 1 px)."""
    from matplotlib.font_manager import FontProperties

    width, _height, _depth = _parser().parse(text, dpi=72, prop=FontProperties(size=font_size_px))[
        :3
    ]
    return float(width)


__all__ = [
    "PLAIN_TEXT_KWARGS",
    "SYNTAX_REFUSAL_CODE",
    "UNKNOWN_COMMAND_REFUSAL_CODE",
    "apply_markup",
    "mathtext_refusal",
    "mathtext_width_px",
    "refuse_unrealized_text_markup",
    "text_kwargs",
]
