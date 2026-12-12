"""PLAN-MATH-1 stage M4: TextMarkup records, validation, serialization and negotiation (GSP-SCENE-056)."""

from __future__ import annotations

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    MATHTEXT_V1_DEFERRED_COMMANDS,
    TEXT_MARKUP_CAPABILITIES,
    TEXT_MARKUP_MATHTEXT_CAPABILITY,
    Axes3DGuide,
    Axis3DSpec,
    AxisDimension,
    AxisGuide,
    AxisSide,
    ColorbarGuide,
    CoordinateSpace,
    FigureTitleGuide,
    FontLayoutCapability,
    FormulaRefusal,
    LegendEntry,
    LegendGuide,
    LegendHandle,
    LegendHandleKind,
    NormalizedRenderTargetRect,
    PanelTextGuide,
    PanelTextRole,
    TextMarkup,
    TextMarkupDiagnosticCode,
    TextMarkupError,
    TextVisual,
    coerce_text_markup,
    deferred_construct,
    formula_refusal_message,
    is_formula,
    is_math_text,
    math_segments,
    negotiate_text_markup,
    require_text_markup,
    scene_markup_items,
    scene_uses_text_markup,
    unescaped_dollar_count,
    utf8_offset,
)

from conformance.text_markup_support import corpus, math_scene

RECT = NormalizedRenderTargetRect(0.0, 0.0, 1.0, 0.1)
HANDLE = LegendHandle(LegendHandleKind.LINE, (1.0, 0.0, 0.0, 1.0), 2.0)
MATH = TextMarkup.MATHTEXT


def _same(a: object, b: object) -> bool:
    """Record equality that compares array fields by value."""
    if type(a) is not type(b):
        return False
    for f in fields(a):  # type: ignore[arg-type]
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(np.asarray(x), np.asarray(y)):
                return False
        elif x != y:
            return False
    return True


def _text(text: str, markup: TextMarkup = TextMarkup.PLAIN, **extra) -> TextVisual:
    return TextVisual(
        "visual:t",
        [text],
        np.asarray([[0.5, 0.5]], dtype=np.float64),
        CoordinateSpace.NDC,
        markup=markup,
        **extra,
    )


# Every label family: (builder taking (text, markup), field holding the markup).
FAMILIES = {
    "text_visual": (lambda text, m: _text(text, m), "markup"),
    "axis_label": (
        lambda text, m: AxisGuide(
            "guide:x", "view:a", AxisDimension.X, AxisSide.BOTTOM, label_text=text, label_markup=m
        ),
        "label_markup",
    ),
    "panel_text": (
        lambda text, m: PanelTextGuide("guide:t", "panel:a", PanelTextRole.TITLE, text, markup=m),
        "markup",
    ),
    "figure_title": (lambda text, m: FigureTitleGuide("guide:f", text, RECT, markup=m), "markup"),
    "colorbar_label": (
        lambda text, m: ColorbarGuide("guide:c", "panel:a", "scale:a", label=text, label_markup=m),
        "label_markup",
    ),
    "legend_title": (
        lambda text, m: LegendGuide(
            "guide:l", "panel:a", (LegendEntry("a", HANDLE),), title=text, title_markup=m
        ),
        "title_markup",
    ),
    "legend_entry": (lambda text, m: LegendEntry(text, HANDLE, markup=m), "markup"),
    "axis3d_label": (lambda text, m: Axis3DSpec(label_text=text, label_markup=m), "label_markup"),
}


def test_enum_capability_and_coercion() -> None:
    assert [m.value for m in TextMarkup] == ["plain", "mathtext"]
    assert TEXT_MARKUP_MATHTEXT_CAPABILITY == "text.markup.mathtext.v1"
    assert TEXT_MARKUP_CAPABILITIES == ("text.markup.mathtext.v1",)
    assert "text.glyph_run.v1" not in TEXT_MARKUP_CAPABILITIES  # ADR-0043: glyph runs internal
    assert coerce_text_markup("mathtext") is MATH
    assert coerce_text_markup(TextMarkup.PLAIN) is TextMarkup.PLAIN
    for bad in ("MATHTEXT", "latex", 1, None, True):
        with pytest.raises(TextMarkupError) as error:
            coerce_text_markup(bad)
        assert error.value.code is TextMarkupDiagnosticCode.MARKUP_INVALID


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_family_defaults_to_plain_and_keeps_the_string(family: str) -> None:
    build, field_name = FAMILIES[family]
    text = r"Phase $\phi$ (rad)"
    plain = build(text, TextMarkup.PLAIN)
    math = build(text, MATH)
    assert getattr(plain, field_name) is TextMarkup.PLAIN
    assert getattr(math, field_name) is MATH
    # The string is stored as written; markup is the only difference.
    assert _same(replace(math, **{field_name: TextMarkup.PLAIN}), plain)
    # A string value coerces to the enum member.
    assert getattr(replace(plain, **{field_name: "mathtext"}), field_name) is MATH
    with pytest.raises(TextMarkupError, match="GSP_TEXT_MARKUP_INVALID"):
        replace(plain, **{field_name: "tex"})


def test_default_identity_of_records_built_without_markup() -> None:
    built_before = TextVisual(
        "visual:t", ["$5"], np.asarray([[0.5, 0.5]], dtype=np.float64), CoordinateSpace.NDC
    )
    assert _same(built_before, _text("$5", TextMarkup.PLAIN))
    guide = AxisGuide("guide:x", "view:a", AxisDimension.X, AxisSide.BOTTOM, label_text="x")
    assert guide.label_markup is TextMarkup.PLAIN
    assert LegendEntry("a", HANDLE).markup is TextMarkup.PLAIN
    assert Axis3DSpec().label_markup is TextMarkup.PLAIN
    assert FontLayoutCapability().text_markups == ()


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_plain_strings_with_odd_dollars_stay_literal(family: str) -> None:
    build, _ = FAMILIES[family]
    build("Price: $5", TextMarkup.PLAIN)  # PLAIN never reads dollars


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_mathtext_refuses_unclosed_math_in_every_family(family: str) -> None:
    build, _ = FAMILIES[family]
    with pytest.raises(TextMarkupError) as error:
        build("Price: $5", MATH)
    assert error.value.code is TextMarkupDiagnosticCode.UNCLOSED_MATH
    # No dollars, or only escaped ones, is all plain text (W1) and accepted.
    build("no math here", MATH)
    build(r"Cost \$5", MATH)


def test_multiline_math_is_refused_but_multiline_plain_is_not() -> None:
    with pytest.raises(TextMarkupError) as error:
        _text("$a$\n$b$", MATH)
    assert error.value.code is TextMarkupDiagnosticCode.MULTILINE_MATH
    _text("line one\nline two", MATH)  # no math: plain lines
    _text("$a$\n$b$", TextMarkup.PLAIN)


def test_text_visual_checks_every_item() -> None:
    texts = [r"$\alpha$", "lone $"]
    with pytest.raises(TextMarkupError, match="GSP_TEXT_MARKUP_UNCLOSED_MATH"):
        TextVisual("v", texts, np.zeros((2, 2)), CoordinateSpace.NDC, markup=MATH)
    TextVisual("v", texts, np.zeros((2, 2)), CoordinateSpace.NDC)


def test_dollar_reading_matches_matplotlib_rules() -> None:
    assert unescaped_dollar_count(r"a \$ $b$") == 2
    assert is_math_text(r"$x$") and is_math_text(r"a $x$ b $y$")
    assert not is_math_text(r"\$5") and not is_math_text("no") and not is_math_text("$")
    assert is_formula(r"$x$", MATH) and not is_formula(r"$x$", TextMarkup.PLAIN)
    assert not is_formula(r"plain \$", MATH)
    assert math_segments(r"Phase $\phi$ (rad)") == ((7, 11),)
    assert math_segments(r"\$ $a$ and $b$") == ((4, 5), (12, 13))
    assert math_segments("plain") == ()
    assert utf8_offset("é$x$", 2) == 3


def test_corpus_protocol_cases() -> None:
    data = corpus()
    for case in data["protocol_refused"]:
        with pytest.raises(TextMarkupError) as error:
            _text(case["text"], MATH)
        assert error.value.code.value == case["code"], case
    for case in data["accepted"]:
        _text(case["text"], MATH)
    # Renderer-level refusals are valid records: the renderer names the construct.
    for case in data["refused"]:
        _text(case["text"], MATH)


def test_deferred_constructs_are_named_with_their_offset() -> None:
    data = corpus()
    deferred = [c for c in data["refused"] if c["construct"] in MATHTEXT_V1_DEFERRED_COMMANDS]
    assert {c["construct"] for c in deferred} == {"substack", "widehat", "widetilde"}
    for case in deferred:
        refusal = deferred_construct(case["text"])
        assert refusal is not None
        assert refusal.construct == case["construct"]
        assert refusal.code == "text.mathtext.unsupported"
        assert refusal.byte_offset <= case["byte_offset_max"]
    assert deferred_construct(r"$\hat{x} \widehatx$") is None  # a longer name is not \widehat
    assert deferred_construct(r"plain \widehat") is None  # outside math
    message = formula_refusal_message(
        "axis_label", "guide:x", FormulaRefusal("text.mathtext.unsupported", "matrix", 1)
    )
    assert message == (
        "GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.unsupported "
        "construct 'matrix' at byte 1"
    )


def test_axis3d_label_markup_serialization_round_trip_and_default_payload() -> None:
    guide = Axes3DGuide(
        "guide:3d",
        "view:3d",
        limits=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        axes=(Axis3DSpec(label_text="x"), Axis3DSpec(), Axis3DSpec()),
    )
    payload = guide.to_dict()
    assert all("label_markup" not in axis for axis in payload["axes"])  # unchanged default
    assert Axes3DGuide.from_dict(payload) == guide
    math = replace(
        guide,
        axes=(Axis3DSpec(label_text=r"$\theta$ (rad)", label_markup=MATH), *guide.axes[1:]),
    )
    math_payload = math.to_dict()
    assert math_payload["axes"][0]["label_markup"] == "mathtext"
    assert Axes3DGuide.from_dict(math_payload) == math
    bad = math.to_dict()
    bad["axes"][0]["label_markup"] = "latex"
    with pytest.raises(TextMarkupError, match="GSP_TEXT_MARKUP_INVALID"):
        Axes3DGuide.from_dict(bad)
    unknown = guide.to_dict()
    unknown["axes"][0]["label_glyphs"] = []
    with pytest.raises(ValueError, match="unknown \\['label_glyphs'\\]"):
        Axes3DGuide.from_dict(unknown)


def test_scene_items_cover_every_family_and_negotiate_by_capability_name() -> None:
    plain = math_scene(TextMarkup.PLAIN)
    assert not scene_uses_text_markup(plain)
    assert negotiate_text_markup(plain, ()) == ()
    scene = math_scene()
    items = list(scene_markup_items(scene))
    assert {item.kind for item in items} == {
        "text_visual",
        "axis_label",
        "panel_text",
        "figure_title",
        "colorbar_label",
        "legend_title",
        "legend_entry",
    }
    assert all(item.markup is MATH for item in items)
    # Each item carries the size its record asks for (backends measure formulas at it).
    sizes = {item.kind: item.size_px for item in items}
    assert sizes["legend_entry"] == pytest.approx(13.8889)
    assert sizes["legend_title"] == pytest.approx(13.8889)
    assert all(size is None or size > 0.0 for size in sizes.values())
    missing = negotiate_text_markup(scene, ())
    assert len(missing) == len(items)
    assert all(
        m.startswith("GSP_TEXT_MARKUP_UNSUPPORTED") and TEXT_MARKUP_MATHTEXT_CAPABILITY in m
        for m in missing
    )
    assert negotiate_text_markup(scene, TEXT_MARKUP_CAPABILITIES) == ()
    with pytest.raises(TextMarkupError) as error:
        require_text_markup(scene, ("view2d.multi_axis.v1",))
    assert error.value.code is TextMarkupDiagnosticCode.UNSUPPORTED
    require_text_markup(scene, TEXT_MARKUP_CAPABILITIES)
    # 3D axis labels are items too (checked on a minimal scene stand-in).
    stand_in = SimpleNamespace(
        visuals=(),
        axis_guides=(),
        panel_text_guides=(),
        figure_title_guides=(),
        colorbar_guides=(),
        legend_guides=(),
        axes3d_guides=(
            SimpleNamespace(
                id="guide:3d",
                style=SimpleNamespace(axis_label_font_size_px=19),
                axes=(Axis3DSpec(label_text="$z$", label_markup=MATH), Axis3DSpec(), Axis3DSpec()),
            ),
        ),
    )
    assert [(i.kind, i.owner_id, i.size_px) for i in scene_markup_items(stand_in)] == [  # type: ignore[arg-type]
        ("axis3d_label", "guide:3d.x", 19)
    ]


def test_font_layout_capability_validates_markup_ids() -> None:
    assert FontLayoutCapability(text_markups=["text.markup.mathtext.v1"]).text_markups == (
        "text.markup.mathtext.v1",
    )
    with pytest.raises(ValueError, match="text_markups"):
        FontLayoutCapability(text_markups=("",))
