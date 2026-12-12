"""PLAN-MATH-1 stage M4 in the Matplotlib reference adapter (GSP-SCENE-056/057).

MATHTEXT strings are drawn with Matplotlib mathtext and PLAIN strings literally, for every
label family; v1-refused constructs are refused by name before drawing; formula extents
feed the reserves Matplotlib lays out.
"""

from __future__ import annotations

from dataclasses import replace
import io

import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    TEXT_MARKUP_CAPABILITIES,
    Axes3DGuide,
    Axis3DSpec,
    CoordinateSpace,
    TextMarkup,
    TextMarkupDiagnosticCode,
    TextMarkupError,
    TextVisual,
)
from gsp_matplotlib import _text_markup
from gsp_matplotlib.session import MatplotlibSession

from conformance.text_markup_support import (
    COLORBAR_TITLE,
    ESCAPED,
    FIGURE_TITLE,
    FORMULA,
    LEGEND_ENTRIES,
    LEGEND_TITLE,
    PANEL_TITLE,
    PRICE,
    X_LABEL,
    Y_LABEL,
    corpus,
    math_scene,
)

LABELS = (FORMULA, X_LABEL, Y_LABEL, PANEL_TITLE, FIGURE_TITLE, COLORBAR_TITLE, LEGEND_TITLE)


def _render(scene):
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        result.figure.canvas.draw()
        texts = {
            artist.get_text(): artist
            for artist in result.figure.findobj(lambda a: hasattr(a, "get_parse_math"))
            if artist.get_text()
        }
        buffer = io.BytesIO()
        result.figure.savefig(buffer, format="png")
        return result, texts, buffer.getvalue()


def _with_text(scene, texts):
    visual = TextVisual(
        "visual:corpus",
        list(texts),
        np.column_stack([np.full(len(texts), 0.05), np.linspace(0.05, 0.95, len(texts))]),
        CoordinateSpace.AXES,
        font_size_px=9.0,
        markup=TextMarkup.MATHTEXT,
    )
    visuals = tuple(v for v in scene.visuals if v.id != "visual:formula") + (visual,)
    attachments = tuple(
        replace(a, visual_id="visual:corpus") if a.visual_id == "visual:formula" else a
        for a in scene.attachments
    )
    return replace(scene, visuals=visuals, attachments=attachments)


def test_reference_advertises_mathtext_markup() -> None:
    with MatplotlibSession(request=SessionRequest()) as session:
        assert session.capabilities.font_layout_capability.text_markups == TEXT_MARKUP_CAPABILITIES


@pytest.mark.parametrize("markup", list(TextMarkup))
def test_every_label_family_reads_its_markup(markup: TextMarkup) -> None:
    _result, texts, png = _render(math_scene(markup))
    assert png.startswith(b"\x89PNG")
    expected = markup is TextMarkup.MATHTEXT
    for label in (*LABELS, *LEGEND_ENTRIES):
        assert label in texts, label  # the producer string is drawn as written
        assert texts[label].get_parse_math() is expected, label
        assert texts[label].get_usetex() is False
    # Matplotlib's own reading of each label: math only for MATHTEXT.
    for label in (*LABELS, *LEGEND_ENTRIES):
        assert texts[label]._preprocess_math(label)[1] is expected, label


def test_plain_dollars_stay_literal_and_escaped_dollars_read_as_dollars() -> None:
    _result, texts, _png = _render(math_scene(TextMarkup.PLAIN))
    price = texts[PRICE]
    assert price._preprocess_math(PRICE) == (PRICE, False)  # "$5 and $7" is not math
    _result, texts, _png = _render(math_scene(TextMarkup.MATHTEXT))
    # W1: in MATHTEXT, \$ is a literal dollar and the string holds no math.
    assert texts[ESCAPED]._preprocess_math(ESCAPED) == ("Cost $5", False)


def test_formula_extents_feed_the_colorbar_title_reserve() -> None:
    plain, plain_texts, _ = _render(math_scene(TextMarkup.PLAIN))
    math, math_texts, _ = _render(math_scene(TextMarkup.MATHTEXT))
    plain_title = plain_texts[COLORBAR_TITLE].get_window_extent()
    math_title = math_texts[COLORBAR_TITLE].get_window_extent()
    # The colour-bar title is vertical: its extent along y is the string's laid-out width.
    assert math_title.height < plain_title.height
    plain_plot = plain.layout_snapshot.only_panel().plot_rect_px
    math_plot = math.layout_snapshot.only_panel().plot_rect_px
    assert math_plot.width != plain_plot.width  # the reserve follows the drawn formula
    formula = math_texts[X_LABEL].get_window_extent()
    literal = plain_texts[X_LABEL].get_window_extent()
    assert formula.width < literal.width


def test_plain_default_rendering_is_unchanged_for_dollar_free_text(monkeypatch) -> None:
    scene = math_scene(TextMarkup.PLAIN, data_text=False)
    labels = {
        "visual:formula": "sum of squares",
    }
    visuals = tuple(
        replace(v, texts=[labels[v.id]]) if v.id in labels else v for v in scene.visuals
    )
    scene = replace(scene, visuals=visuals)
    scene = replace(
        scene,
        axis_guides=tuple(replace(g, label_text=g.id) for g in scene.axis_guides),
        panel_text_guides=tuple(replace(g, text="title") for g in scene.panel_text_guides),
        figure_title_guides=tuple(replace(g, text="overview") for g in scene.figure_title_guides),
        colorbar_guides=tuple(replace(g, label="radius") for g in scene.colorbar_guides),
        legend_guides=tuple(
            replace(
                g,
                title="model",
                entries=tuple(replace(e, label=f"entry {i}") for i, e in enumerate(g.entries)),
            )
            for g in scene.legend_guides
        ),
    )
    _r, _t, now = _render(scene)
    # Before M4 the adapter passed no markup keywords (Matplotlib defaults).
    for module in ("protocol_renderer", "guides", "_figure_title", "_axes2", "_axes3d"):
        monkeypatch.setattr(f"gsp_matplotlib.{module}.text_kwargs", lambda _markup: {})
    monkeypatch.setattr("gsp_matplotlib.legends.apply_markup", lambda _artist, _markup: None)
    _r, _t, before = _render(scene)
    assert np.array_equal(_png_rgba(now), _png_rgba(before))


def _png_rgba(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def test_accepted_corpus_renders() -> None:
    accepted = [c["text"] for c in corpus()["accepted"]]
    for text in accepted:
        assert _text_markup.mathtext_refusal(text) is None, text
    _result, texts, _png = _render(_with_text(math_scene(), accepted))
    assert all(texts[t].get_parse_math() for t in accepted)


@pytest.mark.parametrize("case", corpus()["refused"], ids=lambda c: c["construct"])
def test_refused_constructs_are_named_before_drawing(case) -> None:
    scene = _with_text(math_scene(), [case["text"]])
    with pytest.raises(TextMarkupError) as error:
        _render(scene)
    assert error.value.code is TextMarkupDiagnosticCode.FORMULA_REFUSED
    message = str(error.value)
    assert message.startswith("GSP_TEXT_MARKUP_FORMULA_REFUSED: text_visual 'visual:corpus':")
    assert f"{case['code']} construct '{case['construct']}'" in message
    refusal = _text_markup.mathtext_refusal(case["text"])
    assert refusal is not None and refusal.byte_offset <= case["byte_offset_max"]
    assert f"at byte {refusal.byte_offset}" in message


def test_refusal_reaches_every_label_family() -> None:
    bad = r"$\begin{matrix}1\end{matrix}$"
    scene = math_scene()
    families = {
        "axis_label 'guide:x'": dict(
            axis_guides=(replace(scene.axis_guides[0], label_text=bad), scene.axis_guides[1])
        ),
        "panel_text 'guide:title'": dict(
            panel_text_guides=(replace(scene.panel_text_guides[0], text=bad),)
        ),
        "figure_title 'guide:figure-title'": dict(
            figure_title_guides=(replace(scene.figure_title_guides[0], text=bad),)
        ),
        "colorbar_label 'guide:colorbar'": dict(
            colorbar_guides=(replace(scene.colorbar_guides[0], label=bad),)
        ),
        "legend_title 'guide:legend'": dict(
            legend_guides=(replace(scene.legend_guides[0], title=bad),)
        ),
        "legend_entry 'guide:legend[1]'": dict(
            legend_guides=(
                replace(
                    scene.legend_guides[0],
                    entries=(
                        scene.legend_guides[0].entries[0],
                        replace(scene.legend_guides[0].entries[1], label=bad),
                    ),
                ),
            )
        ),
    }
    for owner, fields in families.items():
        with pytest.raises(TextMarkupError) as error:
            _render(replace(scene, **fields))
        assert f"{owner}: text.mathtext.unsupported construct 'matrix' at byte 1" in str(
            error.value
        )


def test_axes3d_label_formula_uses_its_measured_width() -> None:
    from gsp_matplotlib import _axes3d

    label = r"$\frac{\partial E}{\partial t}$"
    width = _text_markup.mathtext_width_px(label, 12.0)
    assert 0.0 < width < _axes3d.CHAR_WIDTH_EM * 12.0 * len(label)
    guide = Axes3DGuide(
        "guide:3d",
        "view:3d",
        limits=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        axes=(
            Axis3DSpec(label_text=label, label_markup=TextMarkup.MATHTEXT),
            Axis3DSpec(),
            Axis3DSpec(),
        ),
    )
    assert guide.axes[0].label_markup is TextMarkup.MATHTEXT
    assert _text_markup.text_kwargs(guide.axes[0].label_markup)["parse_math"] is True
    assert _text_markup.text_kwargs(guide.axes[1].label_markup)["parse_math"] is False
