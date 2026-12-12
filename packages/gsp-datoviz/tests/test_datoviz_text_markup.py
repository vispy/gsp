"""PLAN-MATH-1 stage M4 in gsp-datoviz: probe, qualification gate, pre-check and lowering.

GPU-free tests run against a fake runtime with the pinned LP64 records. They cover the
F-12 probe, the qualification gate, the stable refusal diagnostics and the
markup lowering calls. Real-runtime tests import whichever ``datoviz`` is first on the path:

- runtimes without the formula engine (rc3, the 3D wheel, b103) must refuse by name and
  advertise nothing;
- runtimes with it must match the shared corpus through the GPU-free check.

Native offscreen lowering smoke runs only under ``GSP_NATIVE_MATH_LOWERING=1`` and the GPU
lock. It is lowering evidence, not native qualification.
"""

from __future__ import annotations

from dataclasses import replace
import ctypes
import io
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from gsp.protocol import (
    TEXT_MARKUP_CAPABILITIES,
    Axes3DGuide,
    Axis3DSpec,
    AxisScale,
    CoordinateSpace,
    FormulaRefusal,
    TextMarkup,
    TextVisual,
    View2D,
    VisualAttachment,
)
from gsp_datoviz import _text_markup
from gsp_datoviz._state import DatovizV04Unsupported

from conformance.text_markup_support import corpus, math_scene

MATH = TextMarkup.MATHTEXT


# ---------------------------------------------------------------------------------------------
# Fake runtime with the pinned LP64 ABI
# ---------------------------------------------------------------------------------------------


class _Style(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("font", ctypes.c_void_p),
        ("size_px", ctypes.c_float),
        ("renderer", ctypes.c_int),
        ("color", ctypes.c_uint8 * 4),
        ("style_flags", ctypes.c_uint32),
        ("bold", ctypes.c_bool),
        ("italic", ctypes.c_bool),
        ("underline", ctypes.c_bool),
        ("markup", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class _Check(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("status", ctypes.c_int),
        ("code", ctypes.c_char * 64),
        ("construct", ctypes.c_char * 32),
        ("byte_offset", ctypes.c_uint32),
        ("message", ctypes.c_char * 128),
    ]


class _Extent(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("width_px", ctypes.c_float),
        ("ascent_px", ctypes.c_float),
        ("descent_px", ctypes.c_float),
    ]


class _BoxExtent(ctypes.Structure):
    """NM4-01 (native repair2): append-only formula line-box ascent/descent, 28 bytes."""

    _fields_ = [
        *_Extent._fields_,
        ("box_ascent_px", ctypes.c_float),
        ("box_descent_px", ctypes.c_float),
    ]


class _Function:
    def __init__(self, impl, argtypes=None):
        self.impl, self.argtypes, self.calls = impl, argtypes, []

    def __call__(self, *args):
        self.calls.append(args)
        return self.impl(*args)


def _measure_refusal(text: str, size_px: float) -> tuple[bytes, bytes, int, bytes] | None:
    """Native repair2 measure-time refusals (7c32ce178 probe log), for the fake runtime."""
    raw = text.encode("utf-8")
    if "你" in text:
        return (b"text.mathtext.missing_glyph", b"U+4F60", raw.index("你".encode()), b"no glyph")
    if r"\genfrac{}{}{1000}" in text and 1000.0 / (size_px or 12.0) > 64.0:
        message = b"genfrac rule thickness is limited to 64 em at the drawn size"
        return (b"text.mathtext.limit.space", b"genfrac", raw.index(b"\\genfrac"), message)
    return None


def _fake_runtime(
    *,
    repaired: bool = True,
    check_cls=_Check,
    parse_only: bool = False,
    extent_cls=_Extent,
    measure_check: bool = True,
) -> SimpleNamespace:
    """A runtime with the pinned ABI.

    ``repaired=False`` behaves like faddf8f84 (missing glyphs accepted, F8/F9);
    ``parse_only=True`` like the spec 5.3 check of native repair2 (missing glyphs are refused
    by measure, not by check); ``extent_cls=_BoxExtent`` adds the NM4-01 box fields;
    ``measure_check=False`` drops the additive repair2 ``dvz_text_measure_check``.
    """
    sizes: list[int] = []
    measured: list[tuple[str, float]] = []

    def check(string: bytes, markup: int, out: Any) -> int:
        record = out._obj
        sizes.append(record.struct_size)
        if record.struct_size != ctypes.sizeof(_Check):
            return -1
        text = string.decode("utf-8")
        refusal = None
        if "\\begin{matrix}" in text:
            refusal = (b"text.mathtext.unsupported", b"matrix", text.index("\\begin"))
        elif repaired and not parse_only and "你" in text:
            refusal = (b"text.mathtext.missing_glyph", b"glyph", text.index("你"))
        if refusal is None:
            record.status = 0
            return 0
        record.status = -1
        record.code, record.construct, record.byte_offset = refusal
        record.message = b"refused"
        return -1

    def measure(scene, style, string, out) -> int:
        text = string.decode("utf-8")
        measured.append((text, float(style._obj.size_px)))
        if repaired and "你" in text:
            return -1
        record = out._obj
        record.width_px = 7.5 * len(string)
        record.ascent_px, record.descent_px = 9.0, 3.0
        if hasattr(record, "box_ascent_px") and record.struct_size == 28:
            record.box_ascent_px, record.box_descent_px = 14.0, 6.0
        return 0

    def measure_checked(scene, style, string, out, diagnostic) -> int:
        record = diagnostic._obj
        sizes.append(record.struct_size)
        if record.struct_size != ctypes.sizeof(_Check):
            return -1  # native writes nothing
        text = string.decode("utf-8")
        refusal = _measure_refusal(text, float(style._obj.size_px)) if repaired else None
        if refusal is None:
            return measure(scene, style, string, out)
        measured.append((text, float(style._obj.size_px)))
        record.status = -1
        record.code, record.construct, record.byte_offset, record.message = refusal
        return -1

    runtime = SimpleNamespace(
        DvzTextStyle=_Style,
        DvzTextMarkupCheck=check_cls,
        DvzTextExtent=extent_cls,
        DVZ_TEXT_MARKUP_PLAIN=0,
        DVZ_TEXT_MARKUP_MATHTEXT=1,
        dvz_text_style=lambda: _Style(struct_size=48),
        dvz_text_markup_check=_Function(
            check, [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(check_cls)]
        ),
        dvz_text_measure=_Function(measure),
        dvz_scene=lambda: object(),
        dvz_scene_destroy=lambda scene: None,
        dvz_axis_set_label_markup=_Function(lambda axis, markup: 0),
        dvz_colorbar_set_title_markup=_Function(lambda colorbar, markup: 0),
        check_sizes=sizes,
        measured=measured,
    )
    if measure_check:
        runtime.dvz_text_measure_check = _Function(
            measure_checked,
            [
                ctypes.c_void_p,
                ctypes.POINTER(_Style),
                ctypes.c_char_p,
                ctypes.POINTER(extent_cls),
                ctypes.POINTER(check_cls),
            ],
        )
    return runtime


@pytest.fixture
def qualified(monkeypatch):
    monkeypatch.setattr(_text_markup, "NATIVE_MATHTEXT_QUALIFIED", True)


# ---------------------------------------------------------------------------------------------
# Probe and qualification gate
# ---------------------------------------------------------------------------------------------


def test_pinned_fake_layout_matches_the_contract_table() -> None:
    assert ctypes.sizeof(_Style) == 48 and _Style.markup.offset == 36
    assert ctypes.sizeof(_Check) == 240 and _Check.byte_offset.offset == 108
    assert ctypes.sizeof(_Extent) == 20 and ctypes.sizeof(_BoxExtent) == 28
    assert _BoxExtent.box_ascent_px.offset == 20 and _BoxExtent.box_descent_px.offset == 24
    assert _text_markup.NATIVE_TEXT_EXTENT_SIZES == (20, 28)
    # The real ABI only: no hypothetical issue record is required or checked.
    assert not any("ISSUE" in name for name in dir(_text_markup))


def test_old_runtimes_refuse_by_name_and_advertise_nothing() -> None:
    old = SimpleNamespace(dvz_text_style=lambda: None)
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(old)
    assert diagnostics[0].startswith("datoviz_text_markup_api_missing:dvz_text_markup_check")
    assert _text_markup.datoviz_text_markups(old) == ()


def test_original_engine_passes_the_probe_but_is_not_qualified(qualified) -> None:
    runtime = _fake_runtime(repaired=False)
    assert _text_markup.datoviz_text_markup_probe(runtime) == ()
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(runtime)
    assert any(
        "missing_glyph_accepted_at_check_and_measure" in d and "F8/F9" in d for d in diagnostics
    )
    assert _text_markup.datoviz_text_markups(runtime) == ()


def test_repaired_engine_waits_when_qualification_gate_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(_text_markup, "NATIVE_MATHTEXT_QUALIFIED", False)
    runtime = _fake_runtime()
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(runtime)
    assert len(diagnostics) == 1 and "qualification gate disabled" in diagnostics[0]
    assert _text_markup.datoviz_text_markups(runtime) == ()


def test_qualified_repaired_engine_advertises() -> None:
    runtime = _fake_runtime()
    assert _text_markup.datoviz_text_markup_diagnostics(runtime) == ()
    assert _text_markup.datoviz_text_markups(runtime) == TEXT_MARKUP_CAPABILITIES
    # Every check record was initialised with the pinned 240-byte size.
    assert set(runtime.check_sizes) == {240}


def test_layout_mismatches_are_refused_not_guessed(qualified) -> None:
    class _Short(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_uint32), ("code", ctypes.c_char * 36)]

    diagnostics = _text_markup.datoviz_text_markup_diagnostics(_fake_runtime(check_cls=_Short))
    assert any("DvzTextMarkupCheck=40!=240" in d for d in diagnostics)

    class _Extent24(ctypes.Structure):
        _fields_ = [*_Extent._fields_, ("pad", ctypes.c_float)]

    diagnostics = _text_markup.datoviz_text_markup_diagnostics(_fake_runtime(extent_cls=_Extent24))
    assert any("DvzTextExtent=24!=20|28" in d for d in diagnostics)
    assert _text_markup.datoviz_text_markup_diagnostics(_fake_runtime(extent_cls=_BoxExtent)) == ()
    runtime = _fake_runtime()
    runtime.dvz_text_markup_check.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(runtime)
    assert any("check_signature" in d for d in diagnostics)
    runtime = _fake_runtime()
    runtime.dvz_text_style = lambda: _Style(struct_size=40)
    assert _text_markup.datoviz_text_markup_diagnostics(runtime) == (
        "datoviz_text_markup_style_size:40<48",
    )


def test_parse_only_check_engine_qualifies_through_measure(qualified) -> None:
    """Spec 5.3 (native repair2): check parses only, measure refuses missing glyphs."""
    runtime = _fake_runtime(parse_only=True)
    assert _text_markup.datoviz_text_markup_diagnostics(runtime) == ()
    assert _text_markup.datoviz_text_markups(runtime) == TEXT_MARKUP_CAPABILITIES


def test_formula_box_extent_is_read_only_from_the_28_byte_record() -> None:
    old = _fake_runtime()
    assert _text_markup.native_formula_box_extent(old, object(), "$x$", 12.0, _Style()) is None
    new = _fake_runtime(extent_cls=_BoxExtent)
    box = _text_markup.native_formula_box_extent(new, object(), "$x$", 12.0, _Style())
    assert box == (14.0, 6.0)


def test_plain_box_measurement_preserves_literal_markup_and_drawing_style() -> None:
    runtime = _fake_runtime(extent_cls=_BoxExtent)
    seen = []
    measure = runtime.dvz_text_measure

    def plain(scene, style, string, extent):
        seen.append((style._obj.markup, style._obj.renderer, style._obj.bold, string))
        return measure(scene, style, string, extent)

    runtime.dvz_text_measure = plain
    style = _Style(renderer=3, bold=True, markup=1)
    result = _text_markup.native_text_box_extent(
        runtime, object(), "Literal $x$", 12.0, style, TextMarkup.PLAIN
    )
    assert result == (14.0, 6.0)
    assert seen == [(0, 3, True, b"Literal $x$")]
    old = _fake_runtime()
    assert (
        _text_markup.native_text_box_extent(
            old, object(), "Plain", 12.0, _Style(), TextMarkup.PLAIN
        )
        is None
    )


def test_shared_box_measurement_preserves_formula_refusal_code() -> None:
    runtime = _fake_runtime(extent_cls=_BoxExtent)
    with pytest.raises(DatovizV04Unsupported, match="^GSP_TEXT_MARKUP_FORMULA_REFUSED:"):
        _text_markup.native_formula_box_extent(runtime, object(), "你", 12.0, _Style())


# ---------------------------------------------------------------------------------------------
# Preflight refusals
# ---------------------------------------------------------------------------------------------


def test_preflight_refuses_every_family_by_capability_name() -> None:
    scene = math_scene()
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(_fake_runtime(), scene, ())
    message = str(error.value)
    for owner in (
        "text_visual 'visual:formula'",
        "axis_label 'guide:x'",
        "axis_label 'guide:y'",
        "panel_text 'guide:title'",
        "figure_title 'guide:figure-title'",
        "colorbar_label 'guide:colorbar'",
        "legend_title 'guide:legend'",
        "legend_entry 'guide:legend[0]'",
    ):
        assert f"GSP_TEXT_MARKUP_UNSUPPORTED: {owner} needs text.markup.mathtext.v1" in message
    # A PLAIN scene needs nothing.
    _text_markup.refuse_unrealized_text_markup(_fake_runtime(), math_scene(TextMarkup.PLAIN), ())


def test_preflight_maps_native_refusals_to_the_stable_diagnostic() -> None:
    scene = math_scene()
    bad = r"$\begin{matrix}1\end{matrix}$"
    scene = replace(scene, axis_guides=(replace(scene.axis_guides[0], label_text=bad),))
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(_fake_runtime(), scene, TEXT_MARKUP_CAPABILITIES)
    assert str(error.value) == (
        "GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.unsupported "
        "construct 'matrix' at byte 1 (refused)"
    )
    runtime = _fake_runtime()
    _text_markup.refuse_unrealized_text_markup(runtime, math_scene(), TEXT_MARKUP_CAPABILITIES)
    # Every formula was also measured with its record's size (None: the default size, 0).
    assert runtime.measured
    legend = math_scene().legend_guides[0]
    assert (legend.entries[0].label, legend.layout.font_size_px) in [
        (text, pytest.approx(size)) for text, size in runtime.measured
    ]


def _axis_label_scene(label: str, size_px: float | None = None):
    scene = math_scene()
    guide = replace(scene.axis_guides[0], label_text=label)
    if size_px is not None:
        guide = replace(guide, style=replace(guide.style, axis_label_font_size_px=size_px))
    return replace(scene, axis_guides=(guide, *scene.axis_guides[1:]))


def test_preflight_refuses_a_measure_only_refusal_before_drawing() -> None:
    """A parse-only check accepts a missing glyph; the actual-style measure refuses it."""
    runtime = _fake_runtime(parse_only=True)
    scene = _axis_label_scene("a $你$")
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(runtime, scene, TEXT_MARKUP_CAPABILITIES)
    # The native code, construct and byte offset, with the owner and the measured size.
    assert str(error.value).startswith(
        "GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.missing_glyph "
        "construct 'U+4F60' at byte 3 (no glyph; dvz_text_measure_check at "
    )
    # Every measurement went through the diagnostic call with the 240-byte record.
    assert runtime.dvz_text_measure.calls == []
    assert {call[4]._obj.struct_size for call in runtime.dvz_text_measure_check.calls} == {240}


def test_preflight_reports_size_dependent_limits_at_the_item_size() -> None:
    label = r"$\genfrac{}{}{1000}{}{a}{b}$"
    runtime = _fake_runtime(parse_only=True)
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(
            runtime, _axis_label_scene(label, 12.0), TEXT_MARKUP_CAPABILITIES
        )
    assert str(error.value) == (
        "GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.limit.space "
        "construct 'genfrac' at byte 1 (genfrac rule thickness is limited to 64 em at the "
        "drawn size; dvz_text_measure_check at 12 px)"
    )
    # The same formula fits at 24 px: the limit is checked at the size actually drawn.
    _text_markup.refuse_unrealized_text_markup(
        runtime, _axis_label_scene(label, 24.0), TEXT_MARKUP_CAPABILITIES
    )
    assert (label, 24.0) in runtime.measured


def test_preflight_checks_syntax_before_measuring() -> None:
    runtime = _fake_runtime(parse_only=True)
    bad = r"$\begin{matrix}1\end{matrix}$ $你$"
    with pytest.raises(DatovizV04Unsupported, match="text.mathtext.unsupported construct 'matrix'"):
        _text_markup.refuse_unrealized_text_markup(
            runtime, _axis_label_scene(bad), TEXT_MARKUP_CAPABILITIES
        )
    assert runtime.dvz_text_measure_check.calls == []


def test_old_runtime_without_measure_diagnostics_refuses_every_formula_by_name() -> None:
    """Native repair2 is additive: an older formula runtime cannot report measure refusals."""
    runtime = _fake_runtime(measure_check=False)
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(runtime)
    assert diagnostics[0].startswith(
        "datoviz_text_markup_unqualified:dvz_text_measure_check_missing"
    )
    assert _text_markup.datoviz_text_markups(runtime) == ()
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(runtime, math_scene(), TEXT_MARKUP_CAPABILITIES)
    message = str(error.value)
    assert message.startswith(
        "GSP_TEXT_MARKUP_UNSUPPORTED: text_visual 'visual:formula' needs measure-time formula "
        "diagnostics (datoviz_text_markup_unqualified:dvz_text_measure_check_missing"
    )
    assert "GSP_TEXT_MARKUP_UNSUPPORTED: legend_entry 'guide:legend[0]' needs" in message
    # Nothing was measured blind with dvz_text_measure.
    assert runtime.dvz_text_measure.calls == []


def test_measure_check_binding_and_record_failures_are_named() -> None:
    runtime = _fake_runtime()
    runtime.dvz_text_measure_check.argtypes = [ctypes.c_void_p] * 5
    assert _text_markup.measure_check_diagnostic(runtime) == (
        "datoviz_text_markup_measure_check_signature: expected "
        "(scene, style, char*, DvzTextExtent*, DvzTextMarkupCheck*)"
    )
    with pytest.raises(DatovizV04Unsupported, match="measure_check_signature"):
        _text_markup.refuse_unrealized_text_markup(runtime, math_scene(), TEXT_MARKUP_CAPABILITIES)
    # A failure that leaves the record unwritten is not a formula refusal with a guessed code.
    runtime = _fake_runtime()
    runtime.dvz_text_measure_check.impl = lambda *args: -1
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(runtime, math_scene(), TEXT_MARKUP_CAPABILITIES)
    assert str(error.value) == (
        "GSP_TEXT_MARKUP_UNSUPPORTED: dvz_text_measure_check returned -1 without writing its "
        "diagnostic record (measure-time diagnostics unavailable)"
    )


def test_native_measure_check_returns_the_extent_or_the_record() -> None:
    runtime = _fake_runtime(extent_cls=_BoxExtent, parse_only=True)
    extent, refusal = _text_markup.native_measure_check(
        runtime, "scene", "$x$", 20.0, runtime.dvz_text_style()
    )
    assert refusal is None and extent.struct_size == 28
    assert (extent.box_ascent_px, extent.box_descent_px) == (14.0, 6.0)
    _extent, refusal = _text_markup.native_measure_check(
        runtime, "scene", "$你$", 0.0, runtime.dvz_text_style()
    )
    assert refusal == FormulaRefusal("text.mathtext.missing_glyph", "U+4F60", 1, "no glyph")


def test_preflight_refuses_3d_labels_and_nonlinear_data_formulas() -> None:
    runtime = _fake_runtime()
    stand_in = SimpleNamespace(
        visuals=(),
        views2d=(),
        attachments=(),
        axis_guides=(),
        panel_text_guides=(),
        figure_title_guides=(),
        colorbar_guides=(),
        legend_guides=(),
        axes3d_guides=(
            Axes3DGuide(
                "guide:3d",
                "view:3d",
                limits=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                axes=(Axis3DSpec(label_text="$z$", label_markup=MATH), Axis3DSpec(), Axis3DSpec()),
            ),
        ),
    )
    with pytest.raises(DatovizV04Unsupported, match="axis3d_label 'guide:3d.x'.*markup setter"):
        _text_markup.refuse_unrealized_text_markup(runtime, stand_in, TEXT_MARKUP_CAPABILITIES)
    base = math_scene()
    formula = TextVisual(
        "visual:data-formula",
        [r"$\alpha$"],
        np.asarray([[2.0, 0.0]]),
        CoordinateSpace.DATA,
        markup=MATH,
    )
    linear = replace(
        base,
        visuals=(*base.visuals, formula),
        attachments=(
            *base.attachments,
            VisualAttachment("visual:data-formula", "panel:math", "view:math"),
        ),
    )
    # A DATA formula on a linear panel, and AXES formulas anywhere, are fine.
    _text_markup.refuse_unrealized_text_markup(runtime, linear, TEXT_MARKUP_CAPABILITIES)
    log_view = View2D(
        "view:math",
        "panel:math",
        x_range=(1.0, 100.0),
        y_range=(-1.0, 1.0),
        x_scale=AxisScale.log(),
    )
    for candidate in (
        SimpleNamespace(
            **{
                **vars(stand_in),
                **_scene_fields(linear),
                "views2d": (log_view,),
                "axes3d_guides": (),
            }
        ),
        SimpleNamespace(
            **{
                **vars(stand_in),
                **_scene_fields(linear),
                "attachments": tuple(
                    replace(a, y_domain_id="domain:y2")
                    if a.visual_id == "visual:data-formula"
                    else a
                    for a in linear.attachments
                ),
                "axes3d_guides": (),
            },
        ),
    ):
        with pytest.raises(DatovizV04Unsupported) as error:
            _text_markup.refuse_unrealized_text_markup(runtime, candidate, TEXT_MARKUP_CAPABILITIES)
        assert str(error.value).startswith(
            "GSP_TEXT_MARKUP_DATA_ANCHOR_UNSUPPORTED: DATA formula 'visual:data-formula'"
        )


def _scene_fields(scene) -> dict[str, Any]:
    names = (
        "visuals",
        "views2d",
        "attachments",
        "axis_guides",
        "panel_text_guides",
        "figure_title_guides",
        "colorbar_guides",
        "legend_guides",
    )
    return {name: getattr(scene, name) for name in names}


# ---------------------------------------------------------------------------------------------
# Lowering calls
# ---------------------------------------------------------------------------------------------


def test_style_and_guide_markup_lowering() -> None:
    runtime = _fake_runtime()
    style = runtime.dvz_text_style()
    _text_markup.set_style_markup(runtime, style, TextMarkup.PLAIN)
    assert style.markup == 0 and bytes(style) == bytes(runtime.dvz_text_style())  # untouched
    _text_markup.set_style_markup(runtime, style, MATH)
    assert style.markup == 1 and style.reserved0 == 0
    # A PLAIN style on an old runtime is never touched (no markup attribute needed).
    _text_markup.set_style_markup(runtime, SimpleNamespace(), TextMarkup.PLAIN)
    _text_markup.set_axis_label_markup(runtime, "axis", TextMarkup.PLAIN)
    _text_markup.set_colorbar_title_markup(runtime, "bar", TextMarkup.PLAIN)
    assert runtime.dvz_axis_set_label_markup.calls == []
    assert runtime.dvz_colorbar_set_title_markup.calls == []
    _text_markup.set_axis_label_markup(runtime, "axis", MATH)
    _text_markup.set_colorbar_title_markup(runtime, "bar", MATH)
    assert runtime.dvz_axis_set_label_markup.calls == [("axis", 1)]
    assert runtime.dvz_colorbar_set_title_markup.calls == [("bar", 1)]
    runtime.dvz_axis_set_label_markup = _Function(lambda axis, markup: -1)
    with pytest.raises(DatovizV04Unsupported, match="GSP_TEXT_MARKUP_UNSUPPORTED"):
        _text_markup.set_axis_label_markup(runtime, "axis", MATH)


def test_formula_width_uses_native_measure() -> None:
    runtime = _fake_runtime()
    width = _text_markup.native_text_width_px(
        runtime, "scene", r"$\alpha$", 12.0, runtime.dvz_text_style()
    )
    assert width == 7.5 * len(rb"$\alpha$")
    (_scene, style, _string, extent) = runtime.dvz_text_measure.calls[0]
    assert style._obj.markup == 1 and style._obj.size_px == 12.0
    assert extent._obj.struct_size == 20


def test_legend_measure_routes_formulas_to_native_measure(monkeypatch) -> None:
    from gsp_datoviz import legends

    runtime = _fake_runtime()
    monkeypatch.setattr(legends, "_default_font", lambda dvz, scene: "font")
    monkeypatch.setattr(legends, "_string_width", lambda dvz, font, s, size: 1.0)
    metrics = legends._measure(
        runtime,
        "scene",
        [r"$\sin(x)$", r"$5 plain"],
        r"Model $\mathcal{M}$",
        10.0,
        12.0,
        markups=[MATH, TextMarkup.PLAIN],
        title_markup=MATH,
    )
    assert metrics.widths == (7.5 * len(rb"$\sin(x)$"), 1.0)
    assert metrics.title_width == 7.5 * len(rb"Model $\mathcal{M}$")


# ---------------------------------------------------------------------------------------------
# Real runtimes (GPU-free probe and check)
# ---------------------------------------------------------------------------------------------


def _datoviz():
    return pytest.importorskip("datoviz")


def test_installed_runtime_never_advertises_when_gate_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(_text_markup, "NATIVE_MATHTEXT_QUALIFIED", False)
    dvz = _datoviz()
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(dvz)
    assert diagnostics, "disabled qualification gate must fail closed"
    assert _text_markup.datoviz_text_markups(dvz) == ()
    if not hasattr(dvz, "dvz_text_markup_check"):
        assert diagnostics[0].startswith("datoviz_text_markup_api_missing:")


def test_installed_formula_engine_matches_the_shared_corpus() -> None:
    dvz = _datoviz()
    if not hasattr(dvz, "dvz_text_markup_check"):
        pytest.skip("runtime without the native formula engine")
    assert _text_markup.datoviz_text_markup_probe(dvz) == ()
    data = corpus()
    for case in data["accepted"]:
        assert _text_markup.native_markup_check(dvz, case["text"]) is None, case
    for case in data["refused"]:
        refusal = _text_markup.native_markup_check(dvz, case["text"])
        assert refusal is not None, case
        assert (refusal.code, refusal.construct) == (case["code"], case["construct"]), refusal
        assert refusal.byte_offset <= case["byte_offset_max"]


def test_installed_runtime_measure_diagnostics_or_named_refusal() -> None:
    """Native repair2 interface on the installed wheel (helper level, not qualification)."""
    dvz = _datoviz()
    if not hasattr(dvz, "dvz_text_markup_check"):
        pytest.skip("runtime without the native formula engine")
    if not hasattr(dvz, "dvz_text_measure_check"):
        # An older formula runtime: every formula is refused by name, never measured blind.
        with pytest.raises(DatovizV04Unsupported, match="dvz_text_measure_check_missing"):
            _text_markup.refuse_unrealized_text_markup(dvz, math_scene(), TEXT_MARKUP_CAPABILITIES)
        return
    assert _text_markup.measure_check_diagnostic(dvz) is None
    assert ctypes.sizeof(dvz.DvzTextExtent) == 28 and ctypes.sizeof(dvz.DvzTextMarkupCheck) == 240
    scene = dvz.dvz_scene()
    try:

        def measure(text: str, size: float):
            return _text_markup.native_measure_check(dvz, scene, text, size, dvz.dvz_text_style())

        extent, refusal = measure("$x$", 20.0)
        assert refusal is None and int(extent.struct_size) == 28
        assert extent.width_px > 0 and extent.box_ascent_px >= extent.ascent_px > 0
        _extent, refusal = measure(r"a $\circledS$ b", 12.0)
        assert refusal is not None
        assert (refusal.code, refusal.construct, refusal.byte_offset) == (
            "text.mathtext.missing_glyph",
            "circledS",
            3,
        )
        _extent, refusal = measure("$你$", 12.0)
        assert refusal is not None
        assert (refusal.code, refusal.construct, refusal.byte_offset) == (
            "text.mathtext.missing_glyph",
            "U+4F60",
            1,
        )
        genfrac = r"$\genfrac{}{}{1000}{}{a}{b}$"
        _extent, refusal = measure(genfrac, 12.0)
        assert refusal is not None
        assert (refusal.code, refusal.construct) == ("text.mathtext.limit.space", "genfrac")
        assert measure(genfrac, 24.0)[1] is None
        # Syntax refusals are the check's, with the same code and construct.
        unclosed = r"$\frac{a$"
        checked = _text_markup.native_markup_check(dvz, unclosed)
        measured = measure(unclosed, 12.0)[1]
        assert checked is not None and measured is not None
        assert (measured.code, measured.construct) == (checked.code, checked.construct)
        # A record of the wrong size is rejected and left unwritten.
        record = dvz.DvzTextMarkupCheck()
        record.struct_size = 200
        extent = dvz.DvzTextExtent()
        extent.struct_size = 28
        style = dvz.dvz_text_style()
        style.markup = int(dvz.DVZ_TEXT_MARKUP_MATHTEXT)
        rc = dvz.dvz_text_measure_check(
            scene, ctypes.byref(style), "$你$".encode(), ctypes.byref(extent), ctypes.byref(record)
        )
        assert rc != 0 and bytes(record.code).rstrip(b"\0") == b""
    finally:
        dvz.dvz_scene_destroy(scene)
    # Formula-level refusals retain their native diagnostic on the qualified engine.
    with pytest.raises(DatovizV04Unsupported) as error:
        _text_markup.refuse_unrealized_text_markup(
            dvz, _axis_label_scene(r"a $\circledS$ b"), TEXT_MARKUP_CAPABILITIES
        )
    assert str(error.value).startswith(
        "GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.missing_glyph "
        "construct 'circledS' at byte 3 ("
    )
    _text_markup.refuse_unrealized_text_markup(dvz, math_scene(), TEXT_MARKUP_CAPABILITIES)
    assert _text_markup.datoviz_text_markups(dvz) == TEXT_MARKUP_CAPABILITIES


# ---------------------------------------------------------------------------------------------
# Native offscreen lowering smoke (GPU lock; not qualification)
# ---------------------------------------------------------------------------------------------


def _lowering_session():
    """Use the public product session, without a synthetic capability override."""
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession(request=SessionRequest())
    assert session.capabilities.font_layout_capability.text_markups == TEXT_MARKUP_CAPABILITIES
    return session


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_MATH_LOWERING") != "1",
    reason="requires a native formula runtime and the shared GPU lease",
)
def test_native_lowering_smoke_draws_every_family_offscreen() -> None:
    from PIL import Image

    dvz = _datoviz()
    if not hasattr(dvz, "dvz_text_markup_check"):
        pytest.skip("runtime without the native formula engine")
    shots = os.environ.get("GSP_MATH_SHOTS_DIR")
    images = {}
    for markup in TextMarkup:
        session = _lowering_session()
        try:
            renderer = session.render(math_scene(markup))
            png = bytes(renderer.capture_png_bytes())
        finally:
            session.close()
        if shots:
            with open(os.path.join(shots, f"datoviz-lowering-{markup.value}.png"), "wb") as f:
                f.write(png)
        images[markup] = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    plain, math = images[TextMarkup.PLAIN], images[MATH]
    assert plain.shape == math.shape
    # The same strings read as formulas draw different ink than the literal strings.
    assert np.count_nonzero(np.any(plain != math, axis=2)) > 500


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_MATH_LOWERING") != "1",
    reason="requires a native runtime and the shared GPU lease",
)
def test_product_session_refuses_mathtext_when_gate_is_disabled(monkeypatch) -> None:
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    monkeypatch.setattr(_text_markup, "NATIVE_MATHTEXT_QUALIFIED", False)
    _datoviz()
    with DatovizSession(request=SessionRequest()) as session:
        assert session.capabilities.font_layout_capability.text_markups == ()
        diagnostics = session.capabilities.metadata["datoviz_text_markup_diagnostics"]
        assert diagnostics
        with pytest.raises(DatovizV04Unsupported) as error:
            session.render(math_scene())
        assert str(error.value).startswith(
            "GSP_TEXT_MARKUP_UNSUPPORTED: text_visual 'visual:formula' needs "
            "text.markup.mathtext.v1"
        )
    with DatovizSession(request=SessionRequest()) as session:
        session.render(math_scene(TextMarkup.PLAIN))  # PLAIN draws as before
