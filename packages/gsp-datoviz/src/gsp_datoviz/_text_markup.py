"""PLAN-MATH-1 stage M4: GSP text markup lowered onto the native Datoviz formula engine.

Lowering (FORMULA_ENGINE_SPEC section 5):

- ``TextVisual``, panel titles, the figure title and the composed legend text set
  ``DvzTextStyle.markup = DVZ_TEXT_MARKUP_MATHTEXT``; PLAIN leaves the style untouched, so
  PLAIN lowering is byte-identical to earlier releases;
- axis labels (primary, twin and secondary) call ``dvz_axis_set_label_markup``;
- 3D axes set or reset each dimension with the optional ``dvz_axes3d_set_label_markup``;
- the colour-bar title calls ``dvz_colorbar_set_title_markup``;
- tick labels never take markup (U-05);
- legend label widths of formulas come from ``dvz_text_measure`` (GPU-free).

Before any native object is created, every formula is pre-checked in two GPU-free steps:

1. ``dvz_text_markup_check`` validates syntax and construct limits (parse-only since native
   repair2, FORMULA_ENGINE_SPEC section 5.3).
2. ``dvz_text_measure_check`` lays the formula out with its actual style (size, default
   fonts) and reports font- and layout-dependent refusals in the same 240-byte
   ``DvzTextMarkupCheck`` record: a missing glyph (construct = command or ``U+XXXX``), a
   glyph, assembly, node or depth limit, or the size-dependent ``text.mathtext.limit.space``.

Either refusal is reported as ``GSP_TEXT_MARKUP_FORMULA_REFUSED`` with the native code,
construct, byte offset and message, the owning item and the measured size; the whole item is
refused. A runtime without ``dvz_text_measure_check`` (or with a different signature) cannot
give these diagnostics: its formulas are refused by name with
``GSP_TEXT_MARKUP_UNSUPPORTED`` rather than measured blind with ``dvz_text_measure``.

Nothing is drawn approximately: no literal dollars, no raster, no Unicode substitution.

Capability (F-12 plus a qualification gate). ``text.markup.mathtext.v1`` is advertised
only when all of the following hold:

1. the symbols and constants exist;
2. the ctypes records match the pinned LP64 or wasm32 layout, with
   ``dvz_text_style().struct_size`` of 48 (40 on wasm32) and PLAIN by default;
3. the check accepts a known formula and refuses a matrix;
4. ``dvz_text_measure_check`` exists with the pinned signature, and a glyph missing from
   the built-in fonts is refused with ``text.mathtext.missing_glyph`` (native audit F8/F9);
5. ``NATIVE_MATHTEXT_QUALIFIED`` is set after the approved F11 placement decision
   and qualification of the repaired native formula wheel. Disabling it fails closed.

The original engine (faddf8f84) passes checks 1 to 3 but fails 4. Record sizes alone never
advertise.

Native ABI used (LP64; only ``DvzTextStyle`` differs on wasm32, see ``_native_abi``):

- ``DvzTextMarkupCheck`` (240 bytes): the caller sets ``struct_size`` to ``ctypes.sizeof``
  of the bound class, which the probe has matched against the pinned size. Native writes
  ``code``, ``construct``, ``byte_offset`` and ``message``; with any other size it writes
  nothing and fails.
- ``dvz_text_measure_check(scene, style, string, DvzTextExtent*, DvzTextMarkupCheck*)``
  (native repair2, additive): ``dvz_text_measure`` is the same call without the record.
- ``DvzTextStyle`` (48 bytes): ``markup`` at 36, ``reserved0`` at 40. The 40-byte
  compatibility size is the old V0 ``DvzTextStyle``, which native reads up to ``markup``.
  GSP always passes the current style from ``dvz_text_style()``.
- ``DvzTextExtent``: 20 bytes (V0, ink ascent and descent), or 28 bytes with the
  append-only ``box_ascent_px``/``box_descent_px`` of the formula line box (native
  NM4-01 fix, repair2). Box fields are used only when the bound record has them at their
  pinned offsets (20 and 24) and ``struct_size`` is 28. Otherwise, figure title reserves
  fall back to bisecting the accepted gap.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from gsp.protocol import (
    TEXT_MARKUP_CAPABILITIES,
    AxisScaleKind,
    Axes3DDiagnosticCode,
    CoordinateSpace,
    FormulaRefusal,
    MarkupItem,
    TextMarkup,
    TextMarkupDiagnosticCode,
    TextVisual,
    formula_refusal_message,
    is_formula,
    negotiate_text_markup,
    scene_markup_items,
    scene_uses_text_markup,
)

from ._native_abi import field_offset, native_abi, record_size
from ._probe_runtime import probe_runtime
from ._state import DatovizV04Unsupported

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gsp.protocol import Axes3DGuide, CanvasSize
    from gsp.scene import Scene

NATIVE_TEXT_MARKUP_SYMBOLS = (
    "dvz_text_markup_check",
    "dvz_text_measure",
    "dvz_text_style",
    "dvz_axis_set_label_markup",
    "dvz_colorbar_set_title_markup",
)
NATIVE_TEXT_MARKUP_CONSTANTS = ("DVZ_TEXT_MARKUP_PLAIN", "DVZ_TEXT_MARKUP_MATHTEXT")
# Pinned LP64 layouts: native-formula repair bindings (ctypes_abi.json, rc4/native-formula-repair
# ebd616544), equal to the faddf8f84 wheel. ``_native_abi`` translates them for wasm32.
NATIVE_TEXT_MARKUP_RECORDS: tuple[tuple[str, int, tuple[tuple[str, int], ...]], ...] = (
    ("DvzTextStyle", 48, (("struct_size", 0), ("markup", 36), ("reserved0", 40))),
    (
        "DvzTextMarkupCheck",
        240,
        (
            ("struct_size", 0),
            ("flags", 4),
            ("status", 8),
            ("code", 12),
            ("construct", 76),
            ("byte_offset", 108),
            ("message", 112),
        ),
    ),
)
NATIVE_TEXT_STYLE_SIZE = 48
# DvzTextExtent: V0 (20 bytes, ink extents) or with the NM4-01 box extents (28 bytes).
NATIVE_TEXT_EXTENT_FIELDS = (
    ("struct_size", 0),
    ("flags", 4),
    ("width_px", 8),
    ("ascent_px", 12),
    ("descent_px", 16),
)
NATIVE_TEXT_EXTENT_BOX_FIELDS = (("box_ascent_px", 20), ("box_descent_px", 24))
NATIVE_TEXT_EXTENT_SIZES = (20, 28)
# Qualification baseline: native 3c715cc03 (F11 Option A), 1850 native tests,
# 981 ASan CPU tests and 319 native/WASM check-and-measure parity rows. Checked wheel:
# SHA256 977b16aa2680c35512765d7ef2e5771892c58bf9b55bc1a9523c7868e544afa0.
# Per-runtime ABI, syntax and missing-glyph probes remain mandatory.
NATIVE_MATHTEXT_QUALIFIED = True
# GPU-free behaviour probes.
_PROBE_ACCEPT = r"$\frac{1}{2} + \sqrt{x}$"
_PROBE_REFUSE = (r"$\begin{matrix}1\end{matrix}$", "matrix", 1)
# F8/F9: a codepoint outside the built-in text and math fonts must be refused at check time.
_PROBE_MISSING_GLYPH = ("$你$", "text.mathtext.missing_glyph")
# Native repair2 (7c32ce178): measurement with the diagnostic record, required by the preflight.
NATIVE_TEXT_MEASURE_CHECK = "dvz_text_measure_check"


# ---------------------------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------------------------


def _record_diagnostics(dvz: Any) -> list[str]:
    out: list[str] = []
    if native_abi() is None:
        return [
            "datoviz_text_markup_abi_unpinned_target: only the LP64 and wasm32 Emscripten "
            "layouts are pinned"
        ]
    for name, size, offsets in NATIVE_TEXT_MARKUP_RECORDS:
        size = record_size(name, size)
        cls = getattr(dvz, name, None)
        try:
            actual = ctypes.sizeof(cls) if cls is not None else None
        except TypeError:
            actual = None
        if actual != size:
            out.append(f"datoviz_text_markup_record_size:{name}={actual}!={size}")
            continue
        for field_name, offset in offsets:
            offset = field_offset(name, field_name, offset)
            descriptor = getattr(cls, field_name, None)
            if getattr(descriptor, "offset", None) != offset:
                out.append(f"datoviz_text_markup_record_field:{name}.{field_name}!=@{offset}")
    extent = getattr(dvz, "DvzTextExtent", None)
    try:
        extent_size = ctypes.sizeof(extent) if extent is not None else None
    except TypeError:
        extent_size = None
    if extent_size not in NATIVE_TEXT_EXTENT_SIZES:
        out.append(f"datoviz_text_markup_record_size:DvzTextExtent={extent_size}!=20|28")
    else:
        fields: tuple[tuple[str, int], ...] = NATIVE_TEXT_EXTENT_FIELDS
        if extent_size == 28:
            fields = (*fields, *NATIVE_TEXT_EXTENT_BOX_FIELDS)
        for field_name, offset in fields:
            if getattr(getattr(extent, field_name, None), "offset", None) != offset:
                out.append(
                    f"datoviz_text_markup_record_field:DvzTextExtent.{field_name}!=@{offset}"
                )
    check = getattr(dvz, "dvz_text_markup_check", None)
    argtypes = tuple(getattr(check, "argtypes", None) or ())
    check_cls = getattr(dvz, "DvzTextMarkupCheck", None)
    if check_cls is not None and (
        len(argtypes) != 3 or getattr(argtypes[2], "_type_", None) is not check_cls
    ):
        out.append(
            "datoviz_text_markup_check_signature: expected (char*, markup, DvzTextMarkupCheck*)"
        )
    return out


def datoviz_text_markup_probe(dvz: Any) -> tuple[str, ...]:
    """F-12 probe (symbols, layout, GPU-free behaviour); empty when it passes."""
    missing = [
        name
        for name in (*NATIVE_TEXT_MARKUP_SYMBOLS, *NATIVE_TEXT_MARKUP_CONSTANTS)
        if not hasattr(dvz, name)
    ]
    if missing:
        return (f"datoviz_text_markup_api_missing:{','.join(missing)}",)
    records = _record_diagnostics(dvz)
    if records:
        return tuple(records)
    try:
        style = dvz.dvz_text_style()
        style_size = record_size("DvzTextStyle", NATIVE_TEXT_STYLE_SIZE)
        if int(style.struct_size) < style_size:
            return (f"datoviz_text_markup_style_size:{int(style.struct_size)}<{style_size}",)
        if int(style.markup) != int(dvz.DVZ_TEXT_MARKUP_PLAIN) or int(style.reserved0) != 0:
            return ("datoviz_text_markup_style_default_not_plain",)
        if native_markup_check(dvz, _PROBE_ACCEPT) is not None:
            return ("datoviz_text_markup_check_refused_known_formula",)
        text, construct, offset = _PROBE_REFUSE
        refused = native_markup_check(dvz, text)
        if refused is None or refused.construct != construct or refused.byte_offset != offset:
            return (f"datoviz_text_markup_check_accepted_or_misnamed:{refused!r}",)
    except Exception as exc:  # noqa: BLE001 - any binding failure means "not realized"
        return (f"datoviz_text_markup_probe_failed:{type(exc).__name__}",)
    return ()


def datoviz_text_markup_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Why this runtime does not advertise ``text.markup.mathtext.v1`` (empty when it does)."""
    dvz = probe_runtime(dvz)
    probe = datoviz_text_markup_probe(dvz)
    if probe:
        return probe
    out: list[str] = []
    measure_check = measure_check_diagnostic(dvz)
    if measure_check is not None:
        out.append(measure_check)
    else:
        try:
            text, code = _PROBE_MISSING_GLYPH
            refused = native_markup_check(dvz, text)
            if refused is None:
                # A parse-only check (spec 5.3, repair2) leaves missing glyphs to measure.
                scene = dvz.dvz_scene()
                try:
                    _extent, refused = native_measure_check(
                        dvz, scene, text, 0.0, dvz.dvz_text_style()
                    )
                finally:
                    dvz.dvz_scene_destroy(scene)
            if refused is None or refused.code != code:
                out.append(
                    "datoviz_text_markup_unqualified:missing_glyph_accepted_at_check_and_measure "
                    "(native formula audit F8/F9 open, faddf8f84 NOT READY)"
                )
        except Exception as exc:  # noqa: BLE001
            out.append(f"datoviz_text_markup_probe_failed:{type(exc).__name__}")
    if not NATIVE_MATHTEXT_QUALIFIED:
        out.append(
            "datoviz_text_markup_unqualified:qualification gate disabled; "
            "native formula capability is unavailable"
        )
    return tuple(out)


def datoviz_text_markups(dvz: Any) -> tuple[str, ...]:
    """``FontLayoutCapability.text_markups`` for this runtime."""
    return TEXT_MARKUP_CAPABILITIES if not datoviz_text_markup_diagnostics(dvz) else ()


# ---------------------------------------------------------------------------------------------
# GPU-free check and measure
# ---------------------------------------------------------------------------------------------


def _c_string(raw: Any) -> str:
    return bytes(raw).split(b"\0", 1)[0].decode("utf-8", "replace")


def native_markup_check(dvz: Any, text: str) -> FormulaRefusal | None:
    """``dvz_text_markup_check`` of one MATHTEXT string; ``None`` when supported."""
    record = dvz.DvzTextMarkupCheck()
    record.struct_size = ctypes.sizeof(dvz.DvzTextMarkupCheck)  # pinned by the probe
    rc = dvz.dvz_text_markup_check(
        text.encode("utf-8"), int(dvz.DVZ_TEXT_MARKUP_MATHTEXT), ctypes.byref(record)
    )
    if rc == 0:
        return None
    code = _c_string(record.code) or "text.mathtext.internal"
    return FormulaRefusal(
        code, _c_string(record.construct), int(record.byte_offset), _c_string(record.message)
    )


def measure_check_diagnostic(dvz: Any) -> str | None:
    """Why this runtime cannot give measure-time diagnostics (``None`` when it can).

    The preflight needs ``dvz_text_measure_check`` bound as
    ``(scene, style, char*, DvzTextExtent*, DvzTextMarkupCheck*)`` with the probed records.
    """
    function = getattr(dvz, NATIVE_TEXT_MEASURE_CHECK, None)
    if function is None:
        return (
            "datoviz_text_markup_unqualified:dvz_text_measure_check_missing (measure-time "
            "code, construct and byte offset are required; dvz_text_measure reports none)"
        )
    argtypes = tuple(getattr(function, "argtypes", None) or ())
    extent_cls = getattr(dvz, "DvzTextExtent", None)
    check_cls = getattr(dvz, "DvzTextMarkupCheck", None)
    if (
        len(argtypes) != 5
        or extent_cls is None
        or check_cls is None
        or getattr(argtypes[3], "_type_", None) is not extent_cls
        or getattr(argtypes[4], "_type_", None) is not check_cls
    ):
        return (
            "datoviz_text_markup_measure_check_signature: expected "
            "(scene, style, char*, DvzTextExtent*, DvzTextMarkupCheck*)"
        )
    return None


def native_measure_check(
    dvz: Any, scene: Any, text: str, size_px: float, style: Any
) -> tuple[Any, FormulaRefusal | None]:
    """``dvz_text_measure_check`` of one MATHTEXT string with its actual style.

    Returns the extent and ``None`` when the formula lays out, else the native refusal
    (code, construct, byte offset, message) exactly as written in the check record. The
    caller must have checked :func:`measure_check_diagnostic`. Raises
    :class:`DatovizV04Unsupported` if the runtime fails without writing the record.
    """
    style.size_px = float(size_px)
    style.markup = int(dvz.DVZ_TEXT_MARKUP_MATHTEXT)
    extent = dvz.DvzTextExtent()
    extent.struct_size = ctypes.sizeof(dvz.DvzTextExtent)
    record = dvz.DvzTextMarkupCheck()
    record.struct_size = ctypes.sizeof(dvz.DvzTextMarkupCheck)  # pinned by the probe
    rc = int(
        getattr(dvz, NATIVE_TEXT_MEASURE_CHECK)(
            scene,
            ctypes.byref(style),
            text.encode("utf-8"),
            ctypes.byref(extent),
            ctypes.byref(record),
        )
    )
    if rc == 0:
        return extent, None
    code = _c_string(record.code)
    if not code:
        raise DatovizV04Unsupported(
            f"{TextMarkupDiagnosticCode.UNSUPPORTED.value}: dvz_text_measure_check returned "
            f"{rc} without writing its diagnostic record (measure-time diagnostics unavailable)"
        )
    return extent, FormulaRefusal(
        code, _c_string(record.construct), int(record.byte_offset), _c_string(record.message)
    )


def _measure_rc(
    dvz: Any,
    scene: Any,
    text: str,
    size_px: float,
    style: Any,
    markup: TextMarkup = TextMarkup.MATHTEXT,
) -> tuple[int, Any]:
    style.size_px = float(size_px)
    style.markup = int(dvz.DVZ_TEXT_MARKUP_MATHTEXT) if markup is TextMarkup.MATHTEXT else 0
    extent = dvz.DvzTextExtent()
    extent.struct_size = ctypes.sizeof(dvz.DvzTextExtent)
    rc = dvz.dvz_text_measure(
        scene, ctypes.byref(style), text.encode("utf-8"), ctypes.byref(extent)
    )
    return int(rc), extent


def native_text_width_px(dvz: Any, scene: Any, text: str, size_px: float, style: Any) -> float:
    """``dvz_text_measure`` width of a MATHTEXT string (logical px, GPU-free)."""
    return native_text_extent(dvz, scene, text, size_px, style)[0]


def native_text_extent(
    dvz: Any, scene: Any, text: str, size_px: float, style: Any
) -> tuple[float, float, float]:
    """``dvz_text_measure`` (width, ascent, descent) of a MATHTEXT string (logical px)."""
    rc, extent = _measure_rc(dvz, scene, text, size_px, style)
    if rc != 0:
        raise DatovizV04Unsupported(
            f"{TextMarkupDiagnosticCode.FORMULA_REFUSED.value}: dvz_text_measure refused {text!r}"
        )
    return float(extent.width_px), float(extent.ascent_px), float(extent.descent_px)


def native_text_box_extent(
    dvz: Any, scene: Any, text: str, size_px: float, style: Any, markup: TextMarkup
) -> tuple[float, float] | None:
    """Measured font/formula line box (ascent, descent) in logical px, or None on a V0 ``DvzTextExtent``.

    NM4-01: native reserves use the formula box, not the ink extent. Only a 28-byte record
    with ``box_ascent_px``/``box_descent_px`` at their pinned offsets carries it.
    """
    cls = getattr(dvz, "DvzTextExtent", None)
    if cls is None or ctypes.sizeof(cls) != 28:
        return None
    if any(
        getattr(getattr(cls, n, None), "offset", None) != o
        for n, o in NATIVE_TEXT_EXTENT_BOX_FIELDS
    ):
        return None
    rc, extent = _measure_rc(dvz, scene, text, size_px, style, markup)
    if rc != 0:
        code = (
            TextMarkupDiagnosticCode.FORMULA_REFUSED
            if markup is TextMarkup.MATHTEXT
            else TextMarkupDiagnosticCode.UNSUPPORTED
        )
        raise DatovizV04Unsupported(f"{code.value}: dvz_text_measure refused {text!r}")
    if int(extent.struct_size) != 28:
        return None  # the runtime wrote only the V0 fields
    return float(extent.box_ascent_px), float(extent.box_descent_px)


def native_formula_box_extent(
    dvz: Any, scene: Any, text: str, size_px: float, style: Any
) -> tuple[float, float] | None:
    """Measure the native formula line box, or return None for the V0 extent record."""
    return native_text_box_extent(dvz, scene, text, size_px, style, TextMarkup.MATHTEXT)


# ---------------------------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------------------------


def set_style_markup(dvz: Any, style: Any, markup: TextMarkup) -> None:
    """Set ``DvzTextStyle.markup`` for MATHTEXT; PLAIN leaves the default style untouched."""
    if markup is TextMarkup.MATHTEXT:
        style.markup = int(dvz.DVZ_TEXT_MARKUP_MATHTEXT)


def set_axis_label_markup(dvz: Any, axis: Any, markup: TextMarkup) -> None:
    """``dvz_axis_set_label_markup`` for a MATHTEXT axis label (after its string is set)."""
    if markup is not TextMarkup.MATHTEXT:
        return
    rc = dvz.dvz_axis_set_label_markup(axis, int(dvz.DVZ_TEXT_MARKUP_MATHTEXT))
    if rc != 0:
        raise DatovizV04Unsupported(
            f"{TextMarkupDiagnosticCode.UNSUPPORTED.value}: dvz_axis_set_label_markup failed"
        )


def set_colorbar_title_markup(dvz: Any, colorbar: Any, markup: TextMarkup) -> None:
    """``dvz_colorbar_set_title_markup`` for a MATHTEXT colour-bar title."""
    if markup is not TextMarkup.MATHTEXT:
        return
    rc = dvz.dvz_colorbar_set_title_markup(colorbar, int(dvz.DVZ_TEXT_MARKUP_MATHTEXT))
    if rc != 0:
        raise DatovizV04Unsupported(
            f"{TextMarkupDiagnosticCode.UNSUPPORTED.value}: dvz_colorbar_set_title_markup failed"
        )


# ---------------------------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------------------------


def refuse_unrealized_text_markup(
    dvz: Any, scene: Scene, advertised: tuple[str, ...], *, canvas_size: CanvasSize | None = None
) -> None:
    """Refuse, by name, every MATHTEXT item this runtime cannot draw (no fallback)."""
    preflight_axes3d_text(dvz, scene.axes3d_guides)
    if not scene_uses_text_markup(scene):
        return
    missing = negotiate_text_markup(scene, advertised)
    if missing:
        raise DatovizV04Unsupported("; ".join(missing))
    _refuse_nonlinear_data_formulas(scene)
    formulas = [item for item in scene_markup_items(scene) if is_formula(item.text, item.markup)]
    for item in formulas:
        refusal = native_markup_check(dvz, item.text)
        if refusal is not None:
            raise DatovizV04Unsupported(formula_refusal_message(item.kind, item.owner_id, refusal))
    if formulas:
        if any(item.kind == "axis3d_label" for item in formulas):
            # _native_style converts authored canvas pixels to logical pixels,
            # while the default is already logical. text_formula.c then multiplies
            # both by _scene_screen_scale (GSP leaves user_scale at one).
            from .native_api import _resolve_datoviz_canvas_size

            runtime = probe_runtime(dvz)
            logical_scale = screen_scale = 1.0
            if canvas_size is not None:
                canvas = _resolve_datoviz_canvas_size(runtime, canvas_size)
                logical_scale = 0.5 * (
                    canvas.canvas_to_host_scale_x + canvas.canvas_to_host_scale_y
                )
                sx = ctypes.c_float(canvas.device_scale_x).value
                sy = ctypes.c_float(canvas.device_scale_y).value
                screen_scale = ctypes.c_float(0.5 * (sx + sy)).value
            for i, item in enumerate(formulas):
                if item.kind == "axis3d_label":
                    size = (
                        runtime.dvz_axes3d_style().axis_label_size_px
                        if item.size_px is None
                        else ctypes.c_float(item.size_px * logical_scale).value
                    )
                    formulas[i] = replace(item, size_px=ctypes.c_float(size * screen_scale).value)
        _refuse_unmeasurable_formulas(dvz, formulas)


def axes3d_markup_diagnostic(dvz: Any) -> str | None:
    """Check the additive binding without allocating axes or weakening plain support."""
    setter = getattr(dvz, "dvz_axes3d_set_label_markup", None)
    if not callable(setter):
        return "missing markup setter dvz_axes3d_set_label_markup"
    axes = getattr(dvz, "DvzAxes3D", None)
    args = getattr(setter, "argtypes", None)
    if (
        not isinstance(axes, type)
        or not issubclass(axes, ctypes.Structure)
        or not isinstance(args, (list, tuple))
        or tuple(args) != (ctypes.POINTER(axes), ctypes.c_int, ctypes.c_int)
        or getattr(setter, "restype", None) is not ctypes.c_int32
    ):
        return (
            "invalid markup setter signature dvz_axes3d_set_label_markup"
            "(DvzAxes3D*, DvzDim, DvzTextMarkup) -> DvzResult"
        )
    return None


def _check_axes3d_string(text: str, site: str, code: str) -> None:
    # DVZ_AXES3D_LABEL_SIZE includes the terminating NUL. Never parse a formula
    # that the native label or explicit tick buffer would subsequently truncate.
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        raise DatovizV04Unsupported(f"{code}: {site} requires valid UTF-8") from None
    if b"\0" in encoded or len(encoded) >= 128:
        raise DatovizV04Unsupported(f"{code}: {site} requires at most 127 UTF-8 bytes without NUL")


def preflight_axes3d_text(dvz: Any, guides: Iterable[Axes3DGuide]) -> None:
    """Guard both scene negotiation and direct lowering before the DATA box."""
    for guide in guides:
        for name, axis in zip("xyz", guide.axes, strict=True):
            owner = f"{guide.id}.{name}"
            if axis.label_text:
                site = f"axis3d_label {owner!r}"
                code = Axes3DDiagnosticCode.AXES3D_NOT_SUPPORTED.value
                if axis.label_markup is TextMarkup.MATHTEXT:
                    code = TextMarkupDiagnosticCode.UNSUPPORTED.value
                    reason = axes3d_markup_diagnostic(dvz)
                    if reason:
                        raise DatovizV04Unsupported(f"{code}: {site}: {reason}")
                _check_axes3d_string(axis.label_text, site, code)
            for i, label in enumerate(axis.tick_spec.explicit_labels or ()):
                _check_axes3d_string(
                    label,
                    f"axis3d_tick {owner!r}[{i}]",
                    Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID.value,
                )


def _refuse_unmeasurable_formulas(dvz: Any, formulas: list[MarkupItem]) -> None:
    """Measure every formula with its style size before drawing (font/layout refusals).

    ``dvz_text_measure_check`` reports the actual native code, construct and byte offset; the
    whole item is refused with its owner and size. Without it the formulas are refused by
    name: a blind ``dvz_text_measure`` result has no construct to report. Measuring uses a
    throwaway scene on the runtime itself, never a recording facade.
    """
    dvz = probe_runtime(dvz)
    unavailable = measure_check_diagnostic(dvz)
    if unavailable is not None:
        unsupported = TextMarkupDiagnosticCode.UNSUPPORTED.value
        raise DatovizV04Unsupported(
            "; ".join(
                f"{unsupported}: {item.kind} {item.owner_id!r} needs measure-time formula "
                f"diagnostics ({unavailable})"
                for item in formulas
            )
        )
    scene = dvz.dvz_scene()
    try:
        for item in formulas:
            size = float(item.size_px or 0.0)
            _extent, refusal = native_measure_check(
                dvz, scene, item.text, size, dvz.dvz_text_style()
            )
            if refusal is not None:
                at = f"{size:g} px" if size else "the default size"
                detail = f"{refusal.detail}; " if refusal.detail else ""
                refusal = FormulaRefusal(
                    refusal.code,
                    refusal.construct,
                    refusal.byte_offset,
                    f"{detail}dvz_text_measure_check at {at}",
                )
                raise DatovizV04Unsupported(
                    formula_refusal_message(item.kind, item.owner_id, refusal)
                )
    finally:
        dvz.dvz_scene_destroy(scene)


def _refuse_nonlinear_data_formulas(scene: Scene) -> None:
    """DATA-placed formulas need transform.anchor_families.v1 on log/symlog/twin panels."""
    code = TextMarkupDiagnosticCode.DATA_ANCHOR_UNSUPPORTED.value
    visuals = {visual.id: visual for visual in scene.visuals}
    views = {view.id: view for view in scene.views2d}
    for attachment in scene.attachments:
        visual = visuals.get(attachment.visual_id)
        if not isinstance(visual, TextVisual) or visual.markup is not TextMarkup.MATHTEXT:
            continue
        if visual.coordinate_space is not CoordinateSpace.DATA:
            continue
        if not any(is_formula(text, visual.markup) for text in visual.texts):
            continue
        view = views.get(attachment.view_id or "")
        nonlinear = view is not None and (
            view.x_scale.kind is not AxisScaleKind.LINEAR
            or view.y_scale.kind is not AxisScaleKind.LINEAR
        )
        twin = attachment.x_domain_id is not None or attachment.y_domain_id is not None
        if nonlinear or twin:
            raise DatovizV04Unsupported(
                f"{code}: DATA formula {visual.id!r} on a log, symlog or twin panel needs "
                "transform.anchor_families.v1 (coordinate stage S1)"
            )


__all__ = [
    "NATIVE_MATHTEXT_QUALIFIED",
    "NATIVE_TEXT_MARKUP_CONSTANTS",
    "NATIVE_TEXT_EXTENT_BOX_FIELDS",
    "NATIVE_TEXT_EXTENT_SIZES",
    "NATIVE_TEXT_MARKUP_RECORDS",
    "NATIVE_TEXT_MARKUP_SYMBOLS",
    "NATIVE_TEXT_MEASURE_CHECK",
    "datoviz_text_markup_diagnostics",
    "datoviz_text_markup_probe",
    "datoviz_text_markups",
    "measure_check_diagnostic",
    "native_markup_check",
    "native_measure_check",
    "native_formula_box_extent",
    "native_text_extent",
    "native_text_width_px",
    "preflight_axes3d_text",
    "refuse_unrealized_text_markup",
    "set_axis_label_markup",
    "set_colorbar_title_markup",
    "set_style_markup",
]
