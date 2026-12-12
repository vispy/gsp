# Text markup (MathText)

PLAN-MATH-1 stage M4. This page adds one optional field to each text-bearing record.
Every new field defaults to `TextMarkup.PLAIN`, so a scene that does not set one renders as before.
Glyph runs, glyph indices and atlas data stay renderer-internal (ADR-0043, revising ADR-0016).

## Records

`GSP-SCENE-056`: `TextMarkup` has two members.

- `PLAIN` (`"plain"`) draws the string literally. A `$` is a dollar sign.
- `MATHTEXT` (`"mathtext"`) reads the string as Matplotlib mathtext, restricted to the approved v1 subset.

The markup is stored next to the string it governs. The string itself is never rewritten.

| Record | Field | Governs |
|---|---|---|
| `TextVisual` | `markup` | every item of `texts` |
| `AxisGuide` | `label_markup` | `label_text` (tick labels stay plain) |
| `PanelTextGuide` | `markup` | `text` (titles) |
| `FigureTitleGuide` | `markup` | `text` |
| `ColorbarGuide` | `label_markup` | `label`, the colour-bar title (tick labels stay plain) |
| `LegendGuide` | `title_markup` | `title` |
| `LegendEntry` | `markup` | `label` |
| `Axis3DSpec` | `label_markup` | `label_text` (tick labels stay plain) |

A string value (`"plain"`, `"mathtext"`) coerces to the member. Any other value is refused with `GSP_TEXT_MARKUP_INVALID`.

`Axis3DSpec` payloads carry `label_markup` only when it is not `plain`. Default payloads are therefore byte-identical to earlier ones, and a payload without the key reads as `plain`.

### Reading a MATHTEXT string

These are Matplotlib's rules (`cbook.is_math_text` and the mathtext grammar), plus two protocol refusals:

- Characters outside `$...$` are plain text, and `\$` is a literal dollar. A string with no unescaped `$` is all plain text (W1).
- A string holds math when its number of unescaped dollars is positive and even.
- An odd count, such as a lone `$`, is refused with `GSP_TEXT_MARKUP_UNCLOSED_MATH`. Matplotlib would draw it as plain text, but a native engine refuses `syntax.unclosed_math`, so neither reading is portable.
- A string that holds math must be on one line, otherwise it is refused with `GSP_TEXT_MARKUP_MULTILINE_MATH`. Multiline math is refused (MC1). A MATHTEXT string without math may still span lines.
- Tick labels never take markup: they always use the plain path, including the Unicode superscripts of log ticks.

### v1 subset

The supported commands are those of FORMULA_ENGINE_SPEC (v1), PLAN-MATH-SCOPE-1 R1, F1–F8, W1–W3 and N1–N3: `\binom`, `\genfrac`, `\overset` and `\underset`. Each renderer refuses anything outside this set, by construct name.

| Construct | Reason |
|---|---|
| `matrix`, `cases` (any `\begin`) | MC1: matrices, cases and multiline math refused |
| `substack` | N4 deferred |
| `widehat`, `widetilde`, `widebar` | N5 deferred |
| `newcommand` | macros are out of scope |
| `unknown_command` | commands Matplotlib also refuses (`\displaystyle`, `\limits`, `\tfrac`, ...) |

The shared corpus `conformance/fixtures/math/markup_cases.json` lists strings that every MATHTEXT renderer must draw, strings that every renderer must refuse, and protocol-level refusals.

## Capability and refusals

`GSP-SCENE-057`: A renderer draws MATHTEXT items only when it advertises `text.markup.mathtext.v1` in `FontLayoutCapability.text_markups`.

- If the capability is missing, every MATHTEXT item is refused before drawing, including items without math, because `\$` must still read as a dollar. The code is `GSP_TEXT_MARKUP_UNSUPPORTED`, and the message names the item and the capability.
- A renderer must never fall back. It does not draw the dollars literally, rasterize the formula elsewhere, or substitute Unicode.
- A renderer that has the capability but refuses one formula reports `GSP_TEXT_MARKUP_FORMULA_REFUSED`. The message carries the renderer code, the construct and the UTF-8 byte offset where the refusal starts, for example: `GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.unsupported construct 'matrix' at byte 1`.
- A formula placed in DATA units on a panel whose text anchors the renderer cannot transform is refused with `GSP_TEXT_MARKUP_DATA_ANCHOR_UNSUPPORTED`. These panels are log, symlog and twin-bound panels, until `transform.anchor_families.v1`. Titles, axis labels, legends, colour bars, and PANEL, AXES or NDC text are not affected.

Formula extents feed the same guide reserves as plain text: axis-label bands, the colour-bar title lane, legend rows and title, and panel and figure title reserves. Formulas are live text. They are rescaled with DPR and size, and laid out again only when the string, the markup or the font set changes. Picking is item-level.

There is no public glyph-run capability. `text.glyph_run.v1` is not a GSP capability.

## Backends

- **gsp-matplotlib** (reference) advertises `text.markup.mathtext.v1`.
    - MATHTEXT strings are drawn with Matplotlib mathtext.
    - PLAIN strings are drawn with `parse_math=False`, so their dollars stay literal.
    - The deferred N4/N5 commands, and anything Matplotlib's parser refuses, are refused by construct before drawing.
- **gsp-datoviz** advertises the capability only on a runtime whose native formula engine passes three checks:
    - the probe: `dvz_text_markup_check`, `dvz_text_measure_check`, the 48-byte (x86-64) `DvzTextStyle` with `markup`, a GPU-free check of a known formula, and a missing glyph refused at measurement;
    - the native qualification baseline: F11 Option A, source `3c715cc03`, wheel SHA256 `977b16aa2680c35512765d7ef2e5771892c58bf9b55bc1a9523c7868e544afa0`, 1,850 native tests and 319 native/WASM check-and-measure parity rows;
    - the adapter qualification gate, enabled after that baseline passed. Disabling it refuses MATHTEXT even on a compatible runtime.

    This baseline qualifies the native component. A changed combined runtime still needs its own integration, package and rendering checks. Browser stage-1 recording continues to refuse MATHTEXT; accepting its appended style fields in the wire schema does not enable formula recording.

    Formulas are pre-checked before any native object is created, in two GPU-free steps:
    1. `dvz_text_markup_check` checks syntax and construct limits. It is passed a `DvzTextMarkupCheck` whose `struct_size` is the pinned 240-byte record size, and its refusal carries the code, construct and byte offset.
    2. `dvz_text_measure_check` measures each formula with its record's style size and writes the same 240-byte record. It catches the font- and layout-dependent refusals that the parse-only check (FORMULA_ENGINE_SPEC §5.3) leaves to measurement: a missing glyph (construct = command or `U+XXXX`), the glyph, assembly, node and depth limits, and the size-dependent `text.mathtext.limit.space`.

    Either refusal raises `GSP_TEXT_MARKUP_FORMULA_REFUSED` for the whole item, with the native code, construct, byte offset and message, the owner and the measured size.
    A formula runtime without `dvz_text_measure_check`, or with a different signature, cannot report measurement refusals. Its formulas are refused by name with `GSP_TEXT_MARKUP_UNSUPPORTED`, and it does not advertise the capability.
    If the call fails without writing its record, the item is refused with `GSP_TEXT_MARKUP_UNSUPPORTED`; GSP never guesses a code or construct.

    The native ABI used is only `DvzTextMarkupCheck` (240 bytes), `DvzTextStyle` (48 bytes, `markup` at 36) and `DvzTextExtent` (20 bytes, or 28 with the box fields). The 40-byte compatibility size is the old V0 `DvzTextStyle`; there is no separate issue record.
    Lowering uses `DvzTextStyle.markup` for `TextVisual`, titles and the composed legend, `dvz_axis_set_label_markup` for axis labels and `dvz_colorbar_set_title_markup` for the colour-bar title.
    Legend formula widths come from `dvz_text_measure`.
    A nonempty MATHTEXT 3D axis label requires the existing mathtext capability and the optional binding `dvz_axes3d_set_label_markup(DvzAxes3D*, DvzDim, DvzTextMarkup) -> DvzResult`. A missing or incompatible setter produces `GSP_TEXT_MARKUP_UNSUPPORTED` naming `axis3d_label '<guide>.<axis>'` before the DATA box or 3D axes are created. Plain and empty labels remain usable on older runtimes.
    Formula preflight converts the guide's axis label size to native logical pixels or uses the logical 3D style default. It multiplies either size by the mean device scale, matching formula layout at draw time. On compatible runtimes the adapter sets each dimension's markup after its label string, resetting plain and empty labels to PLAIN when reusing an axes handle. Axis visibility controls drawing and preserves the label's markup. Tick labels and numeric offsets stay plain, including on axes shifted for float32 precision. Axis labels and explicit tick labels must fit in 127 UTF-8 bytes and contain no NUL.
    A MATHTEXT figure title sizes its band from the formula line box. The native title reserve is `max(1.2 em, box ascent + box descent) + 2 gaps`. The box comes from the append-only `DvzTextExtent.box_ascent_px` and `box_descent_px` (28 bytes, native NM4-01 fix) when the runtime has them. A 20-byte V0 extent reports only ink extents; GSP then keeps the largest band gap the native reserve accepts.
    Older runtimes refuse MATHTEXT by capability name.
- **Browser**: no capability. The stage-1 call vocabulary has no markup wrapper.
