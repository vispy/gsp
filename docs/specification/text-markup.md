# Text markup (MathText)

How do you make the x-axis label `Energy $E_0$` render as a formula instead of showing literal dollar signs? Set the axis guide's `label_markup` to `TextMarkup.MATHTEXT`. Every text-bearing record has one optional markup field like this. It defaults to `TextMarkup.PLAIN`, so a scene that never sets it renders exactly as before.

Both the Datoviz and Matplotlib adapters in GSP 1.0.0a1 report support for `text.markup.mathtext.v1`. Each renderer manages its own glyphs and font atlas.

<span id="records"></span>

## Markup modes and fields

Choose one of two `TextMarkup` modes (`GSP-SCENE-056`).

| Member | Value | Meaning |
|---|---|---|
| `PLAIN` | `"plain"` | The string is drawn literally. A `$` is a dollar sign. |
| `MATHTEXT` | `"mathtext"` | The string is read as Matplotlib mathtext, restricted to the approved [v1 subset](#v1-subset). |

A string value (`"plain"`, `"mathtext"`) coerces to the member. Any other value is refused with `GSP_TEXT_MARKUP_INVALID`. The markup is stored next to the string it governs, and the string itself is never rewritten.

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

`Axis3DSpec` payloads include `label_markup` only when it is not `plain`. Default payloads are therefore byte-identical to those written before the field existed, and a payload without the key reads as `plain`.

## Reading a MATHTEXT string

The rules follow Matplotlib (`cbook.is_math_text` and the mathtext grammar), plus two refusals added by the protocol:

| Input | Result |
|---|---|
| Characters outside `$...$` | Plain text |
| `\$` | A literal dollar |
| No unescaped `$` | The whole string is plain text (W1) |
| A positive, even number of unescaped dollars | The string holds math |
| An odd number, such as a lone `$` | Refused with `GSP_TEXT_MARKUP_UNCLOSED_MATH` |
| A string that holds math and spans several lines | Refused with `GSP_TEXT_MARKUP_MULTILINE_MATH`; multiline math is refused (MC1) |
| A MATHTEXT string without math that spans several lines | Allowed |

The odd-count refusal exists because the two possible readings disagree: Matplotlib would draw such a string as plain text, while a native engine refuses it as `syntax.unclosed_math`. Neither result is portable.

Tick labels never take markup. They always use the plain path, including the Unicode superscripts of log ticks.

<span id="v1-subset"></span>

## Supported commands (v1 subset)

The supported subset includes `\binom`, `\genfrac`, `\overset` and `\underset`. For the constructs below, the renderer must reject the formula and identify the construct.

| Construct | Reason |
|---|---|
| `matrix`, `cases` (any `\begin`) | Matrices, cases and multiline math refused |
| `substack` | Stacked subscripts are unsupported |
| `widehat`, `widetilde`, `widebar` | Wide accents are unsupported |
| `newcommand` | macros are out of scope |
| `unknown_command` | commands Matplotlib also refuses (`\displaystyle`, `\limits`, `\tfrac`, ...) |

The shared corpus `conformance/fixtures/math/markup_cases.json` lists strings every MATHTEXT renderer must draw, strings every renderer must refuse, and refusals raised by the protocol itself.

<span id="capability-and-refusals"></span>

## Renderer capability and refusals

A renderer draws MATHTEXT items only if it advertises `text.markup.mathtext.v1` in `FontLayoutCapability.text_markups`. (`GSP-SCENE-057`)

A renderer must never fall back. It does not draw the dollars literally, rasterize the formula by other means, or substitute Unicode. Instead it raises one of these codes:

| Code | Raised when | Message |
|---|---|---|
| `GSP_TEXT_MARKUP_UNSUPPORTED` | The renderer lacks the capability. Every MATHTEXT item is refused before drawing, including items without math, because `\$` must still read as a dollar. | Names the item and the capability. |
| `GSP_TEXT_MARKUP_FORMULA_REFUSED` | The renderer has the capability but refuses one formula. | Carries the renderer code, the construct and the UTF-8 byte offset where the refusal starts. |
| `GSP_TEXT_MARKUP_DATA_ANCHOR_UNSUPPORTED` | The renderer lacks the `transform.anchor_families.v1` support needed to position a DATA formula on a log, symlog or twin axis. | Titles, axis labels, legends, colour bars, and PANEL, AXES or NDC text are not affected. |

Example of a formula refusal:

`GSP_TEXT_MARKUP_FORMULA_REFUSED: axis_label 'guide:x': text.mathtext.unsupported construct 'matrix' at byte 1`

Formula extents feed the same guide reserves as plain text: axis-label bands, the colour-bar title lane, legend rows and title, and panel and figure title reserves. Formulas are live text: they are rescaled with DPR and size, and laid out again only when the string, the markup or the font set changes. Picking is item-level.

There is no public glyph-run capability: `text.glyph_run.v1` is not a GSP capability.

<span id="backends"></span>

## Backend support

| Backend | Advertises `text.markup.mathtext.v1` |
|---|---|
| gsp-matplotlib (reference) | Yes |
| gsp-datoviz | Only on a native runtime that passes the three checks below |
| Browser | No |

### gsp-matplotlib

- MATHTEXT strings are drawn with Matplotlib mathtext.
- PLAIN strings are drawn with `parse_math=False`, so their dollars stay literal.
- The adapter rejects stacked subscripts, wide accents and anything the Matplotlib parser refuses before drawing.

### gsp-datoviz

The adapter checks the native formula engine before it offers this capability.

1. Check for `dvz_text_markup_check`, `dvz_text_measure_check` and the `markup` field of `DvzTextStyle` (48 bytes on x86-64).
2. Check a known formula without using the GPU and confirm that measurement rejects a missing glyph.
3. Check that the adapter enables formula rendering. It can disable this feature even when the runtime supports it.

If the adapter does not report the capability, it rejects `MATHTEXT` requests.

#### Preflight

Formulas are checked before any native object is created, in two GPU-free steps:

1. `dvz_text_markup_check` checks syntax and construct limits. It receives a `DvzTextMarkupCheck` whose `struct_size` is the pinned 240-byte record size, and its refusal carries the code, construct and byte offset.
2. `dvz_text_measure_check` measures each formula at its record's style size and writes the same 240-byte record. It catches the font- and layout-dependent refusals that the parse-only check leaves to measurement: a missing glyph (construct = command or `U+XXXX`), the glyph, assembly, node and depth limits, and the size-dependent `text.mathtext.limit.space`.

Either refusal raises `GSP_TEXT_MARKUP_FORMULA_REFUSED` for the whole item, with the native code, construct, byte offset and message, the owner and the measured size.

GSP never guesses a code or construct; in these cases it raises `GSP_TEXT_MARKUP_UNSUPPORTED` instead:

- The formula runtime lacks `dvz_text_measure_check` or has a different signature, so it cannot report measurement refusals. Its formulas are refused by name, and it does not advertise the capability.
- The call fails without writing its record.

#### Native ABI and lowering

GSP uses only these native records; there is no separate issue record:

| Record | Size | Notes |
|---|---|---|
| `DvzTextMarkupCheck` | 240 bytes | Pinned `struct_size` |
| `DvzTextStyle` | 48 bytes | `markup` at offset 36. The 40-byte compatibility size is the old V0 `DvzTextStyle`. |
| `DvzTextExtent` | 20 bytes, or 28 with the box fields | Box fields are the append-only `box_ascent_px` and `box_descent_px` |

| GSP element | Native mechanism |
|---|---|
| `TextVisual`, titles, the composed legend | `DvzTextStyle.markup` |
| Axis labels | `dvz_axis_set_label_markup` |
| Colour-bar title | `dvz_colorbar_set_title_markup` |
| Legend formula widths | `dvz_text_measure` |

#### 3D axis labels

A nonempty MATHTEXT 3D axis label requires the mathtext capability and the optional binding `dvz_axes3d_set_label_markup(DvzAxes3D*, DvzDim, DvzTextMarkup) -> DvzResult`. If the setter is missing or incompatible, GSP raises `GSP_TEXT_MARKUP_UNSUPPORTED` naming `axis3d_label '<guide>.<axis>'` before the DATA box or 3D axes are created. Plain and empty labels remain usable on older runtimes.

- **Sizing:** preflight converts the guide's axis label size to native logical pixels, or uses the logical 3D style default, then multiplies it by the mean device scale so it matches formula layout at draw time.
- **Setting markup:** on compatible runtimes the adapter sets each dimension's markup after its label string. When an axes handle is reused, plain and empty labels are reset to PLAIN.
- **Visibility:** axis visibility controls drawing and preserves the label's markup.
- **Plain parts:** tick labels and numeric offsets stay plain, including on axes shifted for float32 precision.
- **Limits:** axis labels and explicit tick labels must fit in 127 UTF-8 bytes and contain no NUL.

#### Figure titles

A MATHTEXT figure title sizes its band from the formula line box. The native title reserve is `max(1.2 em, box ascent + box descent) + 2 gaps`. The box comes from `DvzTextExtent.box_ascent_px` and `box_descent_px` (28 bytes) when the runtime provides them. A 20-byte V0 extent reports only ink extents, so GSP keeps the largest band gap the native reserve accepts.

### Browser

The GSP browser recorder cannot record `MATHTEXT` calls. The wire format can carry the markup fields, but the recorder does not expose a way to set them.
