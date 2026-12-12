# ADR-0043: MathText markup for TextVisual and guide labels (revises ADR-0016)

Status: accepted (PLAN-MATH-1 stage M4; FORMULA_ENGINE_SPEC and PLAN-MATH-SCOPE-1 approved)

Date: 2026-12-11

## Context

ADR-0016 accepted `TextVisual` as the only public text family and deferred TeX/MathText. PLAN-MATH-1 approves a native formula engine (Matplotlib mathtext subset, option B). PLAN-MATH-SCOPE-1 fixes the v1 command set. GSP needs a way to ask for formulas in labels without exposing how they are laid out.

## Decision

- Add `TextMarkup` (`PLAIN`, `MATHTEXT`) and append-only, default-`PLAIN` markup fields:
    - `markup` on `TextVisual`, `PanelTextGuide`, `FigureTitleGuide` and `LegendEntry`;
    - `label_markup` on `AxisGuide`, `ColorbarGuide` and `Axis3DSpec`;
    - `title_markup` on `LegendGuide`.

  Strings are stored unchanged. Tick labels never take markup.
- MATHTEXT follows Matplotlib's dollar rules. A lone unescaped `$` and multiline math are refused by the protocol, so that every renderer reads a string the same way.
- Capability `text.markup.mathtext.v1` is listed in `FontLayoutCapability.text_markups`. A renderer without it refuses MATHTEXT items by that name. A renderer never falls back to literal dollars, rasters or Unicode substitution.
- ADR-0016's boundary still holds:
    - glyph runs, glyph indices, glyph-id atlas slots, math font sets and SDF/MSDF data stay renderer-internal;
    - there is no public glyph-run record and no `text.glyph_run.v1` capability.
- The approved v1 subset is part of the capability:
    - matrices, cases and multiline math are refused (MC1);
    - `\substack` and the wide accents are deferred and refused by construct name.

  Widening the set needs a new capability version.

## Consequences

- Old scenes and serializations are unchanged. `Axis3DSpec` payloads add `label_markup` only when it is not `plain`.
- gsp-matplotlib is the reference. It uses Matplotlib mathtext for MATHTEXT and draws PLAIN text literally (`parse_math=False`).
- gsp-datoviz lowers markup through `DvzTextStyle.markup` and the guide markup setters. It pre-checks through `dvz_text_markup_check` and advertises only on a qualified, repaired native runtime.
- DATA-placed formulas on log, symlog or twin panels stay refused until `transform.anchor_families.v1`.
- Browser math waits for an authorized WASM wrapper.
