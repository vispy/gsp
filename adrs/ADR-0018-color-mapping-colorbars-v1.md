# ADR-0018 - Color mapping and colorbars v1

## Status

Accepted

## Context

S026 follows the accepted visual-family baseline through S025. The project already supports scalar
`ImageVisual` data through a narrow gray/clim path, but broad color systems risk copying Matplotlib
`ScalarMappable`/`Normalize` internals or Datoviz shader/slot details into public GSP protocol.

Color mapping also affects query/readback: a hit must be able to report the source scalar value,
normalized/clipped value, and displayed RGBA without reverse-engineering backend colors.

## Decision

S026 accepts a small public scalar color system:

- `ColorScale` is the shared semantic mapping resource for scalar-to-color behavior.
- `ColorMapRef` v1 supports named canonical GSP colormaps only.
- Accepted colormap ids are `gray`, `viridis`, `magma`, `plasma`, `inferno`, and `cividis`.
- Each accepted colormap is defined by a canonical 256-entry RGBA uint8 lookup table.
- `LinearNormalize` is the only strict v1 normalization policy. It requires finite `vmin < vmax`
  and clipping to the endpoint colors.
- Protocol scenes must use explicit limits. Auto/percentile limits are producer conveniences only
  and must be resolved before emitting GSP.
- `ScalarColorEncoding` is an alternative encoding for a specific visual color slot. It is mutually
  exclusive with RGBA on that same slot.
- Strict v1 scalar visual slots are scalar `ImageVisual` texels, `PointVisual.color`, and
  `MarkerVisual.fill`.
- `MeshVisual.face_color` scalar encoding is capability-gated for strict 2D flat meshes.
- Segment/path scalar strokes, marker stroke scalar colors, text scalar colors, mesh vertex scalar
  colors, categorical palettes, legends, log/symlog/power/two-slope/boundary norms, NaN/masked/bad
  colors, custom under/over colors, and embedded/user LUT resources are deferred.
- `ColorbarGuide` is a semantic guide linked to a `ColorScale`, not a data visual, backend mappable,
  or layout object. It supports orientation, placement, label, explicit ticks, and explicit tick
  labels.
- Scalar query/readback uses `gsp.scalar-color-query@0.1`; colorbar ramp query uses
  `gsp.colorbar-query@0.1` when guide-query capability supports it.
- Backends may pre-map eager finite scalar arrays to RGBA as an explicit adaptation, but must retain
  scalar source values server-side if they claim scalar query/readback support.

## Consequences

Workers can implement deterministic validation, canonical LUT sampling, Matplotlib reference output,
scalar query/readback, visual QA cases, and Datoviz capability diagnostics without freezing a broad
backend-specific color architecture. Existing `ImageVisual(gray, clim)` behavior can be treated as a
compatibility mapping to `ColorScale(gray, LinearNormalize(vmin, vmax))`, while new S026 scenes use
explicit color scales.

## Accepted additive revision: listed palettes and extremes (13 December 2026)

The maintainer approved the full color-family plan on 13 December 2026. Its first core milestone
adds an owned `ListedPalette` variant, unclipped linear normalization and `ExtremeColors`. The
original v1 defaults and query payload remain available. This addendum does not imply adapter
support: readers must preflight `gsp.color-plan@0.2` and refuse unsupported fields before allocation.

Listed palettes use indexed lookup, preserve every RGBA8 row and alpha, and identify content by
shape and bytes rather than their descriptive label. Core limits them to 65,536 rows; adapters may
advertise smaller limits. Special colors apply before encoding alpha, once. Unspecified under/over
colors resolve to the first/last rows; unspecified bad is transparent black. The finite-only first
slice reserves bad colors for the subsequent validity milestone.

`ColorScale.to_dict/from_dict` introduces a strict standalone resource codec. Legacy semantics use
`gsp.color-scale@0.1`; new semantics use `@0.2` with mandatory `gsp.color-plan@0.2`. Unknown versions,
fields and capabilities fail closed, and v1 cannot encode listed tables or unclipped normalization.
No existing full-scene transport is replaced. Query `gsp.scalar-color-query@0.2` carries palette size,
content identity, scene revision, nullable row/special selection and semantic provenance; the
original `@0.1` record is unchanged.

The second core milestone adds half-open `BoundaryNormalize` bins and independent shared
`ContourBands` geometry metadata. Guide bodies, spacing, coordinate transform and inversion are
explicit. The common guide plan and source-address inspection retain exact band/bin identity;
continuous query coordinates are absent for bins. Standalone band and guide codecs reject unknown
versions/fields; old guide defaults and positional fields remain intact. Drawn ends, validity and
log scalar normalization remain subsequent milestones, not inferred from these records.

The third core milestone adds owned scalar validity with explicit invalid provenance and drawn
end geometry independent of normalizer extension regions. End-length auto policies survive updates
and retain the source basis even when a log contour changes its effective guide-axis transform.
Shared guide inversion/hit semantics cover body and ends; adapters still own physical shape picking,
resource lifetime and measured pixels. Finite source addresses remain inspectable through masks;
nonfinite source provenance never invents a JSON numeric value.

The fourth core milestone adds stock logarithmic scalar mapping, independent guide coordinates,
explicitly empty major ticks, and per-label major/minor plain/math modes. This extends the original
colorbar tick restriction using the existing restricted mathtext capability; axis tick markup remains
unchanged. Source precision differences at rounded log endpoints are diagnosed by importers rather
than changing authored GSP source-comparison semantics or failing valid authored scenes.

The fifth core milestone adds source cell identity across triangle expansion, measured guide query
results, full-scene semantic fingerprints and pure atomic color-replacement descriptors. All new
array fields and guide policies participate in fingerprints and invalidation. Old frame/point update
capabilities do not silently acquire this behavior. Complete replacement can add/remove masks and
labels on otherwise legacy scenes; renderers separately preflight capabilities and retain ownership
of native allocations, candidate swap, failure rollback and teardown. No core CPU validation result
establishes backend pixel, lifecycle or original-gallery qualification.
