# ADR-0044: Registry coordinate transforms on 2D views

Status: accepted (revises ADR-0019)

Date: 2026-12-11

## Context

ADR-0019 limited `View2D` to explicit linear limits and required backends to reject
nonlinear semantics. GSP-SCENE-029 later added separable per-axis scales (log, symlog)
that keep the view mapping affine in scaled space. Polar plots need a non-separable map
from (angle, radius) to the plane, and Matplotlib, Datoviz and VisPy2 each expose a
different native transform object. ARCH-XFORM-1 approved a closed registry instead of a
transform graph or producer-supplied functions.

## Decision

- A `View2D` of kind `VIEW2D_PROJECTED` carries one `CoordinateTransform`: a closed
  registry `kind` and its strictly validated named parameters. The v1 registry has one
  entry, `POLAR`. There is no producer-registered, generated or shader-supplied transform.
- The map is DATA -> per-axis scale -> registry projection (float64) -> affine fit to the
  plot box. Ranges, positions, ticks and read-outs stay in DATA units; producer arrays are
  never modified.
- A projected view has an equal-aspect plot box over the tight bounding box of the
  projected region. Cartesian guides, twin domains, secondary axes and view links are
  refused on it in v1. Registry-specific guides (polar) are separate later records.
- `VisualAttachment.interpolation` (CHORD default, DATA) says whether edges follow the
  projection between vertices. DATA on a Cartesian view is accepted and has no effect.
- Each entry has its own capability id (`transform.<kind>.v1`). An adapter advertises an
  id only after qualifying it, and refuses a scene needing a missing id by name, before any
  resources exist. It never draws a Cartesian fallback.
- Producers that need transforms outside the registry send static, pre-transformed scenes
  (a declared adaptation owned by the producer), never live or invertible ones.

ADR-0019 still governs linear views, visual-local affine transforms and query inverse
status. Its rule "backends must reject nonlinear semantics" now reads: backends must
reject nonlinear semantics outside the accepted per-axis scales and registry entries.

## Boundary

`gsp-core` owns the records, validation and the float64 reference math. Adapters own
realization, capability probes and per-attachment diagnostics. See
[the specification](../docs/specification/xform.md).
