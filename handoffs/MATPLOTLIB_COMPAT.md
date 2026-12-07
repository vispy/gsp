# Matplotlib compatibility handoff for GSP

Status: reconciled implementation planning, 7 December 2026. Datoviz fixes and performance work remain owned by the independent RC4 lane. This handoff authorizes no native change or release expansion. The next deliverable is the bounded 2D bridge design and its GSP contracts, not the entire research roadmap.

Companions: VisPy2 `handoffs/MATPLOTLIB_COMPAT.md` and `handoffs/MATPLOTLIB_BRIDGE_2D.md`; Datoviz `agents/now/HANDOFF_MATPLOTLIB_COMPAT_RC4.md` and its addendum. Preserve their separate ownership.

## Evidence and current baseline

The research lives in the sibling `vispy2-mpl-compat` worktree, `research/matplotlib-compat` at `b0657a6`. Start with `experiments/matplotlib_compat/README.md`, the handoff documents and `UPSTREAM_ISSUES.md` (U1–U26). Original GSP evidence used snapshot `a9a19f8`; the reconciliation starts from GSP `4972c82` and VisPy2 `ee185b0`.

The 32-figure research corpus reported 28 Supported and 4 Approximate outputs using selective CPU fallback. Supported is not a GPU-coverage claim. The study also measured retained view updates on a discrete GPU; timings are workload/device-specific, and early research timings measured submission rather than GPU completion. Keep benchmark identities, synchronization method, first-frame latency and CPU decoration cost with every performance claim.

## G1 Reverified adapter findings

| Study finding | Current disposition | Acceptance evidence |
|---|---|---|
| U1: native Y ticks/data misregistered | Already fixed by `8e4c059`; do not reopen from the old snapshot alone. | All eight `test_native_axis_landmarks.py` cases passed on the preserved `9a4178116` development wheel, including sizes, device scales and requested titles. |
| U2: RGBA image alpha ignored | Confirmed downstream defect. Image lowering did not enable blending; transparent texels overwrote the underlay. Configure blending from uploaded RGBA alpha using the existing adapter helper. | Cross-backend pixel controls over a colored underlay at alpha 0/128/255; opaque images stay on the opaque path; upload bytes remain unchanged. |
| U3: Matplotlib grid hides data | Confirmed downstream defect. Native axis zorder 1.5 covered semantic attachment layers 0 and below. Place grid-bearing axes below attached data without changing peer attachment ordering. | Raster controls at attachment layers 0 and -3, before and after navigation. |

Tests: `gsp-matplotlib/tests/test_compatibility_regressions.py`, native image-lowering unit cases in `gsp-datoviz/tests/test_datoviz_v04_protocol_renderer.py`, and `gsp-datoviz/tests/test_native_axis_landmarks.py`. Native pixel checks are opt-in under `GSP_COMPAT_NATIVE_TESTS=1` and require the shared GPU lease. Record exact wheels; this development-wheel result does not qualify the RC4 agent's later build.

The GSP grid policy draws grids below attached data. It does not reproduce every possible Matplotlib `axisbelow`/patch/image ordering. The bridge must inspect the source figure's actual artist order and fall back when its bounded compositing model cannot preserve it.

## G2 Coordinate precision

GSP positions already accept float32 or float64. VisPy2 `_positions()` currently casts to float32 before submission; native uploads also have float32 boundaries. Preserve source precision before diagnosing which protocol addition is necessary.

Start with float64 extraction and a timestamp-window regression around 1.7e9. Specify rebase origin, coordinate spaces, tick values, inverse queries, retained updates and view changes before adding a view/resource-origin contract. Subtracting an origin after the float32 cast cannot recover lost information. Do not append an origin to an axis label as a permanent substitute for correct coordinates.

## G3 Missing observations

Keep finite geometry in GSP. The existing `PathVisual.path_lengths` represents disconnected finite subpaths. The bridge/producer should split NaNs and masked observations before creating GSP visuals. Define leading/trailing gaps, repeated missing values, isolated observations and entirely missing input. A native NaN behavior change is not required for this bounded lowering.

Do not relax raw protocol validation to admit non-finite vertices. Any later missing-data resource contract needs its own demonstrated use case. Acceptance: no segments bridge gaps, finite fitting remains correct, and both adapters preserve subpath identity and style association.

## Minimum additions for the first 2D bridge

The initial G6 offscreen layer primitive and same-target retained updates now
exist under ADR-0039 (`scene.figure_image_layers.v1`). Navigation, resize/frame
coordination and the remaining proposed contracts still need implementation
before production bridge code relies on them.

The [bounded bridge contracts and feasibility report](MATPLOTLIB_BRIDGE_CONTRACTS.md)
now specify G6/G12/G13, ownership, failure handling and implementation acceptance.
Public-API probes passed on both published RC3 and the preserved development
wheel. No new native API blocks this synchronous 2D profile; public GSP contracts
still need implementation, and final RC4 artifact qualification remains required.

### G6 Figure-space image layers and retained image updates

The bridge needs transparent CPU decoration rasters below and above data, positioned in render-target coordinates independently of DATA pan/zoom. Specify logical/physical sizes, pixel origin, clipping, straight RGBA8 alpha, explicit ordering against panel data, and color-pipeline behavior. Premultiplied input requires explicit conversion or a separately declared contract.

Add a bounded optional retained image-update contract with stable identity for unchanged dimensions/format. Size/format changes use explicit replacement with safe old-resource teardown. Update multiple layers and view state coherently; do not make a full scene rebuild the steady-state path. Prototype the required native public image/viewport operations first; report any engine gap to the RC4 owner.

Full-figure layers do not imply arbitrary overlap between semantic data panels. G5 is separate.

### G12 Navigation and frame coherence

A public GSP interaction boundary is missing from the original prerequisite list. The bridge must receive navigation intent or participate before a view is committed, synchronize Matplotlib limits, prepare decorations, and commit matching GPU view/layer state as one frame revision.

An observer notified after a native view has already been presented cannot guarantee coherence. Specify callback ownership, cancellation, failure recovery, feedback-loop suppression, teardown and query/layout freshness. Do not expose private adapter binding objects to VisPy2. Retained image replacement alone does not solve this boundary.

### G13 Capability and fallback decisions

Allow the bridge to ask whether the installed session realizes required image layers, updates, view transforms and frame transactions. Unsupported behavior is explicit. Artist support/route reports are producer metadata, not new renderer capabilities for every Matplotlib artist class.

## Deferred geometry contracts

- **G4 Filled paths:** evaluate explicit CPU tessellation to existing meshes/primitives before adding a new visual family. Holes, fill rules, winding, self-intersections and curve flattening need precise acceptance. CPU triangulation is a valid lowering when it preserves the requested fill semantics.
- **G5 Overlapping panels:** only add with explicit stacking, clipping, input hit routing and query rules. The first 2D slice routes unsupported overlapping compositions to CPU.
- **G7 Projective 3D views:** valuable later, but not a prerequisite for the initial 2D slice. Define matrices, homogeneous coordinates, clip/depth conventions and queries. The study's subpixel centroid registration proves projection alignment, not full depth/transparency parity. Camera-cancelling transforms remain prototype evidence, not the production contract.

## After identified Datoviz RC4 support

- **G8 Update-frequency hints:** optional resource advice, with unchanged update correctness and explicit fallback when the native hint is absent.
- **G9 Dense-line modes:** define width units and disclosed representation changes before mapping stroked/thin/envelope modes. A thin mode is not automatically equivalent to `lw=1` across scales. Reduction must be explicit and preserve its declared view-dependent guarantees.
- **G10 Transparent output:** qualify alpha-preserving capture on the selected native artifact before advertising notebook/savefig support through the accelerated bridge.
- **G11 Remove workarounds selectively:** record exact runtime/source support and rerun their controls. Do not delete precision rebasing or finite subpath lowering merely because a different engine issue is fixed. Keep dense-stroke, fixed-controller/depth, cast and texture-size workarounds until their actual replacements pass.

## Suggested sequence and stopping point

Finish G1 verification/fixes, settle G2/G3 lowering and the G6/G12/G13 contracts, then implement the explicitly selected 2D scatter/image slice with the VisPy2 owner. Requalify U2 on the RC4 agent's selected artifact later. G4/G5/G7 and the full plotting roadmap stay deferred.

Use reduced corpus controls with deliberate failures, per-column extents, ink-masked differences, actual pixel blending and upload/resource counters. Inspect real outputs on both adapters. Measure first presented frame and completed view updates separately. Stop at a reviewable bounded bridge plan and green adapter fixes; production bridge implementation needs its next explicit task selection.
