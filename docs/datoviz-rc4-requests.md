# Datoviz requests for RC4 review

These requests track integration after RC3 publication. Native startup and panel-title implementation are now maintainer-approved RC4 work. The first GSP/VisPy2 alpha targets the agreed bounded plotting scope; new engine features below are not silently added to its requirements.

## Requested before the coordinated launch: panel titles

Published Datoviz RC3 has no retained title API and keeps the explicit unsupported diagnostic. RC4 source now implements the title API; GSP probes its bindings and enables adapted title rendering when available.

The implementation follows `spec/api/GSP_VISPY2_FUTURE_WORK.md`: copied text, stable identity, additive top reserve, resize and visibility updates, frame snapshots, guide hit behavior and clean destruction. Bindings are regenerated before downstream validation. GSP advertises adapted support, without title queries or identical font/layout metrics.

Acceptance: a titled multi-panel VisPy2 figure renders visible titles through an exact Datoviz wheel; axes and colorbar reserves coexist; text, visibility and resize changes update geometry; teardown is clean. Exact-wheel and visual acceptance remain required before release promotion.

## Startup and precompiled shaders

The first-frame investigation identified runtime compilation of legacy blend shaders as a
major startup cost. The RC4 implementation precompiles those variants and adds runtime
compilation diagnostics and regression guards. Keep shader compilation at build time for
these supported paths. Qualification of the selected RC4 wheel must check the first presented
frame and unexpected runtime-compilation diagnostics; an already warm renderer does not
establish cold-start performance. Earlier development-wheel timings are not a latency promise
for another machine or a later build.

## Existing final-v0.4 requirement: scientific 3D profile

Keep the approved `spec/scene/slices/V04_SCIENTIFIC_3D_PROFILE.md` and its current handoff as the engine authority. Shared mesh/point/sampled-plane transparency, plane depth/cutout and query/update composition remain engine work before final. This request list does not duplicate that backlog or broaden VisPy2's alpha to expose every engine feature.

Acceptance: the required engine profile closes against the frozen final artifacts; rerun affected downstream transparency, geometry, update and query cases after relevant changes.

## Optional after launch

- General frontmost mesh-face picking: the current sole-mesh extension fails closed when another visual can occlude it. Add depth-aware composition before advertising general picking. Acceptance requires overlapping meshes, reversed draw order, occluders, stable face identities and freshness after updates.
- Exact image texel identity: sampled RGBA does not identify a source texel. Define origin, integer coordinates, bounds and filtering semantics before populating canonical identities. Acceptance requires image extents, reversed axes and edge cases.
- A hosted event-loop step that waits efficiently and leaves closed views alive until consumers unsubscribe could replace downstream one-frame pumping. This is an optional runtime improvement, not a launch blocker: GSP now pumps bounded frames and unsubscribes before app destruction.

## Resolved downstream, with no engine change

RC3 wheel checks exposed ignored initial `DRAG_START` movement and whole-target navigation rectangles on mixed figures. GSP now handles the initial movement and uses each native panel's plot rectangle, refreshed after resize. Its normal interactive loop also preserves routers until Python callback teardown. The exact-wheel live-input check covers raw pointer recognition, horizontal and vertical mixed-panel routing, resize and bounded shutdown. Human GUI acceptance remains separate.
