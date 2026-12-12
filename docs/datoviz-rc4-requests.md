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

## Review blocker: translucent axis grids must stay behind data

The scientific-grid review shows native grid lines over opaque bars while Matplotlib places them underneath. Native axis grids have a negative z-layer, but translucent grid color moves them into the transparent composition pass, after opaque data. Sorting within each pass cannot restore the intended underlay order. The RC4 paint phase is after world composition and does not by itself fix generated axis grids.

The native fix should compose generated grids after the panel background and before plot data, preserving source-over alpha, plot clipping, and pan/zoom alignment. Do not mask the defect by making grid colors opaque or moving selected bars into paint: those choices change style or other ordering and query contracts. The GSP adapter can continue to use native axes once this underlay ordering is correct.

Acceptance: render translucent horizontal and vertical grids crossing opaque bars, filled regions, and images; sample covered interior pixels to prove grids do not paint over opaque data while remaining visible in uncovered plot regions. Exercise reversed attachment order, pan/zoom, resize, and more than one panel. Keep spines and labels above data. Check both direct native scenes and installed-wheel GSP scientific-grid output. The currently reviewed development runtime does not satisfy this gate.

## Gallery follow-up: translucent painter order and single coverage (R1, R2)

Native probes of the Matplotlib gallery bridge show two translucency defects.

**R1:** an opaque visual attached after a translucent visual is painted first, because opaque and transparent passes are separate. For example, a translucent band at z1 under an opaque bar at z2 tints the bar. This is the same root cause as the grid underlay blocker above.

**R2:** a self-overlapping translucent stroke is double-covered where it crosses itself; Agg covers it once.

Translucent-over-translucent order and sRGB source-over blending are correct. VisPy2 keeps translucent artists and translucent images mixed with other artists refused until both are fixed.

Acceptance:
- probe pairs in both attachment orders with covered-pixel sampling against Agg;
- a self-crossing translucent stroke has single coverage at the crossing.

## Gallery follow-up: axis visibility and empty ticks (R3, R4)

GSP now realizes `AxisGuide.visible`, `spine_visible`, per-dimension `grid_visible` and `TickSpecKind.NONE` on native axes, using `dvz_axis_set_visible`, `show_spine`, per-axis `dvz_axis_set_grid` and an empty explicit tick record. The gated test `packages/gsp-datoviz/tests/test_native_axis_guide_fields.py` verifies spines, single-axis grids and both-hidden axes. The paired native test also checks the axis label when ticks are empty.

**R3** requires an empty explicit tick record to keep the axis label, as Matplotlib does after `set_xticks([])`. The paired engine now measures and draws the label independently of tick count.

**R4:** hiding one axis removes its whole reserve, so the other axis's end tick label is clipped at the panel edge. Hiding Y also collapses the top margin.

VisPy2 accepts `axis("off")` and labelled or unlabelled axes without ticks. Independently hidden axes still require R4.

Acceptance:
- a labelled no-tick axis keeps its label;
- with one axis hidden, the visible axis's end labels stay inside the panel and the unrelated margins are unchanged.

## Review follow-up: ordered native pointer positions

Fast queued dragging exposed native cursor queries that could observe a later position while delivering an earlier button or motion callback. RC4 commits `227eaff0b` and `536d78c7d` preserve callback coordinates and ordered cursor observations; source inspection and native regression coverage are distinct from downstream acceptance on a selected runtime wheel. GSP also consumes the final release position before clearing its gesture, with direct and coordinated regression coverage. Qualification must exercise rapid queued drags and slower drags in both Matplotlib compatibility entry points and verify the full final displacement.

## Existing final-v0.4 requirement: scientific 3D profile

Keep the approved `spec/scene/slices/V04_SCIENTIFIC_3D_PROFILE.md` and its current handoff as the engine authority. Shared mesh/point/sampled-plane transparency, plane depth/cutout and query/update composition remain engine work before final. This request list does not duplicate that backlog or broaden VisPy2's alpha to expose every engine feature.

Acceptance: the required engine profile closes against the frozen final artifacts; rerun affected downstream transparency, geometry, update and query cases after relevant changes.

## Optional after launch

- General frontmost mesh-face picking: the current sole-mesh extension fails closed when another visual can occlude it. Add depth-aware composition before advertising general picking. Acceptance requires overlapping meshes, reversed draw order, occluders, stable face identities and freshness after updates.
- Exact image texel identity: sampled RGBA does not identify a source texel. Define origin, integer coordinates, bounds and filtering semantics before populating canonical identities. Acceptance requires image extents, reversed axes and edge cases.
- A hosted event-loop step that waits efficiently and leaves closed views alive until consumers unsubscribe could replace downstream one-frame pumping. This is an optional runtime improvement, not a launch blocker: GSP now pumps bounded frames and unsubscribes before app destruction.

## Resolved downstream, with no engine change

RC3 wheel checks exposed ignored initial `DRAG_START` movement and whole-target navigation rectangles on mixed figures. GSP now handles the initial movement and uses each native panel's plot rectangle, refreshed after resize. Its normal interactive loop also preserves routers until Python callback teardown. The exact-wheel live-input check covers raw pointer recognition, horizontal and vertical mixed-panel routing, resize and bounded shutdown. Human GUI acceptance remains separate.


## Buffer and upload handoff checkpoint (2026-12-08)

GSP already uses the published rc3 `dvz_visual_set_data_many` interface for frame
attribute replacements. Payloads are owned copies before the call returns; failed
batches leave retained metadata untouched. Consumer tests cover the batched and
legacy upload paths, rejection ordering, and native dense-data versions and bytes.

The active `rc4/renderer-correctness-performance` lane has committed work for
borrowed-frame tokens (`13ab6b83c`) and device-preferred allocation/staged upload
(`2a622a2e6`), plus further dirty changes. No wheel from that lane was available at
this checkpoint. Source-level performance results are not release qualification,
and GSP does not adopt its provisional interfaces or borrow upload storage.

The mutability hints already present in rc3 are advisory; the reviewed code does
not consume them for placement. Adding hints downstream would not establish a
performance gain. Keep the existing copied-write ownership and qualified runtimes.

Integration can resume once the engine owner supplies a clean source revision,
exact Release wheel and digest, copied/borrowed lifetime guarantees, completion and
failure semantics, and the affected platform/memory results. Then re-run GSP's
installed-wheel upload, frame failure, byte readback and visual checks. Do not build
or regenerate bindings in the active engine checkout on behalf of this consumer.
