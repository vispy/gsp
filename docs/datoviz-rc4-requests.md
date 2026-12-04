# Datoviz requests for RC4 review

These are requests for maintainer review after RC3 publication. No Datoviz files were changed during downstream preparation. The first GSP/VisPy2 alpha targets the agreed bounded plotting scope; new engine features below are not silently added to its requirements.

## Requested before the coordinated launch: panel titles

VisPy2 can author a title, but `gsp-datoviz` reports `panel_text_title_unsupported_no_public_renderer_path`. Scientists cannot use the same titled figure with both backends. Launch examples currently omit titles and retain explicit text annotations.

The existing Datoviz design in `spec/api/GSP_VISPY2_FUTURE_WORK.md` proposes a retained title using annotation and panel-layout machinery. Please review that bounded slice for RC4. It needs copied text lifetime, stable identity, additive top reserve, resize and visibility updates, frame snapshot participation, guide hit behavior and clean destruction. Refresh bindings before downstream integration. GSP should initially advertise adapted title support, with no promise of identical fonts or layout.

Acceptance: a titled multi-panel VisPy2 figure renders visible titles through an exact Datoviz wheel; axes and colorbar reserves coexist; text, visibility and resize changes update geometry; teardown is clean. Until accepted, titles remain explicitly unsupported on Datoviz and supported through Matplotlib.

## Existing final-v0.4 requirement: scientific 3D profile

Keep the approved `spec/scene/slices/V04_SCIENTIFIC_3D_PROFILE.md` and its current handoff as the engine authority. Shared mesh/point/sampled-plane transparency, plane depth/cutout and query/update composition remain engine work before final. This request list does not duplicate that backlog or broaden VisPy2's alpha to expose every engine feature.

Acceptance: the required engine profile closes against the frozen final artifacts; rerun affected downstream transparency, geometry, update and query cases after relevant changes.

## Optional after launch

- General frontmost mesh-face picking: the current sole-mesh extension fails closed when another visual can occlude it. Add depth-aware composition before advertising general picking. Acceptance requires overlapping meshes, reversed draw order, occluders, stable face identities and freshness after updates.
- Exact image texel identity: sampled RGBA does not identify a source texel. Define origin, integer coordinates, bounds and filtering semantics before populating canonical identities. Acceptance requires image extents, reversed axes and edge cases.
- A hosted event-loop step that waits efficiently and leaves closed views alive until consumers unsubscribe could replace downstream one-frame pumping. This is an optional runtime improvement, not a launch blocker: GSP now pumps bounded frames and unsubscribes before app destruction.

## Resolved downstream, with no engine change

RC3 wheel checks exposed ignored initial `DRAG_START` movement and whole-target navigation rectangles on mixed figures. GSP now handles the initial movement and uses each native panel's plot rectangle, refreshed after resize. Its normal interactive loop also preserves routers until Python callback teardown. The exact-wheel live-input check covers raw pointer recognition, horizontal and vertical mixed-panel routing, resize and bounded shutdown. Human GUI acceptance remains separate.
