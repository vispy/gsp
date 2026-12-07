# ADR-0040: Synchronous coordinated figure frames

Status: accepted

Date: 2026-12-07

## Decision

Add the optional in-process `scene.frame_updates.v1` extension on top of
ADR-0039's figure layers. Core owns immutable requests/updates/receipts and the
synchronous state machine; adapters own input, surfaces, resources and rendering.
VisPy2 imports no concrete adapter. Matplotlib source ownership and extraction
remain producer responsibilities, outside this extension.

`FrameUpdateSession` provides:

```python
subscription = session.on_prepare_frame(prepare, scene_id=scene.id)
receipt = session.refresh_frame(
    scene_id=scene.id,
    expected_revision=session.scene_revision(scene.id),
    source_generation=source_generation,
    views2d=proposed_views,
    canvas_size=requested_size,
)
subscription.close()
```

One exclusive preparer per scene runs on the render/session's owning GUI thread.
It receives a `FrameRequest` containing the scene/base revision, base layout ID,
unique request ID, source generation, reason, complete proposed views and resolved
canvas/layout metrics. It returns `FrameUpdate.from_request(request, layers, ...)`
with the complete known layer set and optionally synchronized views/plot rectangles.
The helper computes canonical view-to-screen transforms, including inversions.
Returning `None` cancels. An exception before commit leaves GSP state unchanged.
The producer restores any foreign source-figure side effects when cancelling or
raising; GSP cannot roll back arbitrary source artists.

Preflight checks the exact issued request, expected scene revision, non-stale
source generation, view/layer topology, physical image sizes, panel allocation,
layout freshness and canonical view transforms. A frame may move plot rectangles
within existing panel allocations; reallocation/topology changes require a render.
Every accepted frame increments the scene revision once. Source generation may
stay the same for navigation, but cannot go backwards. Receipts identify accepted
state, not physical presentation or GPU timing.

## Rendering and failure boundary

The state machine is `READY → PREPARING → COMMITTING → READY`. Target drawing is
held during preparation and commit. Session reentrancy, close/unsubscribe during
a transaction, and operations from another thread are rejected. Cancellation or
source/preflight failure resumes the old coherent frame. A failure after backend
mutation enters `HELD`; it does not resume rendering or advance the revision.
Recovery requires a fresh render or session close. A failed external surface
resize also enters `HELD`, because the old image dimensions no longer fit that
surface. Retention of an old framebuffer across OS resize is not promised.

Datoviz pauses every owned view while replacing domains, panel placements and
layer data. Same-shape updates retain sampled fields and all data visuals.
Resize creates new scene-owned sampled fields, rebinds retained image visuals,
renders/captures a complete coherent frame for every existing view, and only then
destroys old fields. Thus only resize pays for this conservative completion
readback. Failure during the drain retains scene-owned resources until close and
holds rendering. No Vulkan handles cross into protocol or producer records.

Matplotlib retains figure images/data artists, changes limits without emitting
recursive callbacks, and installs the matching layout revision. Target canvas
drawing is guarded during preparation/commit/failure. Ordinary limit callbacks
arrive after mutation: the adapter restores the accepted limits without drawing,
then prepares the complete candidate frame. Direct pan/zoom uses the same path.
Native GSP input callbacks prepare before accepting controller/view revisions;
cancellation resets the current gesture baseline. Shared axes are supplied as a
complete producer-synchronized view set, not inferred from private source objects.

## Hosted use and lifetime

`session.display(scene, frame_preparer=prepare)` opts a layered scene into hosted
navigation and resize. Existing display calls without a preparer still reject
layered scenes. `layout_provider` and `frame_preparer` cannot both own the layout.
Offscreen use registers a preparer and calls `refresh_frame` explicitly. Matplotlib
uses an unmanaged Agg canvas for ordinary offscreen rendering and a managed
backend canvas for display. Native hosted startup checks observed target metrics
before drawing; figure-level resize routing also supports viewless CPU fallback.

Subscriptions close idempotently and release the producer callback. Scene
replacement/session close disconnect input and canvas callbacks before destroying
resources; closed coordinators cannot draw or prepare. Returned backend objects
remain escape hatches, not permission to bypass this contract's draw guard.

Native resize callbacks can precede the cached resolved-size update. The adapter
uses the event's host dimensions/device scale for that transaction, then applies
the matching view size before rendering. Numeric protocol pixel dimensions are
converted with `CanvasSize.resolve()` rounding before uint32 native factories.
Hosted native extent changes must describe the observed host window; this is
not a window-manager resize command. Offscreen targets can be resized explicitly.

## Bounds and compatibility

The profile keeps ADR-0039's linear 2D, straight encoded-sRGB RGBA8 and explicit
underlay/data/overlay ordering. Semantic guides, arbitrary overlap/interleaving,
layer-aware picking and asynchronous stale-decoration frames remain unsupported.
The scalar layout profile requires canvas units matching integer host logical
pixels and a representable uniform device scale. The reference DPI cannot change
in place; host/device DPI changes use device scale with the same reference DPI.
Unsupported canvas policies/metrics fail before backend mutation.
Retained pixel-style conversion must remain compatible, allowing framebuffer
integer-rounding error. An incompatible canvas/style basis requires a new render.

No Datoviz source change or new native API is required. Native capability
advertisement checks the public resize, placement, field, rendering and capture
operations; hosted display separately requires the existing input/window path.
The independent RC4 lane remains responsible for engine fixes and final native
artifact qualification. This change adds no remote command-server schema and
does not implement a Matplotlib-to-VisPy2 extractor.

## Acceptance evidence

Core controls cover stale/cancelled requests, generations, layout/size/topology
rejection, partial commit, reentrancy, thread ownership and cleanup. Cross-backend
pixel controls cover coordinated domains/layers, resize/fractional DPI, shared
axes/inversion, hosted input cancellation/recovery and external-resize failure.
Native facade tests verify unchanged data-attribute uploads and field retirement
after completed capture, including injected upload and completion failures.
Installed-wheel and native qualification run these controls independently of the
research prototype. Actual images and representative hosted frames are inspected
before handoff; offscreen captures do not establish OS presentation timing.
