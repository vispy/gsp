# Proposed contracts for the bounded 2D bridge

Status: layers and coordinated frames implemented, 7 December 2026. ADR-0039
accepts `FigureImageLayer` / `FigureLayerSession`; ADR-0040 adds
`scene.frame_updates.v1`, synchronous preparation, retained view/layer commits,
safe resize replacement and hosted navigation. Picking remains unsupported.
The broader Matplotlib extraction bridge and performance qualification remain
separate work. The original design requirements below describe that direction;
the accepted bounded APIs and limits are authoritative in ADR-0039/0040.
Companion: [compatibility handoff](MATPLOTLIB_COMPAT.md).

## Decision and ownership

The first bridge can use existing public Datoviz operations. It does not need to
wait for every RC4 handoff. GSP must first expose figure layers, retained frame
updates and a synchronous preparation boundary. VisPy2 owns Matplotlib extraction,
source lifetime, routing and decoration rendering; adapters own native resources.
Core stays independent of Matplotlib, Datoviz and VisPy2.

One integration owner accepts these contracts and their failure tests before
production consumers depend on them. The initial adapter slice is independent
of bridge extraction. It adds no Matplotlib source-figure controller or extractor.

## G6: figure image layers

Introduce an optional figure-level layer record, independent of DATA-space
`ImageVisual` and semantic panel allocation. The initial profile accepts:

- Stable layer ID, phase (`underlay` or `overlay`) and integer order. Underlays
  precede all data panels; overlays follow them. Equal-order layers use stable
  source order. This does not support arbitrary CPU/GPU interleaving.
- Immutable straight RGBA8 pixels: uint8, height × width × 4, row zero at the top.
  The first profile covers the whole target and clips to it. Pixel dimensions
  equal the resolved physical framebuffer dimensions; geometry uses logical
  target dimensions and the actual target scale, with no second DPI conversion.
- Explicit encoded-sRGB color and straight alpha. The first compatibility profile
  uses legacy sRGB blending to match the Agg proof. Premultiplied input requires
  conversion before submission; it must not be interpreted silently as straight.
- No automatic margins, axes, ticks, titles or backgrounds from the layer itself.
  The bridge profile must suppress backend decorations that the CPU layers own.
  Semantic guide combinations that would introduce a second authority are
  rejected or explicitly routed to CPU in the first profile.

Adapters may realize layers differently. Matplotlib can use figure images;
Datoviz can use full-target panels with VIEW-coordinate image attachments.
Backend handles never enter VisPy2 or core records. Overlapping semantic panels,
arbitrary image rectangles and general layer groups are separate extensions.

## Retained frame update

An optional caller-owned session extension accepts a complete immutable update:
scene identity, expected committed revision, source generation, resolved layout
identity, candidate View2D state, and the complete decoration layer pair. Naming
of public Python types/methods is deferred to API review; these fields and their
semantics are required.

Same-shape updates preserve layer/resource identity. Dimension changes explicitly
replace storage while retaining semantic layer identity. Adapters release replaced
resources only after their last use completes, and release remaining resources
on session close. Navigation must not replace or rewrite retained scatter data.

Preflight checks identities, capabilities, pixel dimensions and formats before
mutating backend state. Adapters hold rendering during the multi-part commit.
A successful receipt identifies an accepted scene revision, not GPU completion
or physical presentation. Queries must not claim freshness for a mismatching
layout/view revision. Bridge picking remains unsupported in the first profile.

The minimum state machine is `READY → PREPARING → COMMITTING → READY`.
Preparation cancellation returns to the previous coherent state. Preparation
failure before mutation can also leave it intact. Failure after any backend
mutation enters `HELD`; drawing stays disabled until the owner restores a full
coherent revision or closes the session. A restore failure terminates the bridge
session. Never resume drawing unconditionally in `finally`. This is a frame
coherence guarantee, not general GPU rollback. After resize/surface loss, it
guarantees no new incoherent frame, not retention of the old framebuffer at the
new extent.

## G12: synchronous preparation before acceptance

Provide one removable preparation handler per participating scene. The request
contains scene/base revision, source generation, proposed View2D changes,
resolved target/layout metrics and the refresh reason (navigation, resize, DPI,
explicit source invalidation). It runs synchronously on the owning GUI thread,
before GSP accepts the new canonical view/controller revision or requests a draw.
It returns a matching frame update or cancellation; exceptions are failures.

In the native adapter, the current insertion point is before `_apply_event` in
`navigation.py` assigns `self.view`, updates controller revision, calls
`accept_navigation_result`, or applies retained navigation. Keep intent reduction
separate from acceptance. Do not enable automatic native panzoom in parallel.
The bridge owns synchronization and rollback of its Matplotlib source limits;
GSP cannot roll back arbitrary foreign artist side effects.

The Matplotlib adapter must guard its limit callbacks, since ordinary limit
notifications occur after limits mutate. Restore cancelled limits, suppress
feedback loops, and never issue `draw_idle` while preparation is incomplete.
Serialize source changes and coalesce obsolete generations before preparation;
reject stale base revisions/layouts at commit. A cancelled gesture must resync
the controller baseline. Asynchronous stale-decoration frames are not admitted.

Subscriptions have an explicit owner and idempotent close. Close disconnects
input/source callbacks before destroying resources and cancels pending requests.
Reentrant preparation is rejected or queued, never recursively committed.
An after-frame notification may report submission/completion only as supported by
the backend; it cannot substitute for this preparation handler.

## G13: capabilities and fallback

Advertise support only after implementation and conformance tests exist for
figure layers, retained replacements and coordinated View2D frame updates. Do
not add speculative registry entries now. Capability checks precede resource
creation. Missing support produces an explicit route/fallback reason under
caller policy. Artist classifications remain producer metadata.

If the source order cannot be represented as underlay/data/overlay, rasterize
that axes composition on CPU. If cross-axes overlap invalidates local fallback,
rasterize the affected figure. Reduced or zero acceleration must be disclosed.
General 3D matrices, dense rendering hints and transparent whole-window capture
are not prerequisites for this profile.

## Feasibility evidence and limits

Run `tools/check_bridge_feasibility.py --backend matplotlib|datoviz
--output-dir NEW_EMPTY_DIRECTORY` with an installed environment. Native runs
require the shared GPU lease and an identified native wheel. The tool is an
isolated public-API experiment, not a new bridge API or an adapter integration test.

On 7 December, all three environments passed six pixel checks and eight completed
offscreen frames per run:

| Runtime | Native library SHA256 | Result |
|---|---|---|
| Matplotlib Agg | Not applicable | Pass |
| Published Datoviz 0.4.0rc3 | `a5545004267269792dc8e7b93e625556124c2443a5bbcba195291f65a71c85c5` | Pass |
| Datoviz 0.4.0rc4.dev0 DEBUG, source `9a4178116` | `8c66fa3694431466f2c5f11de9a2f15b87fe8afbe7c40429b87e78782f381431` | Pass |

Installed GSP baseline: `2885be8af299c12d6a7d732e5eb0ff58872d186f`;
VisPy2 baseline: `c11f35e660b5ce84bccc1d3bd837535f72401bb8`. The probe does not
import their adapter implementations. Full reports, logs and images are retained
outside the repositories in `qualification/2026-12-07-bridge-feasibility/`, under
`matplotlib-final`, `native-development-final` and `native-rc3-final`.

Checks cover top-left orientation, half-alpha compositing, overlay occlusion of
data, unchanged same-shape layer identity, coordinated domain/layer generations,
resize from 320×240 to 400×300, and scale 1.25 yielding 500×375 physical pixels.
Injected failure after changing the domain and underlay prevents the next draw;
capture remains the previous coherent frame. Explicit recovery updates both
layers before rendering. The negative control prepares in the native frame
callback / Matplotlib draw event: the first capture retains the old generation,
and only the second contains the new one.

The native point identity stays stable and the Python facade observes exactly
three initial data-attribute writes, with none during these view/layer changes.
This is not a measurement of physical Vulkan transfers. Resize creates six total
sampled fields and retires four after completed captures; the final two belong
to scene teardown. Matplotlib checks retained artist identity and unchanged
offset/color/size arrays. Its resource counts describe image artists, not GPU
fields. Validation layers were unavailable on the native development run.

AI inspection of actual initial, coordinated-navigation and fractional-scale
images found the expected layer ordering, margins, alpha strip and landmark
placement without clipping or seams. These are proof fixtures, not a new release
review candidate. Human review decisions and existing dashboard media are unchanged.
The experiment does not establish physical-window presentation coherence,
latency thresholds, asynchronous scheduling, shared axes, or arbitrary source
mutation; those remain production acceptance requirements.

## Handoff to the independent Datoviz RC4 owner

No blocking native API addition was found for this synchronous hosted 2D path.
The proven primitives are VIEW-coordinate images, sampled-field data replacement,
explicit View2D domains, synchronous routed input callbacks, render suspension,
render-once without input polling, scaled resize and completed RGBA capture.

The native frame callback is after rendering and therefore unsuitable as the
preparation hook. GSP must control acceptance and rendering through the existing
input path. The current GSP `app_run(..., 1)` loop needs integration with that
guard; simply flushing decorations after it is insufficient.

The RC4 owner can continue independently. Once a final identified RC4 artifact is
available, rerun this probe and the native adapter qualification against that
exact artifact. Physical presentation receipts, richer asynchronous scheduling
and engine transfer/timing instrumentation are optional later requirements,
not reasons to block the first GSP implementation. No Datoviz source file was
changed or rebuilt for this evidence.

## Implementation acceptance and next commits

1. Initial offscreen records and same-target retained updates are implemented
   under ADR-0039, with alpha/order/origin, invalid dimensions, resource identity,
   partial failure, teardown and disabled-capability tests. Resized storage
   replacement still belongs to the coordinated update slice below.
2. Synchronous preparation and commit guards are implemented under ADR-0040.
   Controls cover hosted navigation, shared axes/inversion, resize/device scale,
   stale revisions/generations, cancellation, partial failure, feedback suppression
   and callback teardown. Native resource retirement uses completed capture on
   resize; ordinary navigation retains fields and data visuals.
3. Then add lazy VisPy2 extraction/routing and the first scatter/image bridge.
   Validate installed wheels, source preservation, CPU fallback, completed-frame
   timings and real still/motion output before requesting maintainer review.

These are dependency boundaries, not promises of three equally sized commits.
Source extraction and GSP adapter writes can have separate owners after the
interfaces are accepted. Final RC4 artifact qualification is the only engine
handoff required for release acceptance of this path; unrelated native work need
not finish before GSP/VisPy2 development proceeds.


## Shared controller milestone — 2026-12-07

Implemented paired `scene.frame_outcomes.v1` notifications and a shared VisPy2
`MatplotlibController`, with snapshot ownership by default and explicit live
ownership. Both modes use matching committed outcomes, rather than revision
inference. The caller owns the session; the controller owns only its producer
subscription. Hosted setup detaches that subscription on failure.

Navigation, shared/inverted axes, resize and fractional device scale prepare one
coherent view/layout/decoration frame. Reflow starts from a stable source layout
seed, avoiding accumulated tight-layout drift. Live publication preserves source
canvas identity, reference DPI and layout policy; data/style/topology edits and a
Matplotlib canvas/manager backend remain deferred. Layouts outside fixed panel
allocations fail explicitly. Live source canvases currently require DPR 1.

Native resize completion and retirement now follow canonical acceptance and its
producer outcome. A later completion failure holds the renderer while the already
accepted receipt remains committed; this is not physical presentation evidence.
The active Datoviz RC4 checkout was not edited or rebuilt for this milestone.

Reproduce the installed-wheel comparison with
`vispy2/examples/matplotlib_controller.py --backend matplotlib|datoviz --output DIR`.
Without `--output`, the example hosts the same live controller. The dark review
page adds **Matplotlib live controller**. Local evidence, exact wheel hashes,
independent Agg comparisons, GUI resize captures and isolated browser autosave
checks are in `qualification/2026-12-07-mpl-controller` in the shared Viz workspace.
The next compatibility step is the Matplotlib canvas/manager shell on this
controller; data mutations and further accelerated artist families remain separate
bounded follow-ups. Native upload performance stays with the independent RC4 lane.
