# GSP protocol and backends

GSP is the semantic session layer beneath VisPy2. Producers create immutable `Scene` snapshots;
caller-owned backend sessions select a renderer, validate capabilities, render, display, and
answer queries. A figure or scene never owns a native backend object.

The optional `scene.figure_image_layers.v1` profile adds full-target RGBA
decorations below and above data through `Scene.figure_layers`. Its
`FigureLayerSession.update_figure_layers(layers, expected_revision=revision)`
reuses layer and data resources at the same target size. Check the session's
capabilities before using it. The [scene contract](specification/scene.md#optional-figure-image-layers)
defines alpha, ordering and failure behavior. This first profile is offscreen PNG
only on its own. `scene.frame_updates.v1` adds the synchronous frame boundary
required for hosted navigation and resize.

## Coordinated figure frames

For a scene with figure layers, check `scene.frame_updates.v1` before registering
a preparer. The callback runs synchronously on the owning GUI thread before GSP
accepts new views or requests a draw. It receives resolved physical dimensions
and a proposed layout; return the complete layer set for that request:

```python
from gsp import FrameUpdate

def prepare(request):
    # Producer-owned CPU rendering; preserve the scene's layer IDs and order.
    layers = render_decorations(request)
    return FrameUpdate.from_request(request, layers)
```

`render_decorations` above is supplied by the producer. It must return immutable
`FigureImageLayer` values matching the requested physical framebuffer dimensions.
The callback may pass complete synchronized `views2d` or new plot rectangles to
`FrameUpdate.from_request`; panel allocations and view/layer identities stay fixed.
Returning `None` cancels. Restore foreign source-figure side effects when
cancelling or raising; GSP cannot roll back arbitrary source artists.

For offscreen use, render once, register with
`session.on_prepare_frame(prepare, scene_id=scene.id)`, then call
`session.refresh_frame(expected_revision=revision, source_generation=generation,
views2d=views, canvas_size=size)`. The returned receipt identifies accepted state.
For hosted use, call `session.display(scene, frame_preparer=prepare)` and run the
session as usual. A second `layout_provider` cannot also own frame layout.

Same-shape updates retain layer resources and data visuals. Resize replaces image
storage and retires old native fields only after completed use. Native resize
currently pays for a conservative completion readback; ordinary navigation does
not. Partial backend failure holds drawing until a fresh render or close. The
first profile requires host logical canvas units, uniform device scale and a
fixed reference DPI; device DPI changes use device scale. Layer-aware picking,
asynchronous composition and the Matplotlib-to-VisPy2 extractor remain outside
this API. See the [scene contract](specification/scene.md#optional-coordinated-figure-frames).

For native hosted windows, the frame extent follows the host's observed resize
metrics; `refresh_frame` does not replace a window-manager resize operation.
An incompatible retained style/canvas basis requires a new render. Ordinary
fractional framebuffer rounding is accepted.

## Frame data updates

Check `scene.frame_data_updates.v1` before returning data from a frame preparer.
It extends coordinated frames, so the scene needs figure layers. Pass replacement
`PointVisual` or `ImageVisual` values with the complete layer set:

```python
def prepare(request):
    layers = render_decorations(request)
    visuals = changed_visuals(request)  # producer-owned; only what changed
    return FrameUpdate.from_request(request, layers, visuals=visuals)
```

Data and decorations are accepted together. Replacements are allowed only on
`FrameReason.SOURCE` frames, with a `source_generation` greater than the last
accepted one. Navigation and resize frames carry none.
Points keep count, dimension, coordinate space, transform, scalar binding and the
kind of color and size storage. Images are RGBA8 and keep shape, coordinate space,
interpolation, origin and color binding; pixels and extent may change. Each
replacement must be a new object for an existing visual with a visible attachment.
Anything structural needs a new render.

A request rejected during validation leaves the accepted frame in place. A failure
while the adapter applies a frame, or in the outcome observer, holds the scene.
Operations on a held scene raise `FrameHeldError`, a `RuntimeError`; recover by
rendering the scene again or closing the session.

Both first-party sessions also offer `frame_update_stats(scene_id=...)` for scenes
with a frame coordinator: committed frames, view updates, point visuals and items,
image visuals and texels, and layer uploads and replacements. These count logical
operations submitted since the scene's last render, not bytes or time spent on a GPU.

## Hosted events and capture

Two further optional extensions cover callers that drive their own event loop:

- `host.events.v1` (`HostedSession`): `show(scene_id=...)` exposes an already
  rendered scene without rebuilding its data, and `process_events()` runs one
  bounded iteration and returns whether any window is still open. It raises
  `FrameHeldError` if a scene is held. A figure-layer scene needs a registered frame
  preparer before `show`.
- `output.capture.png.v1` (`CaptureSession`): `capture(scene_id=...)` returns PNG
  bytes read back from the accepted frame. It does not show that a window has
  presented that frame. PNG encoding uses fast lossless compression to keep
  capture latency low; encoded byte size is not a stable contract.

Call these from the thread that created the session. Rendering a scene ID again,
when the old or new scene has figure layers, retires the previous renderer and its
window. Do not keep the object returned by an earlier `render`, `display` or `show`;
ask for the current one. The Matplotlib adapter can `show` only a presentation with
a GUI window manager: an offscreen `render` of a figure-layer scene has none, so use
`display` for windows. `gsp-core` defines these contracts without any GUI dependency.

## Install and discover

The workspace publishes no umbrella wheel. The first alpha targets `gsp-core`, `gsp-matplotlib` and `gsp-datoviz` alongside VisPy2 2.0.0a1 and Datoviz 0.4.0rc4. The current adapter still accepts RC3, which lacks some marker APIs. Raise the minimum to the qualified runtime before publishing. Before publication, install the exact candidate wheels together. Ordinary execution uses the installed runtime; source development requires explicit `GSP_DATOVIZ_SOURCE=/path/to/datoviz`. See [release readiness](release-readiness.md) for current artifact evidence and remaining gates.

This block is executable after those wheels are installed:

```python
import gsp

for provider in gsp.discover_backends(probe=True):
    print(provider.name, provider.available, sorted(provider.capabilities))
```

Discovery without `probe=True` reads entry-point metadata lazily. Probing imports the provider and
checks its runtime binding. Rendering remains explicit:

```python
import gsp

with gsp.open_session("matplotlib", require={"output.file", "visual.points"}) as session:
    print(session.backend_name, session.capabilities.snapshot_id)
```

The example intentionally does not render because GSP scenes are normally produced by VisPy2.

## Capabilities and diagnostics

`open_session(..., require={...})` rejects a provider before rendering if an ordinary capability
such as `visual.mesh` or `output.file` is missing. Versioned View3D and visual contracts are tested
with `session.capabilities.supports_view3d_capability(...)`. Capability support describes a
semantic path; provider metadata and diagnostics state whether its realization is strict, adapted,
experimental, or unsupported.

Never infer support from a backend name. Datoviz capabilities depend on the probed v0.4 binding,
including retained 3D data, camera readback and routed input for live 3D navigation.
Scene-only hosts supply pointer events directly. Matplotlib is deterministic but adapts GPU-oriented depth, raster, and
billboard semantics to publication artists.

## Session lifecycle

Use a context manager for every caller-owned session:

```python
with gsp.open_session("datoviz", require={"output.file", "visual.mesh"}) as session:
    session.render(scene, target="scene.png")
```

The block is illustrative pseudocode because `scene` construction is producer-specific. A caller
must keep the session open across non-blocking display and query operations. Closing the context
releases native resources. Interactive Datoviz applications additionally close the window to
terminate the event loop; `Ctrl-C` is the terminal fallback.

Native-layout windows update navigation geometry after resize. An explicitly supplied layout
snapshot is fixed: resize or device-scale changes suspend navigation and return stale queries
until a matching layout is available. Both adapters accept a caller-owned
`layout_provider` on `session.display(scene, layout_snapshot=snapshot,
layout_provider=resolver)`. The resolver receives a scene with the observed canvas metrics and
returns a fresh `ResolvedLayoutSnapshot`. Navigation resumes after the layout and projection
have refreshed together; a failed refresh keeps stale protection active. Without a provider,
rerender with a new layout. `session.diagnostics` reports stale state. The Datoviz interactive
loop caps its frame-pumping cadence at 60 Hz while preserving callback teardown order.

Matplotlib live figures support left-drag panning in 2D and object-grab trackball rotation in 3D. In 3D, right-drag pans; the wheel zooms and a double-click restores the initial view. An active Matplotlib toolbar tool takes control of its own gestures. Camera gestures update the canonical view and projection/query snapshots together.

Sphere shading is explicit: `legacy` preserves earlier backend defaults, `unlit_rgba` uses the
authored color, and `lambert` requests the shared clamped ambient-plus-directional equation.
Lambert lighting preserves alpha and stays fixed in DATA space when the camera moves.
Matplotlib uses analytic ray/sphere normals in individual raster stamps; those stamps have no
shared surface-depth buffer. The native Lambert path requires compatible bindings and is not
available in published RC3. See ADR-0038 and provider diagnostics for the supported shading path.

## Approximate Matplotlib depth ordering

Pass `depth_order="approximate"` to a Matplotlib session's `render` or `display` method to
sort projected geometry across visuals. The default, `depth_order="legacy"`, keeps existing
per-visual rendering behavior. This is an adapter option, separate from protocol depth testing;
do not forward it to a Datoviz session.

The sorter uses individual mesh faces or merged coplanar quads, spheres, complete vectors
including caps, pixels, and primitive points, segments and triangles. It paints far to near
within an equal attachment `z_order` layer. Explicit layers remain authoritative; equal-layer
text/annotations and depth-disabled meshes draw after sorted geometry. Camera and layout
refreshes retain the option.

Points and pixels use anchor depth, spheres use center depth, and faces, segments and vectors
use mean vertex or endpoint depth. Intersections, cyclic overlaps and overlapping depth ranges
can still be wrong, even for separate objects. The approximation does not add strict depth,
arbitrary transparency, geometric clipping or frontmost picking support. Datoviz's qualified
native depth path remains the choice when correct surface occlusion is required.

## Retained point values

Both first-party adapters advertise the optional `scene.update.points.v1` extension and implement
`PointUpdateSession`. After rendering a scene, `session.update_point(replacement, scene_id=...)`
keeps its native figure and point visual and returns the new scene revision. The initial revision
is zero. Point positions, colors or scalar values/alpha, and pixel diameters may change; count,
dimension, coordinate space, transform binding, and scalar scale binding remain fixed. Rejected
structural changes leave state untouched. Datoviz closes the session if a native upload fails after
mutation may have started. VisPy2's `Figure.update_point(session, replacement)` publishes producer
state only after session success. See ADR-0037 for the ownership and lifetime contract.

These are local adapter operations. They do not establish support for the general command server,
resource mutations, batch rollback, remote transports, or updates to other visual families.

## Queries

The public query model asks what rendered contribution lies under a panel coordinate. Query
requests can target the latest scene retained by a session or an explicit retained `scene_id`.
Querying a closed session or a scene that was never rendered is a lifecycle error. Once lifecycle
and request structure are valid, unsupported visual families return a structured
`QueryResult(status=UNSUPPORTED)` rather than raising.

The qualified slice proves Matplotlib point identity `HIT`/`MISS` behavior and bounded Datoviz
frontmost item-identity queries for point, pixel, marker, sphere, vector, segment, path, primitive,
mesh, and image visuals. The optional Datoviz `MeshPickSession` advertises `query.mesh.single.v1`
only when native FACE bindings qualify. `pick_mesh(View3DMeshTrianglePickRequest, scene_id=...)`
requires the scene's sole visual to be one visible DATA-space mesh in the selected View3D panel
and reports native pick-scene
freshness on HIT and MISS. Ambiguous scenes, stale snapshots, and unsupported geometry fail
explicitly. This bounded extension does not advertise the strict
`query.view3d.mesh_triangle_pick.v1` contract. Image pixel/sample targets, billboard text, and
per-glyph picking remain unsupported. View3D ray construction is separate from item picking.
Without a consumed layout, Datoviz ray and mesh-pick coordinates are panel-local logical pixels
with a top-left origin, as for native item queries. Both map them through the panel's current
native plot rectangle and refuse coordinates in a title band or other guide reserve.

## Backend limitations

Matplotlib grid guides draw below attached data, including zero and negative attachment
orders. This keeps grid lines from obscuring data; it is not every Matplotlib `axisbelow`
configuration's patch/image ordering. Native RGBA images enable blending when any uploaded
texel is translucent, so transparent texels reveal underlying content.

| Concern | Matplotlib | Datoviz v0.4 |
|---|---|---|
| Output | Deterministic PNG/SVG/PDF | Offscreen PNG, preferring direct RGBA readback when qualified |
| 3D geometry | CPU projection and painter-order adaptations | Retained DATA-space GPU path when qualified |
| Sphere | Legacy circles or explicit Lambert ray/sphere stamps; representative depth | Raycast impostor with analytic surface depth when advertised |
| Vector | Deterministic line/marker-cap adaptation | Public dense vector visual |
| Primitive | Collection adaptation; no GPU raster parity | Public primitive topology/index binding |
| Billboard text | Projected overlay; backend fonts | Projected retained overlay; default backend font |
| Titles and guides | Native semantic axes/title layout | Native/adapted axes; optional RC4 adapted titles |
| Query | Bounded reference paths and structured unsupported results | Qualified native item identities and separate ray context |
| Live View3D | Direct trackball, pan, zoom and reset | Direct trackball, pan, zoom and reset; human review required |

Titles, tick layout, fonts, glyph metrics, and antialiasing remain backend-specific rather than
pixel-parity contracts. The M285 gallery requests one pixel-exact 800×600 canvas for both
backends, and its installed-wheel validator rejects any other PNG dimensions. Matplotlib
suppresses its default native 2D frame for View3D scenes without semantic axis guides while
preserving semantic panel titles. Published Datoviz RC3 bindings report
`panel_text_title_unsupported_no_public_renderer_path`. When the retained RC4 title API is
available, the adapter reports adapted support: native layout adds a title reserve, while a
consumed layout places the title in its resolved box without changing the plot viewport.
Subtitle, title queries and strict font/layout parity remain unsupported. Both adapters can consume a bounded X/Y axis pair with visible, non-queryable axes and empty axis labels. Colorbar consumption remains unsupported. Native public frame readback checks the outer, plot and grid rectangles and verifies that guide boxes fit inside the panel; this is partial layout consumption, not `layout_strict` support.

For live consumed layouts, `session.display(scene, layout_snapshot=initial, layout_provider=resolve)` opts into resize recovery. The provider receives a `Scene` containing the current canonical views and the observed host canvas size and device scale. It returns a fresh `ResolvedLayoutSnapshot` with matching metrics and a new identity when geometry changes. The caller chooses the layout engine; neither adapter imports another adapter to resolve layout. Datoviz waits until native polling has resolved the new view size before calling the provider. Both adapters keep navigation and queries stale until panel geometry, guides and projection state have been updated and checked. Failed refreshes remain stale and can retry on a subsequent resize notification, including at the same size. Without a provider, resizing a consumed layout keeps the existing explicit stale-result behavior.

## Evidence

The VisPy2 `examples/validate_gallery.py` harness copies gallery scripts outside both source trees,
verifies wheel-installed imports, enforces process-group timeouts, and records dimensions and
hashes. The permanent mixed-panel installed-wheel gate (VisPy2 `e9e3c56385135547a55d63a03f8c02159f29d714`,
GSP `43f67b1bddc3212d791435c243090001e042ba1f`) validated sixteen fresh 800×600 captures on
Matplotlib and Datoviz. It also passed a 640×360 warmup followed by an 800×600 mixed View2D/View3D
rerender, with two panel/view identities, two visual attachments, explicit allocations, valid-panel
query or structured unsupported behavior, invalid-panel rejection, and closed-session rejection.
The gate used the exact local Datoviz candidate wheel from `c54f5c24ce32d09990ce86346a8bb0e112548ca1`;
Datoviz's unsupported data-space query is accepted adaptation evidence, not a simulated hit. M300
also proved public DATA-space scalar images and linked colorbars through retained Datoviz View2D,
including pan, zoom, reversed-x, multiple canvas sizes, and clean lifecycle. Native evidence
remains exact-runtime evidence rather than a universal backend claim.

## Paired frame outcomes

Consumers supporting `scene.frame_outcomes.v1` accept
`on_prepare_frame(prepare, on_outcome=observe, scene_id=...)`. The observer receives
one committed, cancelled or failed outcome for each preparer invocation. It runs
before presentation resumes, while session mutation remains guarded. Producers
can publish foreign source state on the matching committed receipt without
inferring success from revision numbers. A committed outcome does not guarantee
physical presentation. Close the returned subscription to release both callbacks.
Hosted `display(frame_preparer=prepare, frame_outcome=observe)` returns that token
as `result.frame_subscription`; failed initialization detaches it automatically.
The caller still owns the session and window.
