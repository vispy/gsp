# GSP protocol and backends

GSP is the semantic session layer beneath VisPy2. Producers such as VisPy2 build immutable `Scene`
snapshots. You open a backend session, which picks a renderer, checks capabilities, renders,
displays and answers queries. The session belongs to you: a figure or scene never owns a native
backend object.

The optional `scene.figure_image_layers.v1` profile lets `Scene.figure_layers` draw full-target
RGBA images below and above the data. When the target size is unchanged,
`FigureLayerSession.update_figure_layers(layers, expected_revision=revision)` reuses the existing
layer and data resources. Check the session's capabilities before using the profile. On its own it
supports offscreen PNG output only; hosted navigation and resize also need
`scene.frame_updates.v1`, which adds a synchronous frame boundary. The
[scene contract](specification/scene.md#optional-figure-image-layers) defines alpha, ordering
and failure behavior.

## Where protocol records fit

The protocol records in `gsp-core` (`gsp.protocol.commands`, `gsp.protocol.resources` and `gsp.protocol.decoders`) sit between scenes and backends. Each record validates its own structure when constructed. Untrusted `.npy` bytes are checked against an explicit `S022NpyDecoderPolicy` before any array is created. The session handles everything else: cross-record references, capability checks and execution. The [developer guide](developer-guide.md#validation-and-application-lifecycle) walks through these stages with worked examples and a recommended reading order.

The adapter features described below are session operations. They do not mean a backend can execute arbitrary `CommandBatch` records.

## Install and discover

Until release, install the exact candidate wheels together. Normal use runs against the installed runtime. To develop against a Datoviz source tree, set `GSP_DATOVIZ_SOURCE=/path/to/datoviz` explicitly.

With those wheels installed, this block runs as is:

```python
import gsp

for provider in gsp.discover_backends(probe=True):
    print(provider.name, provider.available, sorted(provider.capabilities))
```

Without `probe=True`, discovery only reads entry-point metadata, lazily. With it, each provider is
imported and its runtime binding checked. Rendering is always a separate, explicit step:

```python
import gsp

with gsp.open_session("matplotlib", require={"output.file", "visual.points"}) as session:
    print(session.backend_name, session.capabilities.snapshot_id)
```

The example stops before rendering because GSP scenes normally come from VisPy2.

## Capabilities and diagnostics

`open_session(..., require={...})` rejects a provider before anything renders if it lacks an
ordinary capability such as `visual.mesh` or `output.file`. For versioned View3D and visual
contracts, call `session.capabilities.supports_view3d_capability(...)`. A capability says a
semantic path exists; provider metadata and diagnostics say whether that path is strict, adapted,
experimental or unsupported.

Never infer support from a backend name. What Datoviz offers depends on the probed v0.4 binding,
including retained 3D data, camera readback and routed input for live 3D navigation.
Scene-only hosts supply pointer events directly. Matplotlib output is deterministic, but it adapts
GPU-oriented depth, raster and billboard semantics to publication artists.

## Session lifecycle

Use a context manager for every caller-owned session:

```python
with gsp.open_session("datoviz", require={"output.file", "visual.mesh"}) as session:
    session.render(scene, target="scene.png")
```

This block is pseudocode: how `scene` is built depends on the producer. The caller must keep the
session open across non-blocking display and query operations. Leaving the context releases
native resources. In interactive Datoviz applications, closing the window also ends the event loop;
from a terminal, `Ctrl-C` is the fallback.

With native layout, windows update navigation geometry after a resize. A layout snapshot you
supply explicitly is fixed: after a resize or device-scale change, navigation is suspended and
queries return stale results until a matching layout is available. Both adapters accept a caller-owned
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
`PointUpdateSession`. Once a scene has been rendered, `session.update_point(replacement, scene_id=...)`
updates it while keeping its native figure and point visual, and returns the new scene revision.
Revisions start at zero. Point positions, colors or scalar values/alpha, and pixel diameters may change; count,
dimension, coordinate space, transform binding, and scalar scale binding remain fixed. Rejected
structural changes leave state untouched. Datoviz closes the session if a native upload fails after
mutation may have started. VisPy2's `Figure.update_point(session, replacement)` publishes producer
state only after session success. See ADR-0037 for the ownership and lifetime contract.

These are local adapter operations. They do not establish support for the general command server,
resource mutations, batch rollback, remote transports, or updates to other visual families.

## Queries

A query asks which rendered contribution lies under a panel coordinate. It targets either the
latest scene the session retained or an explicit retained `scene_id`.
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
pixel-parity contracts. Matplotlib
suppresses its default native 2D frame for View3D scenes without semantic axis guides while
preserving semantic panel titles. Published Datoviz RC3 bindings report
`panel_text_title_unsupported_no_public_renderer_path`. When the retained RC4 title API is
available, the adapter reports adapted support: native layout adds a title reserve, while a
consumed layout places the title in its resolved box without changing the plot viewport.
Subtitle, title queries and strict font/layout parity remain unsupported. Both adapters can consume a bounded X/Y axis pair with visible, non-queryable axes and empty axis labels. Colorbar consumption remains unsupported. Native public frame readback checks the outer, plot and grid rectangles and verifies that guide boxes fit inside the panel; this is partial layout consumption, not `layout_strict` support.

For live consumed layouts, `session.display(scene, layout_snapshot=initial, layout_provider=resolve)` opts into resize recovery. The provider receives a `Scene` containing the current canonical views and the observed host canvas size and device scale. It returns a fresh `ResolvedLayoutSnapshot` with matching metrics and a new identity when geometry changes. The caller chooses the layout engine; neither adapter imports another adapter to resolve layout. Datoviz waits until native polling has resolved the new view size before calling the provider. Both adapters keep navigation and queries stale until panel geometry, guides and projection state have been updated and checked. Failed refreshes remain stale and can retry on a subsequent resize notification, including at the same size. Without a provider, resizing a consumed layout keeps the existing explicit stale-result behavior.

<span id="evidence"></span>

## Frame updates and capture

<span id="coordinated-figure-frames"></span>
<span id="frame-data-updates"></span>
<span id="hosted-events-and-capture"></span>
<span id="paired-frame-outcomes"></span>

- [Coordinated figure frames](frame-updates.md#coordinated-figure-frames)
- [Frame data updates](frame-updates.md#frame-data-updates)
- [Hosted events and capture](frame-updates.md#hosted-events-and-capture)
- [Paired frame outcomes](frame-updates.md#paired-frame-outcomes)
