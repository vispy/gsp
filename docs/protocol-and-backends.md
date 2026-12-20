# GSP protocol and backends

Say VisPy2 has given you a 3D scene. You want a PNG from Datoviz, then a live window where you can rotate the view and ask what lies under the cursor. In GSP, you open a backend session, render the scene through it, and keep that session open for as long as you display or query.

GSP is the semantic session layer beneath VisPy2. Producers such as VisPy2 build immutable `Scene` snapshots. A backend session picks a renderer, checks capabilities, renders, displays and answers queries. The session belongs to you: a figure or scene never owns a native backend object. Optional profiles, extensions and adapter options depend on the installed backend, so check capabilities before relying on them.

## Set up a session

### Install and discover

In a fresh Python 3.13 environment, install the core and both rendering adapters from PyPI.

```bash
python -m pip install "gsp-core==1.0.0a1" "gsp-matplotlib==1.0.0a1" "gsp-datoviz==1.0.0a1" "datoviz==0.4.0rc4"
```

The adapter uses the installed Datoviz runtime by default. To develop against a Datoviz source tree, set `GSP_DATOVIZ_SOURCE=/path/to/datoviz` explicitly.

Check which backends are available.

```python
import gsp

for provider in gsp.discover_backends(probe=True):
    print(provider.name, provider.available, sorted(provider.capabilities))
```

Discovery works in one of two modes:

| Discovery mode | What happens |
|---|---|
| Without `probe=True` | Only entry-point metadata is read, lazily. |
| With `probe=True` | Each provider is imported and its runtime binding checked. |

Neither mode renders anything. Rendering is always a separate, explicit step:

```python
import gsp

with gsp.open_session("matplotlib", require={"output.file", "visual.points"}) as session:
    print(session.backend_name, session.capabilities.snapshot_id)
```

The example stops before rendering because GSP scenes normally come from VisPy2.

### Capabilities and diagnostics

State what you need when you open the session. `open_session(..., require={...})` rejects a provider before anything renders if it lacks an ordinary capability such as `visual.mesh` or `output.file`. Use `session.capabilities.supports_view3d_capability(...)` only for entries in `view3d_capabilities`. Check other visual features in their own capability groups.

A capability says only that a semantic path exists. Provider metadata and diagnostics tell you how faithful that path is: strict, adapted, experimental or unsupported.

Never infer support from a backend name:

- **Datoviz:** what it offers depends on the probed v0.4 binding, including retained 3D data, camera readback and routed input for live 3D navigation. Scene-only hosts supply pointer events directly.
- **Matplotlib:** output is deterministic, but it adapts GPU-oriented depth, raster and billboard semantics to publication artists.

### Session lifecycle

Use a context manager for every caller-owned session:

```python
with gsp.open_session("datoviz", require={"output.file", "visual.mesh"}) as session:
    session.render(scene, target="scene.png")
```

This block is pseudocode: how `scene` is built depends on the producer.

- Keep the session open across non-blocking display and query operations. Leaving the context releases native resources.
- In interactive Datoviz applications, closing the window also ends the event loop. From a terminal, `Ctrl-C` is the fallback.
- The Datoviz interactive loop caps its frame-pumping cadence at 60 Hz while preserving callback teardown order.
- `session.diagnostics` reports stale state, for example after a resize (see [Resizing and layout](#resizing-and-layout)).

### Where protocol records fit

The protocol records in `gsp-core` (`gsp.protocol.commands`, `gsp.protocol.resources` and `gsp.protocol.decoders`) sit between scenes and backends. Work is divided as follows:

| Stage | Who checks it |
|---|---|
| Record structure | Each record, when constructed |
| Untrusted `.npy` bytes | An explicit `S022NpyDecoderPolicy`, before any array is created |
| Cross-record references, capability checks and execution | The session |

The [developer guide](developer-guide.md#validation-and-application-lifecycle) walks through these stages with worked examples and a recommended reading order.

The adapter features described on the rest of this page are session operations. They do not mean a backend can execute arbitrary `CommandBatch` records.

## Work with live sessions

### Navigation gestures

Matplotlib live figures support left-drag panning in 2D. In 3D, left-drag performs object-grab trackball rotation, right-drag pans, the wheel zooms and a double-click restores the initial view. An active Matplotlib toolbar tool takes control of its own gestures. Camera gestures update the canonical view and the projection and query snapshots together.

Datoviz live View3D offers direct trackball, pan, zoom and reset when the probed binding provides routed input (see [Backend limitations](#backend-limitations)).

### Resizing and layout

When you resize the window, the source of the layout determines who computes the new dimensions. If another renderer supplies your layout, see [live layout recovery](#live-layout-recovery).

| Layout source | After a resize or device-scale change |
|---|---|
| Native layout | Windows update navigation geometry automatically. |
| Explicit layout snapshot, no provider | The snapshot stays as supplied. Navigation is suspended and queries return stale results until a matching layout is available. Rerender with a new layout to recover. |
| Explicit snapshot plus a caller-owned `layout_provider` passed to `session.display` | The session recovers automatically, as described below. |

#### Live layout recovery

For live consumed layouts, `session.display(scene, layout_snapshot=initial, layout_provider=resolve)` opts into resize recovery.

- **Input:** the provider receives a `Scene` containing the current canonical views and the observed host canvas size and device scale.
- **Output:** it returns a fresh `ResolvedLayoutSnapshot` with matching metrics, and a new identity when geometry changes.
- **Layout engine:** you choose it. Neither adapter imports another adapter to resolve layout.
- **Timing:** Datoviz waits until native polling has resolved the new view size before calling the provider.
- **Staleness:** both adapters keep navigation and queries stale until panel geometry, guides and projection state have been updated and checked. A failed refresh stays stale and can retry on a later resize notification, including one at the same size.

Without a provider, resizing a consumed layout keeps the stale-result behavior described in the table above.

### Retained point values

To change point data without rebuilding the figure, use the optional `scene.update.points.v1` extension. Both first-party adapters advertise it and implement `PointUpdateSession`. Once a scene has been rendered, `session.update_point(replacement, scene_id=...)` updates it while keeping its native figure and point visual, and returns the new scene revision. Revisions start at zero.

| May change | Must stay the same |
|---|---|
| Point positions | Count |
| Colors or scalar values/alpha | Dimension |
| Pixel diameters | Coordinate space |
| | Transform binding |
| | Scalar scale binding |

Rejected structural changes leave state untouched. Datoviz closes the session if a native upload fails after mutation may have started. VisPy2's `Figure.update_point(session, replacement)` publishes producer state only after the session succeeds. See ADR-0037 for the ownership and lifetime contract.

These are local adapter operations. They do not establish support for the general command server, resource mutations, batch rollback, remote transports, or updates to other visual families.

### Optional figure image layers

The optional `scene.figure_image_layers.v1` profile lets `Scene.figure_layers` draw full-target RGBA images below and above the data. When the target size is unchanged, `FigureLayerSession.update_figure_layers(layers, expected_revision=revision)` reuses the existing layer and data resources. Check the session's capabilities before using the profile.

On its own, the profile supports offscreen PNG output only. Hosted navigation and resize also need `scene.frame_updates.v1`, which adds a synchronous frame boundary. The [scene contract](specification/scene.md#optional-figure-image-layers) defines alpha, ordering and failure behavior.

<span id="evidence"></span>

### Frame updates and capture

<span id="coordinated-figure-frames"></span>
<span id="frame-data-updates"></span>
<span id="hosted-events-and-capture"></span>
<span id="paired-frame-outcomes"></span>

- [Coordinated figure frames](frame-updates.md#coordinated-figure-frames)
- [Frame data updates](frame-updates.md#frame-data-updates)
- [Hosted events and capture](frame-updates.md#hosted-events-and-capture)
- [Paired frame outcomes](frame-updates.md#paired-frame-outcomes)

## How backends differ

### Backend limitations

| Concern | Matplotlib | Datoviz v0.4 |
|---|---|---|
| Output | Deterministic PNG/SVG/PDF | Offscreen PNG, preferring direct RGBA readback when qualified |
| 3D geometry | CPU projection and painter-order adaptations | Retained DATA-space GPU path when qualified |
| Sphere | `legacy` circles or explicit Lambert ray/sphere stamps; representative depth | Raycast impostor with analytic surface depth when advertised |
| Vector | Deterministic line/marker-cap adaptation | Public dense vector visual |
| Primitive | Collection adaptation; no GPU raster parity | Public primitive topology/index binding |
| Billboard text | Projected overlay; backend fonts | Projected retained overlay; default backend font |
| Titles and guides | Native semantic axes/title layout | Native/adapted axes; optional RC4 adapted titles |
| Query | Limited reference paths and structured unsupported results | Qualified native item identities and separate ray context |
| Live View3D | Direct trackball, pan, zoom and reset | Direct trackball, pan, zoom and reset |

Other ordering details:

- Matplotlib grid guides draw below attached data, including zero and negative attachment orders, so grid lines never obscure data. This does not reproduce the patch/image ordering of every Matplotlib `axisbelow` configuration.
- Datoviz native RGBA images enable blending when any uploaded texel is translucent, so transparent texels reveal underlying content.

#### Titles, guides and layout consumption

Titles, tick layout, fonts, glyph metrics and antialiasing remain backend-specific; GSP does not promise pixel parity for them.

- **Matplotlib** suppresses its default native 2D frame for View3D scenes without semantic axis guides, while preserving semantic panel titles.
- **Datoviz titles:** With the RC4 title API the adapter reports adapted support. Without the API it reports `panel_text_title_unsupported_no_public_renderer_path`. Native layout then adds a title reserve, while a consumed layout places the title in its resolved box without changing the plot viewport.
- **Still unsupported:** subtitles, title queries, exact (strict) font/layout parity, and colorbar consumption.
- **Axes:** both adapters can consume a limited X/Y axis pair with visible, non-queryable axes and empty axis labels.
- **Layout checks:** native public frame readback checks the outer, plot and grid rectangles and verifies that guide boxes fit inside the panel. This is partial layout consumption, not `layout_strict` support.

### Sphere shading

Sphere shading is chosen explicitly:

| Mode | Behavior |
|---|---|
| `legacy` | Preserves earlier backend defaults. |
| `unlit_rgba` | Uses the authored color. |
| `lambert` | Requests the shared clamped ambient-plus-directional equation. Lighting preserves alpha and stays fixed in DATA space when the camera moves. |

Matplotlib implements `lambert` with analytic ray/sphere normals in individual raster stamps; those stamps have no shared surface-depth buffer. The native Lambert path requires compatible bindings. Check the adapter diagnostics for the shading path in use.

### Approximate Matplotlib depth ordering

By default, Matplotlib renders each visual on its own, so geometry from different visuals does not interleave by depth.

Pass `depth_order="approximate"` to a Matplotlib session's `render` or `display` method to sort projected geometry across visuals. The default, `depth_order="legacy"`, keeps the existing per-visual rendering behavior. This is an adapter option, separate from protocol depth testing; do not forward it to a Datoviz session. Camera and layout refreshes retain the option.

The sorter paints far to near within an equal attachment `z_order` layer, using one depth value per item:

| Sorted item | Depth used |
|---|---|
| Points (primitive) and pixels | Anchor depth |
| Spheres | Center depth |
| Individual mesh faces or merged coplanar quads, primitive triangles | Mean vertex depth |
| Primitive segments, complete vectors including caps | Mean endpoint depth |

Explicit layers remain authoritative. Within an equal layer, text, annotations and depth-disabled meshes draw after sorted geometry.

Intersections, cyclic overlaps and overlapping depth ranges can still be wrong, even for separate objects. The approximation does not add exact (strict) depth, arbitrary transparency, geometric clipping or frontmost picking support. When correct surface occlusion is required, use Datoviz's qualified native depth path.

## Queries

A query asks which rendered contribution lies under a panel coordinate. It targets either the latest scene the session retained or an explicit retained `scene_id`.

| Situation | Result |
|---|---|
| Closed session, or a scene that was never rendered | Lifecycle error |
| Valid lifecycle and request, unsupported visual family | Structured `QueryResult(status=UNSUPPORTED)`, not an exception |

This contract applies to every backend.

### Current query support

Current alpha availability is narrower than the contract:

| Backend | Verified query support |
|---|---|
| Matplotlib | Point identity `HIT`/`MISS` behavior |
| Datoviz | Limited frontmost item-identity queries for point, pixel, marker, sphere, vector, segment, path, primitive, mesh and image visuals |

Image pixel/sample targets, billboard text and per-glyph picking remain unsupported. View3D ray construction is separate from item picking.

#### Datoviz single-mesh picking

The optional Datoviz `MeshPickSession` advertises `query.mesh.single.v1` only when native FACE bindings qualify. `pick_mesh(View3DMeshTrianglePickRequest, scene_id=...)`:

- requires the scene's sole visual to be one visible DATA-space mesh in the selected View3D panel;
- reports native pick-scene freshness on HIT and MISS;
- fails explicitly for ambiguous scenes, stale snapshots and unsupported geometry.

This limited extension does not advertise the strict `query.view3d.mesh_triangle_pick.v1` contract.

#### Datoviz query coordinates

Without a consumed layout, Datoviz ray and mesh-pick coordinates are panel-local logical pixels with a top-left origin, as for native item queries. Both map them through the panel's current native plot rectangle and refuse coordinates in a title band or other guide reserve.
