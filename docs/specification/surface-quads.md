# Atomic opaque planar surface quads

A `SurfaceQuadVisual` draws a 3D surface made of flat four-sided faces. Each face keeps its fill, the outline along its four edges and the index of its source polygon together. When you change the data, the fill and outline update in one revision. A separate mesh and line cannot guarantee this (`GSP-VIS-024`).

In GSP 1.0.0a1, the Datoviz adapter with 0.4.0rc4 reports `surfacequadvisual.opaque.planar.v1`. The Matplotlib adapter does not. Neither adapter supports picking these faces.

```python
SurfaceQuadVisual(id, positions, fill_rgba8, edge_rgba8, widths_px, polygon_ids,
                  *, join=StrokeJoin.MITER, miter_limit=4.0, revision=0, order=0.0)
```

This page specifies the record, how it is validated, how it is encoded and how it is replaced. It does not mean any renderer supports it. Each runtime must advertise its own rendering capability, and queries are reserved but disabled (see [Capabilities and queries](#capabilities-and-queries)). The last section lists what each renderer still has to verify.

## <span id="source-records"></span>Record fields

The record is immutable: it is frozen and slotted, so its fields cannot be reassigned or added to. It holds 1–65,536 cyclic quads. Counts and shapes are validated first. Then the arrays are copied with the existing immutable array ownership helper.

| Field | Contract |
|---|---|
| `positions` | Finite float64 `(N,4,3)`, with four distinct corners, no repeated closing point. |
| `fill_rgba8` | uint8 `(N,4)`; every alpha equals 255. |
| `edge_rgba8` | uint8 `(N,4)`; every alpha is 0 or 255. |
| `widths_px` | Finite nonnegative float64 `(N,)`, full logical pixel widths, no broadcasting. |
| `polygon_ids` | Owned tuple of N unique plain integer source ordinals in `[0,2^63-1]`. Disabled rings retain their IDs. |
| `join` | A real `StrokeJoin.MITER`, `ROUND` or `BEVEL` enum member. |
| `miter_limit` | Finite real in `[1,64]`, measured in half-widths, with bevel fallback. |
| `revision` | Plain integer in `[0,2^63-1]`. |
| `order` | Finite real. |

The record refuses all of the following:

- boolean and complex numerics, and implicit dtype coercion;
- scalar color mapping, texture and custom materials;
- translucent fills and partially transparent rings.

**Turning off a ring.** A zero edge alpha or a zero width turns off only that quad's ring. The fill stays, and so does the polygon ID.

**Large widths.** A logical width above 4096 is not invalid in itself. The adapter must check the actual stroke width after device scaling. That full width must be finite, a positive width must stay positive, and it must be at most 4096 framebuffer pixels. This limit does not restrict the framebuffer canvas size.

## Geometry validation

Each quad must be cyclic and strictly convex. Either winding is accepted. The checks are:

1. Each edge vector is normalized by its largest absolute component, and then normals are computed.
2. Every consecutive cross product must point strictly in the same direction as the first one.
3. The fourth corner's normalized distance from the plane is at most 64 float64 epsilons.

The record refuses nonfinite or unstable arithmetic, degenerate quads, crossed or concave corner order, and warped source geometry. Native float32 coordinates after rebasing are checked against a separate runtime tolerance. Passing that check cannot make up for a source that fails the float64 rule. Validation keeps the corner order and all original polygon IDs.

## Fixed properties and view attachment

These properties are read-only and cannot be configured:

| Property | Value |
|---|---|
| `coordinate_space` | `DATA` |
| `transform` | `None` |
| `shading` | `UNLIT_RGBA` |
| `face_culling` | `NONE` |
| Depth testing and writing | Enabled |

Scene validation treats this `(N,4,3)` visual as three-dimensional. It requires:

- exactly one matching primary `View3D` attachment and panel;
- PLOT clipping and CHORD interpolation;
- no domain overrides.

Current View3D DATA axes and the data-box mapping are linear. Attachment visibility and painter order work as usual.

## Encoding, identity and replacement

### Serialization

`to_dict/from_dict` encode the exact fields under `gsp.surface_quad.v1`. A reader that does not know this schema must refuse it. It must not fall back to drawing a triangle mesh.

- Array shape and byte-channel checks happen before conversion.
- IDs and revisions are encoded as canonical decimal **strings**. This keeps integers that a browser Number cannot hold exactly. Their semantic upper bound is `2^63-1`, and a transport must enforce that bound as well as the structural schema [`specs/schemas/surface-quad.schema.json`](https://github.com/vispy/gsp/blob/main/specs/schemas/surface-quad.schema.json).
- Generic coercion that wraps color bytes, drops imaginary coordinates or converts booleans is forbidden.
- The local path does not need serialization. Payloads of other visuals gain no new fields.
- Semantic scene fingerprints cover all surface geometry, styles, source IDs, the revision and the attachment linkage.

### Replacing a surface

`prepare_surface_quad_replacement(scene, visual)` checks that the whole unit is replaced under the same visual ID, with its attachment linkage kept.

| Situation | Result |
|---|---|
| Geometry, source ordinals or style changed | Requires a strictly newer revision |
| Revision reused or stale | Refused |
| Content unchanged at the same revision | Returns the old scene |

The general point and image partial-update paths cannot be used for this visual. A backend replacing resources must stage all arrays, transforms, native resources and any future query tables before it commits. If anything fails, the old attachment and frame stay in place.

## Capabilities and queries

| Name | Purpose | Status |
|---|---|---|
| `surfacequadvisual.opaque.planar.v1` | Rendering | Must be advertised by each runtime |
| `query.surfacequad.v1` | Queries | Reserved and **disabled** |

`surface_quad_required_capabilities(scene)` and `negotiate_surface_quad_capabilities(scene, advertised, query=False)` are pure helpers that use no resources. If the Python model supports a feature, that says nothing about any renderer. A renderer may advertise the profile only after it has verified all of the following: both windings, opaque fills, enabled and disabled rings, all three joins, camera updates, clipping and depth.

Having the render capability does not give any query capability. Negotiation refuses surface queries even when a caller advertises the reserved name. `QueryHit`/`QueryResult` reject `VisualFamily.SURFACE_QUAD` hits.

A renderer must never present the triangles used to draw a quad as independently pickable faces, invent a hit or pick through an unsupported occluding surface. Separate triangle meshes follow their own query rules.

A future query result would need the source polygon and edge identity, the sampled and nearest-edge positions, the attachment identity, and the committed visual, camera and layout revisions. This profile does not implement any such result payload.

## <span id="provider-qualification-still-required"></span>What renderers must still verify

- **Shared rebasing.** Use one float64 origin and scale across the whole view for surface faces, rings, other meshes, the view box, the camera and clipping. After rebasing, check winding, distinct corners, planarity and visible projected precision again.
- **Widths.** Widths stay relative to the screen when the camera changes. They are converted to framebuffer pixels once for each device scale.
- **Depth.** Interior samples use the face depth. Samples on the outer ring use the depth of the nearest authored edge.
- **Edges.** Never stroke a fill's internal diagonal or an edge created by clipping.
- **Refusal.** Reject unsupported semantics before emitting anything.
- **Overlap.** Unrelated faces at equal depth have no guaranteed priority. Overdraw from repeated source faces must be preserved.

### <span id="existing-evidence-versus-provider-availability"></span>What current tests show

Core tests and high-precision CPU geometry checks cover the record, geometry, ownership, transport, revisions and refusal behavior. They do not cover GPU depth, clipping, rings near the near plane, alpha seams, motion, standalone replay, the browser renderer or the gallery examples. Each specific runtime must check these separately.
