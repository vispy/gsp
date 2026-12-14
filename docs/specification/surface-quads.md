# Atomic opaque planar surface quads

`GSP-VIS-024` defines `SurfaceQuadVisual` as a dedicated atomic visual. Each ordered
four-corner face owns its fill, its complete original ring, style and source polygon
ordinal in one revision. A mesh plus an independent path cannot claim this profile.

```python
SurfaceQuadVisual(id, positions, fill_rgba8, edge_rgba8, widths_px, polygon_ids,
                  *, join=StrokeJoin.MITER, miter_limit=4.0, revision=0, order=0.0)
```

## Source records

The frozen slotted record owns 1–65,536 cyclic quads. It validates counts and shapes
before copying arrays using the existing immutable array ownership helper:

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

Boolean and complex numerics, implicit dtype coercion, scalar color mapping, texture,
translucent fills, partially transparent rings and custom materials are refused.
Zero edge alpha or zero width disables only that ring. A logical width above 4096
is not inherently invalid: the adapter must check the actual device-scaled full
stroke width is finite, preserves positive widths and is at most 4096 framebuffer
pixels. This bound does not limit framebuffer canvas size.

Each quad must be cyclic and strictly convex in either winding. Edge vectors are
normalized by their largest absolute component before normals are computed. Every
consecutive cross product must be strictly positively aligned with the first.
The fourth corner's normalized plane distance is at most 64 float64 epsilons.
Nonfinite or unstable arithmetic, degeneracy, crossed/concave order and warped
source geometry are refused. Native rebased float32 validity uses a separate
runtime tolerance; it cannot authorize a source that fails this float64 rule.
Validation preserves corner order and all original polygon IDs.

Read-only properties fix `coordinate_space=DATA`, `transform=None`,
`shading=UNLIT_RGBA`, `face_culling=NONE`, and enabled depth testing and writing.
Scene validation explicitly classifies this `(N,4,3)` visual as three-dimensional.
It requires the single matching primary `View3D` attachment and panel, PLOT clipping,
CHORD interpolation and no domain overrides. Current View3D DATA axes and data-box
mapping are linear. Attachment visibility and painter order remain intact.

## Encoding, identity and replacement

`to_dict/from_dict` encode exact fields under `gsp.surface_quad.v1`; an unknown
reader must refuse this schema rather than degrade to a triangle mesh. Array shape
and byte-channel checks precede conversion. IDs and revisions use canonical decimal
**strings**, preserving integers beyond the browser Number exact range. Their
semantic upper bound is `2^63-1`; a transport must enforce it in addition to the
structural schema `specs/schemas/surface-quad.schema.json`. Generic coercion that
wraps color bytes, drops imaginary coordinates or converts booleans is forbidden.
The local path does not require serialization. Unrelated visual payloads gain no
new fields. Semantic scene fingerprints include all surface geometry, styles,
source IDs, revision and attachment linkage.

`prepare_surface_quad_replacement(scene, visual)` validates replacement of the
whole unit with the same visual ID, preserving attachment linkage. Changed geometry,
source ordinals or style requires a strictly newer revision. Reused/stale revisions
are refused. Unchanged content at the same revision returns the old scene. General
point/image partial update paths remain closed to this visual. Backend resource
replacement must stage all arrays, transforms, native resources and any future
query tables before committing; failure retains the old attachment and frame.

## Capabilities and queries

Rendering requires `surfacequadvisual.opaque.planar.v1` per runtime.
`surface_quad_required_capabilities(scene)` and
`negotiate_surface_quad_capabilities(scene, advertised, query=False)` are pure,
resource-free helpers. Detached model support makes no provider claim. A renderer
must qualify both windings, opaque fills, enabled/disabled rings, all three joins,
camera updates, clipping and depth before advertising the profile.

`query.surfacequad.v1` is reserved and **disabled**. Render capability grants no
query capability. Negotiation refuses surface queries even if a caller advertises
the reserved name, and `QueryHit`/`QueryResult` reject `VisualFamily.SURFACE_QUAD`
hits. Ordinary triangle picking, fabricated hits and fall-through picks through
unsupported surface occluders remain refused by providers. Future query metadata
needs source polygon/edge identity, sampled and nearest-edge positions, attachment
identity and committed visual/camera/layout revisions; this profile implements no
such result payload.

## Provider qualification still required

Use one view-wide float64 origin and scale consistently for surface faces, rings,
other meshes, view box, camera and clipping. Revalidate winding, distinctness,
planarity and visible projected precision after rebasing. Widths remain screen
relative under camera changes and convert to framebuffer pixels once per device
scale. Interior samples use face depth; exterior ring samples use nearest authored
edge depth. Never stroke a private fill diagonal or a clipping-generated edge.
Reject unsupported semantics before partial emission. Equal-depth unrelated faces
have no priority guarantee, and source overdraw multiplicity must be preserved.

Core tests and authored high-precision CPU geometry controls establish record,
geometry, ownership, transport, revision and refusal behavior. They do not establish
GPU depth, clipping, near-plane rings, alpha seams, motion, standalone replay, browser
parity or gallery acceptance. These remain separate exact-runtime provider gates.
