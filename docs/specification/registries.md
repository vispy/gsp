# Normative registries

Suppose a client creates a mesh with `create-visual` and asks for `meshvisual.material.flat_lambert.v1`. Will that identifier mean the same thing in every later GSP release? Yes. Does finding it on this page mean a particular backend will render it? No.

This chapter is the normative list of stable public identifiers in GSP: core command kinds and their payload contracts, core visual families, capability identifiers, diagnostic code namespaces, and payload kind identifiers.

To find out what a backend actually supports, read its session snapshot and [Backend profiles](backend-profiles.md). For how commands travel, see [Transports and extensions](transports-extensions.md).

## How identifiers stay stable

- Once an identifier is assigned, its meaning stays fixed.
- When an identifier is removed, it is recorded as reserved or replaced. It is never reused for different semantics.
- This stability is part of the protocol contract, not a property of any particular implementation.
- A registry entry defines only semantic identity. A backend declares support through a session snapshot and an evidence profile. Being in this registry is not a support claim. (`GSP-CAP-011`)

## Core command kinds

Each command kind binds a name to a payload shape. For example, `create-visual` and `update-visual` carry a typed visual payload, and `panel-query` carries a `QueryRequest`.

| Identifier | Payload contract |
|---|---|
| `initialize` | Initialization request. This is a transport entry point, not an ordinary mutation of an active session. |
| `query-capabilities` | No target. Returns the current immutable snapshot. |
| `create-resource`, `update-resource` | Typed resource payload |
| `create-transform`, `update-transform` | Typed transform payload |
| `set-panel-state` | Panel/view/guide/attachment state payload |
| `create-visual`, `update-visual` | Typed visual payload |
| `submit-frame` | Frame submission payload |
| `panel-query` | `QueryRequest` |
| `shutdown` | Shutdown policy payload |

## Core visual families

`point`, `pixel`, `sphere`, `vector`, `primitive`, `marker`, `segment`, `path`, `image`, `text`, and `mesh`.

## Capability identifiers

The machine-readable registry is [`specs/requirements/registries.json`](https://github.com/vispy/gsp/blob/main/specs/requirements/registries.json). The tables below group the important accepted identifiers by area. As `GSP-CAP-011` states, a listing here is not a support claim. Check a session snapshot for actual support.

### Scene updates and single-mesh picking

| Identifier | Meaning |
|---|---|
| `scene.update.points.v1` | Replace point values in an existing scene and advance its revision |
| `query.mesh.single.v1` | Pick a single mesh face when a visible DATA mesh is the only visual in the scene |

### Navigation and View3D

| Identifier | Meaning |
|---|---|
| `interaction.view2d.navigation.v1` | Canonical View2D navigation actions |
| `view3d.static.orthographic.v1` | Static orthographic View3D |
| `view3d.static.perspective.v1` | Static perspective View3D |

### PixelVisual

| Identifier | Meaning |
|---|---|
| `pixelvisual.v1` | Screen-aligned square PixelVisual |
| `pixelvisual.positions3d.data.view3d.v1` | DATA-space 3D PixelVisual mapping |
| `pixelvisual.exact_logical_size.v1` | Square width exact in logical pixels |

### SphereVisual

| Identifier | Meaning |
|---|---|
| `spherevisual.v1` | DATA-space sphere centers, radii, and colors |
| `spherevisual.analytic_surface_depth.v1` | Analytic sphere surface depth per fragment |
| `spherevisual.shading.unlit_rgba.v1` | Explicit unlit sphere shading using protocol RGBA |
| `spherevisual.shading.lambert.v1` | Explicit sphere Lambert shading; the factor is clamped and alpha is unchanged |

### VectorVisual

| Identifier | Meaning |
|---|---|
| `vectorvisual.straight.v1` | Straight vectors with canonical resolved endpoints |
| `vectorvisual.positions3d.data.view3d.v1` | DATA-space 3D VectorVisual mapping |
| `vectorvisual.triangle_head.v1` | Semantic inward/outward triangle caps on vectors |

### PrimitiveVisual

| Identifier | Meaning |
|---|---|
| `primitivevisual.v1` | Points, lines and triangles with explicit topology |
| `primitivevisual.indexed.v1` | Optional flat public vertex-index stream |
| `primitivevisual.point_list` | Independent points |
| `primitivevisual.line_list` | Independent line pairs |
| `primitivevisual.line_strip` | Connected line strip |
| `primitivevisual.triangle_list` | Independent triangle triples |
| `primitivevisual.triangle_strip` | Triangle strip with alternating winding |

### TextVisual

| Identifier | Meaning |
|---|---|
| `textvisual.billboard3d.v1` | Screen-facing logical overlay text anchored in 3D DATA space |
| `textvisual.billboard3d.depth_occlusion.v1` | Strict billboard fragment-depth occlusion; registered, not implied |

### MeshVisual and textures

| Identifier | Meaning |
|---|---|
| `meshvisual.positions3d.data_view3d.v1` | DATA-space 3D mesh mapping |
| `meshvisual.positions3d.ndc.v1` | 3D mesh placement in NDC |
| `meshvisual.positions3d.opaque_depth.v1` | Depth testing for fully opaque 3D meshes in data coordinates |
| `meshvisual.material.unlit_rgba.v1` | Unlit RGBA material |
| `meshvisual.material.flat_lambert.v1` | Flat Lambert lighting with a normal per face |
| `texture2d.rgba8.v1` | RGBA8 Texture2D protocol resource |
| `meshvisual.material.texture2d_unlit.v1` | Unlit mesh with an RGBA8 texture |
| `meshvisual.texture_filter.linear.v1` | Bilinear mesh texture filtering at the base level |

### View3D queries

| Identifier | Meaning |
|---|---|
| `query.view3d.ray_readback.v1` | Canonical View3D ray context |
| `query.view3d.mesh_triangle_pick.v1` | Mesh triangle pick that returns identity only |
| `query.view3d.mesh_triangle_pick.geometry.v1` | Sibling capability carrying the geometry payload |
| `query.view3d.mesh_triangle_pick.facing.v1` | Sibling capability carrying the projected-facing payload |

## Diagnostic code namespaces

Each diagnostic code begins with a prefix that names its category.

| Prefix | Category |
|---|---|
| `protocol.*` | Version, state, sequencing, and command validation |
| `id.*` | Identifier/reference validation |
| `resource.*` | Data/resource validation and lifetime |
| `visual.*` | Visual schema and semantic validation |
| `view.*` / `layout.*` | View, navigation, transform, and layout |
| `capability.*` | Unsupported or missing capability |
| `adaptation.*` | Accepted semantic deviation |
| `query.*` / `pick.*` | Query request, payload, and freshness |
| `security.*` | Policy rejection and redaction |
| `backend.*` | Adapter/backend execution failures |

Stable mesh-pick diagnostic values that already exist, such as `pick.unsupported.backend`, `pick.stale.layout_snapshot`, and `pick.ambiguous.depth_tie`, remain reserved for the conditions they were accepted for.

Python enumerations use the identifiers in the machine-readable registry.

## Payload kind identifiers

| Identifier | Payload |
|---|---|
| `gsp.guide-query@0.1` | Guide contribution |
| `gsp.text-query@0.1` | Text item contribution |
| `gsp.mesh-query@0.1` | Mesh face contribution |
| `gsp.scalar-color-query@0.1` | Scalar/color mapping values |
| `gsp.transform-query@0.1` | Transform/inverse status |
| `gsp.view3d-query@0.1` | View3D ray/snapshot context |

Payload versions are separate from the package version. GSP 0.2 may keep an accepted 0.1 payload unchanged or register a replacement. It must not change an existing payload identifier.

## Related chapters

- [Transports and extensions](transports-extensions.md): how command batches that use these identifiers are exchanged without changing their meaning.
- [Backend profiles](backend-profiles.md): which registered visual families and commands each implementation supports.
