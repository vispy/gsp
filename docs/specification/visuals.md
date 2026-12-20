# Visual semantics

A visual describes what to draw. A point cloud specifies positions and diameters. A set of lit spheres needs centers, radii and a lighting model. Both share fields such as `id`, `coordinate_space`, `transform` and `visible`. Use the sections below to check the geometry and appearance rules for each kind of visual.

This chapter is a protocol contract, not an implementation guide. A visual never carries shaders, pipelines, native artists, device buffers, windows or backend handles. Those belong to whichever implementation renders the scene.

A visual is a validated data description:

- Its numeric arrays have a declared rank, cardinality, dtype and finite-value policy.
- Its colors are explicit RGBA.
- Its positions are in a declared `data` or `ndc` coordinate space. Screen-space widths and sizes are in logical pixels.
- Nothing is inferred from backend defaults.

[Views, transforms, and layout](views-layout.md) defines how DATA and NDC positions are converted. Optional projected views, such as polar, are covered in [Coordinate transforms and projected views](xform.md).

### How to read this chapter

Start with [Common rules](#common-rules), which apply to every visual. The family sections follow, from point-like samples (points, markers, pixels, spheres, vectors and primitives) to segments and paths, images, text and meshes. The chapter ends with color scales, which several families share. Each family section has a short summary, a field table and numbered `GSP-VIS-*` rules.

The chapter uses two kinds of identifier:

| Identifier | Example | What it means |
|---|---|---|
| Numbered rule | `GSP-VIS-001` | The target contract that every conforming record and renderer must follow. |
| Capability ID | `spherevisual.v1` | A behavior that an adapter (a backend integration) advertises because it actually provides it. |

If an adapter lacks a capability, it either rejects the request or reports an advertised adaptation (`GSP-VIS-005`). Rendering support never implies query or update support.

## Common rules

Every visual must have a valid identifier. Numeric arrays must match the declared rank, cardinality, dtype and finite-value policy. Colors use an explicit RGBA representation. Coordinate space and transforms are never inferred from backend defaults.

Screen-space widths and sizes are logical pixels unless a specific contract states otherwise. Draw order has meaning only where the relevant visual and depth contract defines it.

### Common visual fields

| Field | Type | Required | Default | Meaning |
|---|---|---:|---|---|
| `id` | identifier | yes | — | Public visual identity. |
| `coordinate_space` | `data` or `ndc` | no | family-specific | How positions are interpreted. |
| `transform` | transform binding or null | no | null | Declarative transform applied before view mapping. |
| `visible` | boolean | no | true | Whether the visual contributes to the scene. |
| `order` | finite number | no | 0 | Family/attachment order where depth does not override it. |

### Rules for all visuals

| Rule | Requirement |
|---|---|
| `GSP-VIS-001` | Numeric position, size, angle, width, UV, normal and scalar arrays contain finite values, unless a family explicitly defines a sentinel encoding. |
| `GSP-VIS-002` | Array cardinalities are exact. Broadcasting applies only to fields explicitly documented as scalar-or-per-item. |
| `GSP-VIS-003` | RGBA8 uses four `uint8` channels in red, green, blue, alpha order. Floating colors, where accepted, are finite and within `[0,1]`. Implicit clipping is invalid. |
| `GSP-VIS-004` | Screen-space values are logical-pixel lengths or diameters, not backend area units or device pixels. Negative widths and sizes are invalid. Point and builtin marker diameters may opt into the `ZoomScale` multiplier (see [Zoom-dependent diameters](#optional-diameter-zoom-rule)). A zero exponent keeps sizes fixed in logical pixels. |
| `GSP-VIS-005` | An unsupported field causes rejection or an advertised adaptation. Silently dropping it is forbidden. |

## Points and markers

These families draw one item per position:

| Family | Draws | 3D requirement |
|---|---|---|
| `PointVisual` | Circular point samples with per-item positions, sizes and colors. | `(N,3)` positions need an accepted 3D view/coordinate combination. |
| `MarkerVisual` | Points with a semantic marker shape, angle, fill and stroke. | Accepted `(N,3)` positions only. |
| `PixelVisual` | Screen-aligned square samples. | DATA-space `(N,3)` needs `View3D`. |
| `SphereVisual` | Analytic spheres in DATA space. | Always needs `View3D`. |
| `VectorVisual` | Independent straight vectors. | DATA-space `(N,3)` needs `View3D`. |
| `PrimitiveVisual` | Raw point, line or triangle topologies. | See its section. |

### PointVisual

| Field | Type | Cardinality | Default |
|---|---|---|---|
| `positions` | float32/float64 array | `(N,2)` or `(N,3)` | required |
| `colors` | RGBA array or null | `(N,4)` | null when scalar encoding is present |
| `sizes` | float scalar/array | scalar or `(N,)` logical-pixel diameter | `1` |
| `color_encoding` | scalar encoding or null | values `(N,)` | null |

Exactly one source controls the point color slot: either direct colors or a scalar color encoding. `(N,3)` positions require an accepted 3D view/coordinate combination. (`GSP-VIS-006`)

#### Blending

The optional keyword-only `blend` field defaults to `"source_over"`. For 3D points, `"additive"` requests RGB accumulation: the source color multiplied by source alpha, plus the destination color. Alpha coverage still follows source-over.

Additive blending suits luminous particles. Overlapping particles can saturate the color target, and the result does not show which particle is nearer. Updating an existing rendered point visual keeps its blend mode. An adapter that cannot implement the requested mode must reject it. Ordered 2D panels keep the source-over rule in GSP-SCENE-031.

### MarkerVisual

| Field | Type | Cardinality/default |
|---|---|---|
| `positions` | float array | `(N,2)` or accepted `(N,3)` |
| `shape` | marker enum or tuple | scalar or `N`; disc, square, triangle, diamond, `thin_diamond`, cross |
| `fill_colors` | RGBA array or null | `(N,4)` or scalar encoding |
| `sizes` | non-negative float | scalar or `(N,)` diameter |
| `angle` | finite radians | scalar or `(N,)`; default `0` |
| `stroke_color` | RGBA | uniform or explicitly supported per-item form |
| `stroke_width` | non-negative logical pixels | default `0` |

Marker angle is in radians, measured according to the panel orientation contract. Substituting a different marker shape counts as adapted support and reports both the requested and the realized shape. In particular, a backend must not draw points in place of an unsupported marker shape without declaring that adaptation. (`GSP-VIS-007`)

#### Thin diamond geometry

A `thin_diamond` is a centered rhombus. Before rotation, its vertical diagonal equals the item size `s` and its horizontal diagonal equals `0.6s`. Relative to the marker position, its vertices are `(0, ±0.5s)` and `(±0.3s, 0)`. The marker angle rotates these vertices about the marker position.

#### Stroke placement

For disc, square, diamond and thin diamond markers, the stroke lies inside the marker outline. `sizes` is the outer painted extent (diameter, side or diagonal). The stroke covers the outermost `stroke_width` pixels, measured perpendicular to the outline. A fully transparent fill leaves a hollow outline. Stroke placement for triangle and cross markers is not yet specified. (`GSP-VIS-008`)

The optional `markervisual.disc.opaque_inset.v1` extension identifies renderers that keep coverage opaque across the inner edge of a disc whose fill and stroke are both opaque. This holds for all positive widths, including subpixel widths. A stroke that reaches the radius covers the entire disc. The extension also applies to the same disc style in a legend.

The Datoviz adapter checks the loaded library version, because earlier versions accepted the same style fields but clamped thin widths and left a visible seam.

<span id="optional-diameter-zoom-rule"></span>
### Zoom-dependent diameters

`PointVisual` and builtin `MarkerVisual` accept a keyword-only `zoom_scale: ZoomScale`. This immutable rule makes diameters grow or shrink as the view zooms.

| Parameter | Constraint | Default |
|---|---|---|
| `zoom_scale` | finite exponent | `0` |
| `min_scale` | lower bound on the multiplier | `.5` |
| `max_scale` | upper bound on the multiplier | `4` |
| `home_spans` | positive finite | `(2, 2)` |

The bounds must contain identity: `0 < min <= 1 <= max`.

To compute the multiplier:

1. At the current positive spans `(cx, cy)`, magnification is the geometric mean of `(home_x/cx, home_y/cy)`.
2. Raise magnification to the exponent.
3. Clamp the result to the bounds.

Implementations evaluate this in log space. An invalid span never silently falls back to identity. Marker stroke and antialias margins stay fixed. Device scaling applies once, after logical diameters are computed. Authored sizes stay unchanged, including zero diameters, and home spans survive scene snapshots.

#### Supported configuration

A backend must expose `visual.diameter_zoom_scale.v1` or reject the opt-in. This version supports only:

- one unlinked linear 2D DATA view, with automatic aspect or a fixed data aspect adjusted through the limits (`DATALIM`);
- one panel;
- no extra visual transform;
- ordinary builtin marker shapes.

When the rule is enabled, any other configuration fails before resources are created.

These operations also fail explicitly and need a fresh supported path instead:

- scene queries, except for [point IDs returned by Datoviz](../scaled-point-picking.md);
- replacing values of an already-rendered visual;
- Matplotlib interactive display.

In Datoviz, navigation that changes only the view ranges of an existing scene updates per-draw scalars. Static exports evaluate the rule once, from the snapshot's current view. Resetting to the authored home view requires rendering a fresh scene.

### PixelVisual

| Field | Type | Cardinality |
|---|---|---|
| positions | finite float array | `(N,2)` or `(N,3)` |
| colors | RGBA | uniform `(4,)` or per-item `(N,4)` |
| `pixel_size_px` | finite, strictly positive float | scalar or `(N,)` logical-pixel width |

DATA-space `(N,3)` pixels require `View3D`. Per-item state and backend handles are not protocol fields.

### SphereVisual

| Field | Type | Cardinality/default |
|---|---|---|
| `positions` | finite float array | `(N,3)` DATA coordinates |
| `radii` | positive finite float | scalar or `(N,)` DATA-unit radius |
| `colors` | RGBA | uniform `(4,)` or per-item `(N,4)` |
| `coordinate_space` | coordinate-space enum | fixed `data` |
| `shading` | `SphereShading` | `legacy` (default), `unlit_rgba`, or `lambert` |

A sphere scene requires `View3D`. Backend handles and the choice between tessellation and impostors are not protocol fields.

`spherevisual.v1` preserves sphere centers, DATA-unit radii and RGBA association. Analytic per-fragment surface depth is a separate capability, `spherevisual.analytic_surface_depth.v1`. Painter ordering by center depth, or approximating each sphere as a projected circle in the view plane, must be advertised as adapted behavior and does not satisfy the analytic-depth capability. (`GSP-VIS-016`)

#### Shading modes

| `shading` | Capability | Behavior |
|---|---|---|
| `legacy` | — (default) | Keeps the existing v1 backend appearance. No material parity is promised. |
| `unlit_rgba` | `spherevisual.shading.unlit_rgba.v1` | Explicit unlit RGBA. |
| `lambert` | `spherevisual.shading.lambert.v1` | Diffuse lighting, defined below. |

Lambert normalizes the analytic outward DATA-space normal `n` and the world-fixed direction to the light `l`, then computes `L = clamp(ambient + intensity * max(0, dot(n,l)), 0, 1)` and multiplies normalized protocol RGB by `L`. Alpha is unchanged. An absent directional light contributes zero. This is arithmetic on protocol channels and makes no color-space conversion claim. See repository ADR-0038 (`adrs/ADR-0038-sphere-shading-v1.md`) for compatibility and backend limits.

### VectorVisual

| Field | Type | Cardinality/default |
|---|---|---|
| `positions`, `vectors` | finite float arrays | matching `(N,2)` or `(N,3)`; every vector nonzero |
| `colors` | RGBA | uniform `(4,)` or per-item `(N,4)` |
| `widths_px` | positive finite float | scalar or `(N,)` logical-pixel width |
| `scale` | positive finite float | scalar; default `1` |
| `anchor` | `tail`, `center`, `head` | default `tail` |
| `start_cap`, `end_cap` | `none`, `butt`, `round`, `triangle_in`, `triangle_out`, `square` | `butt`, `triangle_out` |

The caps use the registered six-value cap vocabulary shown above.

Canonical tail/head endpoints are resolved from the position, the scaled vector and the anchor before backend lowering. Adapters must not apply scale or anchor a second time. (`GSP-VIS-017`)

| Capability | Covers |
|---|---|
| `vectorvisual.straight.v1` | Endpoints, colors, widths and cap association. |
| `vectorvisual.positions3d.data.view3d.v1` | DATA-space 3D vectors (requires `View3D`). |
| `vectorvisual.triangle_head.v1` | Triangle caps. |

### PrimitiveVisual

`PrimitiveVisual` is a deliberately limited low-level type for geometry that no other family describes: point lists, line lists, line strips, triangle lists and triangle strips. It contains positions, colors and an optional flat public vertex-index stream. It has no shader, pipeline, material, depth, culling, instancing, restart, adjacency, normals, textures or native-handle fields.

| Field | Type | Cardinality/default |
|---|---|---|
| `topology` | topology enum (the five above) | required |
| `positions` | finite float array | `(N,2)` or `(N,3)` |
| `colors` | RGBA or null | uniform `(4,)` or per-vertex `(N,4)` when no encoding is present |
| `indices` | non-negative integer array or null | flat public vertex indices; default null |
| `coordinate_space` | `data` or `ndc` | default `data` |
| `transform` | transform binding or null | default null; 2D only |
| `color_encoding` | `ScalarColorEncoding` or null | optional vertex scalars for 2D triangle lists and strips |

#### Vertex stream and topology sizes

Read vertices in position order if `indices` is null. Otherwise follow the indices exactly (`GSP-VIS-018`). Indices are finite integers, non-negative and strictly less than the position count `N`. Topology cardinality is validated against this effective stream:

| Topology | Effective stream length |
|---|---|
| Point list | at least one |
| Line list | even, at least two |
| Line strip | at least two |
| Triangle list | multiple of three |
| Triangle strip | at least three |

| Capability | Covers |
|---|---|
| `primitivevisual.v1` | The five unindexed topologies, with their topology-specific capability IDs. |
| `primitivevisual.indexed.v1` | Indexed realization, in addition to `primitivevisual.v1`. |
| `primitivevisual.scalar_color.v1` | Scalar vertex colors; looked up the same way as `primitivevisual.v1`. |

#### Scalar vertex colors

To color a primitive from scalars:

- set `colors=None`;
- supply a `ScalarColorEncoding` with slot `COLOR`, explicit domain `VERTEX` and exactly one finite scalar for each of the N public vertices;
- supply exactly one matching color scale in the scene.

Direct RGBA and scalar encoding are mutually exclusive. Any colorbar linked to this primitive must use the same scale and panel.

Matplotlib and Datoviz map scalars through the canonical color scale, with the encoding alpha, before applying indices. For a flat triangle, repeat the scalar at all three vertices. Otherwise the renderer interpolates the mapped vertex colors across the triangle (Gouraud shading). The Matplotlib adapter requires an affine transform for Gouraud shading. Rasterization and color interpolation can differ between backends.

This capability does not cover scalar queries, 3D geometry, points or lines. Updating the positions of an already-rendered primitive keeps the encoding. Changing the encoding, its values or the shared scale requires a new scene.

## Segments and paths

There are two line families, and they differ in how they connect:

- `SegmentVisual` draws independent line segments. Each segment has its own start, end, color and width.
- `PathVisual` draws connected polylines, split into one or more subpaths. Neighboring vertices in a subpath are joined.

Both families state width, cap and join semantics explicitly. Connectivity must not be guessed from NaN separators unless the contract explicitly accepts that encoding.

Independent segments and connected paths have different rules for joins and end caps (`GSP-VIS-008`). Converting one to the other is an adaptation unless topology and cap/join behavior remain exactly equivalent. (The marker-stroke rule under MarkerVisual also uses this ID. The two rules are distinct, and both are normative.)

### SegmentVisual

| Field | Type | Cardinality/default
|---|---|---|
| `starts`, `ends` | float arrays | matching `(N,2)`, or `(N,3)` where accepted
| `colors` | RGBA | `(N,4)`
| `widths` | non-negative float | scalar or `(N,)` logical pixels
| `cap` | `butt`, `round`, `square` | default `butt` |

### PathVisual

| Field | Type | Cardinality/default
|---|---|---|
| `positions` | float array | `(N,2)`, or `(N,3)` where accepted
| `path_lengths` | positive integer tuple | sum equals `N`; each accepted subpath has at least 2 vertices
| `colors` | RGBA or null | family-defined uniform or per-subpath association; null only with `color_encoding`
| `width` | non-negative float | logical pixels
| `cap` | cap enum | default `butt`
| `join` | `miter`, `round`, `bevel` | default `miter`
| `miter_limit` | positive finite float | required for miter behavior; default contract value |
| `color_encoding` | scalar encoding or null | one value per subpath `(len(path_lengths),)`, slot `color`, domain `item`; mutually exclusive with `colors`; default null |
| `dash` | `StrokeDash` or null | one pattern for every subpath; default null (solid) |

#### Dashed paths (`GSP-VIS-022`)

`PathVisual.dash` dashes the stroke with a `StrokeDash`. One pattern applies to every subpath.

**Pattern and units.** `pattern` alternates on and off lengths, starting with on. `offset` advances the pattern. Both are in logical pixels; physical pixels are logical pixels times the device-pixel ratio. These lengths are neither data units nor multiples of the stroke width, so navigation, resizing and width changes never change them.

**Normalization.** An odd-length pattern is repeated once. `offset` is reduced modulo the period `sum(pattern)`. The record stores these normalized values.

**Rejected patterns.** A pattern is rejected when it is empty, has more than 16 entries after repetition, contains negative or non-finite values, or has a zero period. Use null for a solid stroke.

**Where dashes fall.** Arc length `s` is measured in screen space for the current view, starting at the first vertex of each subpath. The stroke is on when `(s + offset) mod period` lies in an on interval. Arc length runs continuously across vertices and joins, and restarts at the first vertex of every subpath. It never restarts at clip, view or storage boundaries, so panning does not slide dashes along the stroke.

**Caps and joins.** `cap` applies to both ends of every dash, including subpath ends, as SVG `stroke-linecap` does. A zero on length paints only its caps. `join` and `miter_limit` apply where a dash spans a vertex. When a subpath's last vertex repeats its first, the pattern starts and ends there and no join is drawn at that seam.

**Queries and picking.** Dashing changes coverage, not identity or footprint. Queries and picking report the same result as for the solid stroke, including pixels in the gaps, as Matplotlib's `Line2D.contains` does.

**Rendering and support.** Dashed paths are always stroked (path rendering reason `ineligible_dashed`). Adapters that support dashing advertise `pathvisual.dash.logical_px.v1`; any other adapter refuses dashes. Drawing a requested dash as a solid line is not an acceptable adaptation.

**Matplotlib reference.** The reference adapter uses unscaled Agg dashes and inherits one Agg deviation: Agg restarts the pattern where a stroke enters the canvas from outside. Conformance scenes therefore keep dashed subpaths inside the canvas.

## Images

`ImageVisual` draws a sampled field, either RGBA or scalar. Origin, interpolation and coordinate placement are explicit, and a scalar image can use a color scale. Scalar values are normalized before the canonical colormap is applied. Supporting image rendering does not imply supporting image-texel queries; those are separate capabilities.

### ImageVisual

| Field | Type | Required/default
|---|---|---|
| `image` | contiguous array | required; `(H,W,4)` RGBA or `(H,W)` scalar
| `extent` | four finite values | required for DATA placement; panel-NDC default may be full panel
| `origin` | `upper` or `lower` | required; no backend default
| `interpolation` | `nearest`, `linear` or `hanning` | default `nearest`
| `color_encoding` | scalar encoding | required for non-RGBA scalar mapping beyond the fixed gray shorthand |

Image row orientation is defined before view transforms. Interpolation describes sampling, not color normalization. Scalar normalization follows the color-scale contract. Where NaN, under and over handling is supported, it must be explicit. (`GSP-VIS-009`)

#### Hanning interpolation (`GSP-VIS-021`)

`ImageInterpolation.HANNING` resamples the colour-mapped RGBA image, that is, after scalar colour mapping.

| Aspect | Definition
|---|---|
| Kernel | separable Hanning, w(d) = 0.5 + 0.5·cos(π·d/r), evaluated at texel centres
| Radius r (per image axis) | max(1, source texels per display pixel)
| Edges | clamped
| Averaging | premultiplied alpha |

When upsampling, this gives cosine interpolation between the two nearest texels. When downsampling, it averages the footprint of each display pixel. This matches Agg's `image_filter_hanning` as Matplotlib draws `interpolation="hanning"` at the `rgba` stage. Adapters advertise `imagevisual.interpolation.hanning.v1`, and refuse the mode if they do not support it.

## Text

`TextVisual` holds strings, positions, a size in logical pixels, anchors, rotation, color and a generic font role. Guide labels and titles stay guides; they are not ordinary text visuals. Which view a text visual needs depends on its dimension and coordinate space:

| Positions | Coordinate space | Requirement
|---|---|---|
| 2D | DATA | `View2D`
| 2D | NDC | no view (viewless)
| 3D | DATA only | `View3D`; drawn as screen-facing overlay text; no 2D visual transform |

### TextVisual

| Field | Type | Cardinality/default
|---|---|---|
| `text` | tuple of Unicode strings | `N`
| `positions` | float array | `(N,2)`, or `(N,3)` where accepted
| `size` | positive logical pixels | scalar or `(N,)`
| `anchor_x` | left/center/right | scalar or `N`
| `anchor_y` | baseline/top/center/bottom | scalar or `N`
| `rotation` | finite radians | scalar or `(N,)`; default `0`
| `colors` | RGBA | `(N,4)`
| `font_role` | default/sans/serif/monospace | generic role, not a font handle |
| `offset_px` | finite float logical pixels, +x right, +y up | `(N,2)` or absent (zero); 2D positions only |

Anchors refer to the resolved text layout box. A backend that cannot shape or measure the requested text may adapt only if it advertises a font/text capability, and it reports the deviation. Guide text keeps its guide identity. (`GSP-VIS-010`)

#### Pixel offsets (`GSP-VIS-020`)

With `textvisual.pixel_offset.v1`, each resolved 2D anchor is shifted by its display-plane logical-pixel offset before the layout-box anchor is applied. The offset does not rotate with the text and does not scale with navigation. DATA text therefore stays a fixed on-screen distance from its DATA point, like Matplotlib `annotate(..., textcoords="offset points")`. Backends without this capability fail explicitly.

#### 3D billboard text (`GSP-VIS-019`)

With `textvisual.billboard3d.v1`, retained camera updates preserve the projected DATA anchor, logical-pixel font size, RGBA, layout-box anchor, display-plane rotation, item order and visual overlay order. Billboard text is a logical overlay; it does not imply that scene geometry hides it through fragment depth.

The capability `textvisual.billboard3d.depth_occlusion.v1` is registered but no adapter advertises it yet. It stays unadvertised until an implementation is shown to meet the depth behavior exactly.

Not yet specified for text: multiline layout, rich text, exact font files, shaping guarantees, glyph identity, atlas access, and text/glyph queries.

## Meshes

`MeshVisual` draws triangles, either indexed or with an accepted unindexed topology. This contract covers:

- uniform or per-face RGBA;
- opaque depth;
- flat Lambert shading from face normals;
- face culling based on the projected triangle;
- unlit Texture2D records.

Vertex-normal shading, general material graphs, arbitrary transparency, instancing and volume rendering are outside this contract.

Rendering a mesh does not imply that its triangles can be picked. Identity, geometry, barycentric, depth and facing query payloads each require their own capability.

### MeshVisual geometry and color

| Field | Type | Required/default
|---|---|---|
| `positions` | finite float `(N,2)` or `(N,3)` | required
| `faces` | integer `(M,3)` | required for indexed topology; indices in `[0,N)`
| `color` | RGBA `(4,)`, `(M,4)`, or accepted `(N,4)` | required unless material supplies the slot
| `color_mode` | uniform/face/vertex | inferred only when cardinality is unambiguous
| `depth_mode` | auto/disabled/enabled | limited by view/material capability
| `face_culling` | none/back/front | default none
| `shading` | unlit_rgba/flat_lambert/texture2d_unlit | default unlit_rgba |

### Flat Lambert fields

| Field | Type | Rule
|---|---|---|
| `normal_mode` | none/face/vertex | this contract accepts face normals only
| `normals` | finite float `(M,3)` | normalized or normalized by the specified deterministic rule
| `normal_generation` | none/face_flat | generated face normals use declared winding
| directional light | direction, color, intensity | finite, typed View3D lighting state |

### Texture2D unlit fields

| Field | Type | Rule
|---|---|---|
| `texture2d_id` | Texture2D resource ID | required
| `uv_mode` | vertex | the only supported mode
| `uvs` | finite float `(N,2)` | one UV per mesh vertex
| `texture_filter` | nearest/linear | visual-owned; default nearest; one value controls min and mag
| base color | uniform RGBA | multiplicative color under the accepted equation |

### Mesh rules

| Rule | Requirement
|---|---|
| `GSP-VIS-011` | Mesh topology is triangles. Support for degenerate triangles, projected clipping, depth, culling and transparency each depends on an advertised capability. A mesh that rasterizes successfully has not thereby shown that it meets these semantics exactly.
| `GSP-VIS-012` | Flat Lambert uses deterministic face normals and accepted light/color arithmetic. Smooth/Phong shading is outside GSP 0.2. Validating the texture protocol is independent of whether a renderer supports the material.
| `GSP-VIS-013` | Conformant opaque 3D depth requires per-fragment ordering for the advertised view and mesh combination. CPU average-face sorting is adapted reference behavior, not conformant GPU depth.
| `GSP-VIS-014` | Face culling is evaluated from projected NDC winding under the accepted front-face convention. Query picking excludes culled and projected-degenerate triangles under the same snapshot. |

<span id="palettes-normalizers-guides-and-color-updates"></span>

## Color scales

A `ColorScale` names a canonical colormap and a finite normalization domain, with `vmin < vmax`. Linear normalization computes `(value-vmin)/(vmax-vmin)`, then applies clamping or an explicit under/over policy.

A named colormap is protocol vocabulary, not a lookup in a backend registry. Displayed RGBA, normalized scalar and source scalar query payloads are requested separately, and each requires its own capability. (`GSP-VIS-015`)

<a id="additive-scalar-color-resource-revision"></a>
### Palettes and normalizers

#### ListedPalette

`ListedPalette(rgba8, label=None)` holds 1–65,536 straight (non-premultiplied) RGBA8 rows. A normalized coordinate `u` selects row `min(N-1, floor(N * clamp(u, 0, 1)))`; rows are never interpolated.

- The label is descriptive only. Identity and equality depend on the array shape and every byte.
- Mapping cache keys also include the normalization and extreme colors.
- The rows are immutable: callers cannot change them through memory they still hold or by re-enabling NumPy writes.

#### Normalizers

| Normalizer | Domain | Default clipping | Out-of-range behavior |
|---|---|---|---|
| `LinearNormalize` | finite `vmin < vmax` | `clip=True` (boolean only) | With `clip=False`, values below/above select `ExtremeColors.under/over`, or the first/last palette row when those colors are absent. |
| `BoundaryNormalize(edges, indices, clip=False, extend=NEITHER)` | finite, increasing edges; one resolved palette index per ordinary half-open bin | `clip=False` | See below. |
| `LogNormalize(vmin, vmax, clip=False)` | binary64 log10 coordinates; strictly positive limits that stay distinct after the transform | `clip=False` | See below. |

Rules shared by all normalizers:

- Scalar-encoding alpha is applied once, after the row or special color is selected.
- When values are clipped, the raw range classification (under, in range, over) is still recorded.
- Finite-only mapping explicitly rejects nonfinite inputs and coordinates that binary64 cannot represent.

**LinearNormalize.** Exact endpoints map to ordinary rows, not to under/over.

**BoundaryNormalize.**

- A value equal to an interior edge selects the upper bin. A value equal to the final edge selects over.
- With clipping, under values use the first bin's index. Values at or above the final edge use the final palette row, even when a single ordinary bin uses the middle row.
- Normalizer extension regions reserve palette rows independently of the guide's end geometry.
- Clipping and normalizer extensions cannot be combined.
- Indexed queries have no continuous raw or clipped coordinate.

**LogNormalize.**

- Positive values outside the domain keep the range classification from comparing source values.
- Without clipping, nonpositive values are bad, with the nonpositive reason. With clipping, they select the first row, are classified as under and have no raw logarithmic coordinate.
- Explicit masks are applied before either policy.
- Exact endpoints snap to zero and one.
- A source LogNorm can round an adjacent out-of-range value onto an endpoint, whereas authored GSP keeps the declared under/over color. A source importer must explicitly report that color or precision mismatch.

### Invalid values

Scalar encodings and linked scalar images may add an owned boolean `valid` array and a uint8 `invalid_reasons` array, each with exactly the scalar shape.

| Reason code | Meaning |
|---|---|
| valid=0 | value is valid |
| masked=1 | explicitly masked |
| nonfinite=2 | source value was nonfinite |
| nonpositive=3 | value is not positive (logarithmic normalization) |

- Reasons must agree with the mask.
- Stored scalar payloads are always finite. A nonfinite source is stored as a finite placeholder value, and queries report no source value.
- An explicitly masked value keeps its finite source value and resolves to the bad color before clipping.
- Mapping and source-address inspection apply the bad color's alpha exactly once.
- Flat contour triangles need the same validity at all three vertices.

### Serialization and payload versions

`ColorScale.to_dict/from_dict` is a strict, standalone JSON codec. An old reader must never silently drop new fields.

| Format ID | Use |
|---|---|
| `gsp.color-scale@0.1` | Keeps the original defaults and fields. |
| `@0.2` | Requires `gsp.color-plan@0.2`. |
| `gsp.scalar-color-query@0.2` | `ScalarColorQueryV2`: index bounds follow the palette size; a special color gets no invented ordinary index; records semantic RGBA and a scene revision. |
| `gsp.colorbar-query@0.2` | Guide hit results, with semantic provenance and revision. |

`requires_color_plan` reports which scales need the color-plan capability, before any adapter resources are allocated. Existing scenes with named, clipped linear scales, and query payload `@0.1`, remain compatible.

### Contour bands and source cells

`ContourBands` is its own scene resource. It stores the original edges, a representative value per band and optional typed end representatives. Empty intervals stay in the list.

- Triangle encodings refer to the resource by ID and give one band ordinal per emitted triangle.
- All three vertices of a triangle must repeat the band's original representative, and an indexed vertex cannot be shared by two bands.

Expanded flat triangle encodings may keep owned `source_cell_ids`, one nonnegative integer per triangle. An explicit source-address query then returns the original cell as the item ID and the emitted triangle as the face index, including two triangles that share one cell. This metadata forces scalar query revision 2, even if the linked palette and normalizer use the original defaults.

### Color guides

A guide body selects continuous, bins or a shared bands resource explicitly. A contour guide may span different bounds than its scale. Guide spacing and the guide-axis transform are independent of scalar normalization; inversion is applied once, after the canonical fractions are computed.

`guide_plan` returns immutable flat colors and cell fractions, deterministic ticks and labels. Source-address inspection keeps point/path ordinals, (row, column) texels and original flat triangles. It does no pointer picking and never interpolates inside a contour face.

#### Guide ends

`GuideEnds` sets the side, a triangle or rectangle shape, positive low/high body fractions and a stored length policy: fixed, auto_uniform, auto_data or auto_guide. Keeping the source's automatic end-length convention separate from the guide-axis transform lets, for example, a logarithmic contour axis draw proportional logarithmic bodies with data-proportional automatic ends.

- Band ends map their original representatives through the shared scale.
- Clipped normalizers ignore custom extreme colors where the source would select an endpoint row.
- `anchor_fraction` positions the shortened overall guide.

#### Ticks and labels

- Continuous palette cell edges are the inverse-normalized coordinates k/N, mapped through the independent guide function.
- `auto_ticks=False` means an explicitly empty major tick set, as opposed to automatic selection.
- Markup for major and minor labels is set per label, defaults to plain and uses the existing restricted mathtext capability. Dollar characters never imply markup.
- Minor tick values, labels and style are explicit and use the same body-coordinate function as major ticks.
- Core plans keep every requested item. Adapters must advertise and enforce their own limits on labeled and unlabeled ticks before allocation.
- Guide JSON in the earlier format omits the new fields and keeps its original style defaults.

#### Guide hit testing

The shared guide hit helper inspects physical body fractions, applies inversion once and returns `gsp.colorbar-query@0.2`. Hits on an extension have no invented body coordinate. Adapter picking also checks the lateral area of the actual extension triangle.

`guide_query_result` requires GUIDES scope, PANEL logical coordinates and FRONTMOST policy. It checks measured body rectangles and containment in triangular or rectangular ends, and follows reverse guide paint order. The adapter checks that the snapshot is current before calling it. The result has an explicit hit, miss, unsupported or invalid status.

### Capabilities and color scene updates

| Capability | Covers |
|---|---|
| `query.colorbar.color_plan.v1` | Colorbar (guide) queries |
| `scene.update.color_plan.v1` | Color scene replacement |

`required_color_capabilities` and `validate_color_capabilities` check rendering requirements against explicit backend palette and tick limits. Rendering support does not imply query or update support.

`gsp.color_updates.prepare_color_scene_update` validates a complete, immutable color replacement. It returns the affected scale, visual and guide identities, semantic scene fingerprints and a revision.

- Supported changes: palette size and domain, adding or removing validity and labels, and replacing 2D flat contour geometry.
- Unrelated scene fields and visual identity and order are preserved. A no-op keeps the old revision.
- This core descriptor publishes nothing. The backend allocates a candidate, calls `validate_color_scene_update` again immediately before publishing, swaps once, and owns rollback and teardown.
- The older point and frame update APIs refuse color-plan metadata and keep their original, narrower contract.

### Adapter session APIs

Both in-process adapters provide:

- `session.inspect_scalar_color(visual_id, index=..., scene_id=...)` inspects a source address: a row and column for a scalar image, or an item ordinal for a path, point or flat triangle.
- `session.update_color_scene(scene, expected_revision=n)` applies to scenes resolved offscreen by the adapter. It draws a complete candidate and rechecks the proposal before swapping. Pass the returned revision to the next replacement. A stale revision or a failed draw leaves the old scene available. Consumed layouts, figure layers and native live views need their own layout or frame lifecycle.

A guide may use an independent band resource for a continuous image, including explicit linear guide boundaries on a logarithmic image. Only contour geometry carries band ordinals. Measured guide queries use top-left, panel-local logical pixels; reuse the returned layout ID to require the same measured geometry and scene revision.

### Datoviz limits

| Limit | Value |
|---|---|
| Labeled readings, including major ticks | up to 16 |
| Additional unlabeled minor ticks | 256 |
| Label length | shorter than 128 UTF-8 bytes |

Exceeding a limit fails before native allocation.

## Related chapters

- [Views, transforms, and layout](views-layout.md): coordinate spaces (`DATA`, `NDC`, logical pixels), `GSP-VIEW-001`/`GSP-VIEW-002`, and affine transforms used by `coordinate_space` and `transform`.
- [Coordinate transforms and projected views](xform.md): the optional `VIEW2D_PROJECTED` view kind, the `POLAR` registry entry, and `VisualAttachment.interpolation`.
