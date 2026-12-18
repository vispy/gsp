# Visual semantics

This chapter defines what a visual record may contain: semantic geometry and appearance, plus the common fields every visual shares, such as `id`, `coordinate_space`, `transform` and `visible`. It is a protocol contract, not an implementation guide. A visual never carries shaders, pipelines, native artists, device buffers, windows or backend handles. Those belong to whichever implementation renders the scene.

Think of a visual as a validated data description. Its numeric arrays have a declared rank, cardinality, dtype and finite-value policy. Its colors are explicit RGBA. Its positions are in a declared `data` or `ndc` coordinate space, and screen-space widths and sizes are in logical pixels. Nothing is inferred from backend defaults. [Views, transforms, and layout](views-layout.md) defines how DATA and NDC positions are converted. Optional projected views, such as polar, are covered in [Coordinate transforms and projected views](xform.md).

Visual records declare semantic geometry and appearance. They never contain shaders, pipelines, native artists, device buffers, windows, or backend handles.

## Common rules

Visual identifiers must be valid. Numeric arrays must have the declared rank, cardinality, dtype, and finite-value policy. Colors use explicit RGBA representation. Coordinate space and transforms are never inferred from backend defaults.

Screen-space widths and sizes are logical pixels unless a specific contract states otherwise. Draw order is semantic only where the relevant visual and depth contract defines it.

### Common visual fields

| Field | Type | Required | Default | Meaning
|---|---|---:|---|---|
| `id` | identifier | yes | — | Public visual identity.
| `coordinate_space` | `data` or `ndc` | no | family-specific | Interpretation of positions.
| `transform` | transform binding or null | no | null | Declarative transform applied before view mapping.
| `visible` | boolean | no | true | Semantic contribution flag.
| `order` | finite number | no | 0 | Family/attachment order where depth does not override. |

| Rule | Requirement
|---|---|
| `GSP-VIS-001` | Numeric position, size, angle, width, UV, normal, and scalar arrays contain finite values unless a family explicitly defines a sentinel encoding.
| `GSP-VIS-002` | Array cardinalities are exact. Broadcasting is limited to fields explicitly documented as scalar-or-per-item.
| `GSP-VIS-003` | RGBA8 uses four `uint8` channels in red, green, blue, alpha order. Floating colors, where accepted, are finite and within `[0,1]`; implicit clipping is invalid.
| `GSP-VIS-004` | Screen-space values are logical-pixel lengths or diameters, not backend area units or device pixels. Negative widths and sizes are invalid. Point and builtin marker diameters may opt into the `ZoomScale` multiplier described below; zero exponent preserves fixed logical-pixel sizes.
| `GSP-VIS-005` | An unsupported field produces rejection or an advertised adaptation; silently dropping it is forbidden. |

## Points and markers

`PointVisual` represents circular point samples with per-item positions, sizes, and colors. `MarkerVisual` adds a semantic marker shape, angle, fill, and stroke. A backend must not substitute points for an unsupported marker shape without an adaptation declaration.

`PixelVisual` represents screen-aligned square samples. Positions are finite `(N,2)` or `(N,3)` float arrays, colors are uniform `(4,)` or per-item `(N,4)` RGBA, and `pixel_size_px` is a finite strictly positive scalar or `(N,)` logical-pixel width. DATA-space `(N,3)` pixels require `View3D`; per-item state and backend handles are not protocol fields.

`SphereVisual` represents analytic DATA-space spheres. Positions are finite `(N,3)` float arrays, `radii` is a finite strictly positive scalar or `(N,)` array in DATA units, and colors are uniform `(4,)` or per-item `(N,4)` RGBA. A sphere scene requires `View3D`; backend handles and tessellation or impostor choices are not protocol fields.

`VectorVisual` represents independent straight vectors. Positions and vectors are matching finite `(N,2)` or `(N,3)` float arrays; every vector is nonzero. `scale` and `anchor` resolve canonical tail/head endpoints before backend lowering. Colors are uniform or per-item RGBA, widths are strictly positive logical pixels, and start/end caps use the registered six-value cap vocabulary. DATA-space `(N,3)` vectors require `View3D`.

`PrimitiveVisual` is a bounded geometry escape hatch for point lists, line lists, line strips, triangle lists, and triangle strips. It contains positions, colors, and an optional flat public vertex-index stream, but no shader, pipeline, material, depth, culling, instancing, restart, adjacency, normals, textures, or native-handle fields. Topology cardinality is validated against the effective stream after optional indexing.

### Optional diameter zoom rule

`PointVisual` and builtin `MarkerVisual` accept keyword-only `zoom_scale: ZoomScale`.
The immutable rule contains `zoom_scale` (finite exponent, default `0`),
`min_scale=.5`, `max_scale=4`, and positive finite `home_spans=(2, 2)`.
Bounds constrain the multiplier, contain identity, and satisfy `0 < min <= 1 <= max`.
At current positive spans `(cx, cy)`, magnification is the geometric mean of
`(home_x/cx, home_y/cy)`; the diameter multiplier is magnification raised to the
exponent, then clamped. Implementations evaluate in log space. No invalid span
silently falls back to identity. Marker stroke and antialias margins stay fixed.

This version supports one unlinked linear 2D DATA view with automatic aspect
or a fixed data aspect adjusted through the limits (`DATALIM`), one panel, no extra visual transform, and ordinary builtin marker shapes.
Other topologies fail before resource creation when enabled. Authored sizes
stay unchanged, including zero diameters; home spans survive scene snapshots.
A backend must expose `visual.diameter_zoom_scale.v1` or reject opt-in.
Unsupported operations fail explicitly: scene queries outside a separately accepted native identity profile, retained visual value
replacement and Matplotlib interactive display require a fresh supported path.
Datoviz retained range-only navigation changes per-draw scalars; static exports
evaluate once from the snapshot's current view. An authored home reset requires
rendering a fresh scene. Device scaling applies once after logical diameters.

### PointVisual

| Field | Type | Cardinality | Default
|---|---|---|---|
| `positions` | float32/float64 array | `(N,2)` or `(N,3)` | required
| `colors` | RGBA array or null | `(N,4)` | null when scalar encoding is present
| `sizes` | float scalar/array | scalar or `(N,)` logical-pixel diameter | `1`
| `color_encoding` | scalar encoding or null | values `(N,)` | null |

`GSP-VIS-006`: exactly one direct color source or scalar color encoding controls the point color slot. `(N,3)` positions require an accepted 3D view/coordinate combination.

An optional keyword-only `blend` field defaults to `"source_over"`. For 3D
points, `"additive"` requests RGB accumulation of the source color multiplied
by source alpha, plus the destination color. Alpha coverage follows source-over.
This describes luminous particles. Overlap can saturate the color target and
does not indicate which particle is nearer. A retained point update preserves
the blend mode. An adapter that cannot implement this choice must reject it.
Ordered 2D panels retain the source-over rule in GSP-SCENE-031.

### SphereVisual

| Field | Type | Cardinality/default
|---|---|---|
| `positions` | finite float array | `(N,3)` DATA coordinates
| `radii` | positive finite float | scalar or `(N,)` DATA-unit radius
| `colors` | RGBA | uniform `(4,)` or per-item `(N,4)`
| `coordinate_space` | coordinate-space enum | fixed `data` |
| `shading` | `SphereShading` | `legacy` (default), `unlit_rgba`, or `lambert` |

`GSP-VIS-016`: `spherevisual.v1` preserves sphere centers, DATA-unit radii, and RGBA association. Analytic per-fragment surface depth is a separate `spherevisual.analytic_surface_depth.v1` capability. A center-depth painter ordering or a view-plane projected-circle approximation must be advertised as adapted behavior and does not satisfy the analytic-depth capability.

The default `legacy` shading preserves existing v1 backend appearance and does not promise material parity. Explicit `unlit_rgba` and `lambert` require `spherevisual.shading.unlit_rgba.v1` and `spherevisual.shading.lambert.v1`, respectively. Lambert normalizes the analytic outward DATA-space normal and the world-fixed direction to the light, then computes `L = clamp(ambient + intensity * max(0, dot(n,l)), 0, 1)` and multiplies normalized protocol RGB by `L`. Alpha is unchanged; absent directional light contributes zero. This uses protocol channel arithmetic without a color-space conversion claim. See repository ADR-0038 (`adrs/ADR-0038-sphere-shading-v1.md`) for compatibility and backend limits.

### VectorVisual

| Field | Type | Cardinality/default
|---|---|---|
| `positions`, `vectors` | finite float arrays | matching `(N,2)` or `(N,3)`
| `colors` | RGBA | uniform `(4,)` or per-item `(N,4)`
| `widths_px` | positive finite float | scalar or `(N,)` logical-pixel width
| `scale` | positive finite float | scalar; default `1`
| `anchor` | `tail`, `center`, `head` | default `tail`
| `start_cap`, `end_cap` | `none`, `butt`, `round`, `triangle_in`, `triangle_out`, `square` | `butt`, `triangle_out` |

`GSP-VIS-017`: canonical endpoints are resolved from position, scaled vector, and anchor before backend lowering; adapters must not apply scale or anchor a second time. `vectorvisual.straight.v1` preserves endpoints, colors, widths, and cap association. DATA-space 3D realization requires `vectorvisual.positions3d.data.view3d.v1`; triangle-cap realization is declared separately by `vectorvisual.triangle_head.v1`.

### PrimitiveVisual

| Field | Type | Cardinality/default
|---|---|---|
| `topology` | bounded topology enum | required
| `positions` | finite float array | `(N,2)` or `(N,3)`
| `colors` | RGBA or null | uniform `(4,)` or per-vertex `(N,4)` when no encoding is present
| `indices` | non-negative integer array or null | flat public vertex indices; default null
| `coordinate_space` | `data` or `ndc` | default `data`
| `transform` | transform binding or null | default null; 2D only |
| `color_encoding` | `ScalarColorEncoding` or null | optional vertex scalars for 2D triangle lists and strips |

`GSP-VIS-018`: the effective vertex stream is the position order when `indices` is null and the exact indexed order otherwise. Indices are finite integers, non-negative, and strictly less than the position count `N`. Point lists contain at least one element. Line-list length is an even value of at least two; line strips have at least two elements; triangle-list length is a multiple of three; triangle strips have at least three elements. `primitivevisual.v1` covers the five bounded unindexed topologies and their topology-specific capability IDs. Indexed realization additionally requires `primitivevisual.indexed.v1`.

The additional `primitivevisual.scalar_color.v1` capability uses the same capability lookup as `primitivevisual.v1`. Set `colors=None` and supply a `ScalarColorEncoding` with slot `COLOR`, explicit domain `VERTEX` and exactly one finite scalar for each of the N public vertices. Direct RGBA and scalar encoding are mutually exclusive. The scene must supply exactly one matching color scale. Any colorbar linked to this primitive must use that scale and panel.

Both adapters map scalars through the canonical color scale with the encoding alpha before applying indices. Repeat the scalar at all three vertices for a flat triangle. Otherwise the renderer interpolates mapped vertex colors across the triangle (Gouraud shading). The Matplotlib adapter requires an affine transform for Gouraud shading. Backend rasterization and color interpolation can differ. This capability excludes scalar queries, 3D geometry, points and lines. Retained position changes preserve the encoding. Changing the encoding, its values or the shared scale requires a new scene.

### MarkerVisual

| Field | Type | Cardinality/default
|---|---|---|
| `positions` | float array | `(N,2)` or accepted `(N,3)`
| `shape` | marker enum or tuple | scalar or `N`; disc, square, triangle, diamond, `thin_diamond`, cross
| `fill_colors` | RGBA array or null | `(N,4)` or scalar encoding
| `sizes` | non-negative float | scalar or `(N,)` diameter
| `angle` | finite radians | scalar or `(N,)`; default `0`
| `stroke_color` | RGBA | uniform or explicitly supported per-item form
| `stroke_width` | non-negative logical pixels | default `0` |

`GSP-VIS-007`: marker angle is radians, measured according to the panel orientation contract. Marker shape substitution is adapted support and reports the requested and realized shapes.

A `thin_diamond` is a centered rhombus. Before rotation its vertical diagonal equals the item size `s` and its horizontal diagonal equals `0.6s`. Its vertices relative to the marker position are `(0, ±0.5s)` and `(±0.3s, 0)`. The marker angle rotates these vertices about the marker position.

`GSP-VIS-008`: for disc, square, diamond and thin diamond markers the stroke lies inside the marker outline. `sizes` is the outer painted extent (diameter, side or diagonal) and the stroke covers the outermost `stroke_width` pixels, measured perpendicular to the outline; a fully transparent fill leaves a hollow outline. Stroke placement for triangle and cross markers is not yet specified.

The optional `markervisual.disc.opaque_inset.v1` extension identifies renderers that preserve opaque coverage across the inner edge of a disc with an opaque fill and stroke. Positive widths include subpixel widths. A stroke reaching the radius covers the entire disc. The Datoviz adapter checks the loaded library because earlier versions accepted the same style fields but clamped thin widths and left a seam. This extension also applies to the same disc style in a legend.

## Segments and paths

`SegmentVisual` represents independent line segments. `PathVisual` represents connected path topology and subpaths. Width, cap, and join semantics are explicit; connectivity must not be guessed from NaN separators unless the contract explicitly accepts that encoding.

### SegmentVisual

| Field | Type | Cardinality/default
|---|---|---|
| `starts`, `ends` | float arrays | matching `(N,2)` or accepted `(N,3)`
| `colors` | RGBA | `(N,4)`
| `widths` | non-negative float | scalar or `(N,)` logical pixels
| `cap` | `butt`, `round`, `square` | default `butt` |

### PathVisual

| Field | Type | Cardinality/default
|---|---|---|
| `positions` | float array | `(N,2)` or accepted `(N,3)`
| `path_lengths` | positive integer tuple | sum equals `N`; each accepted subpath has at least 2 vertices
| `colors` | RGBA or null | family-defined uniform or per-subpath association; null only with `color_encoding`
| `width` | non-negative float | logical pixels
| `cap` | cap enum | default `butt`
| `join` | `miter`, `round`, `bevel` | default `miter`
| `miter_limit` | positive finite float | required for miter behavior; default contract value |
| `color_encoding` | scalar encoding or null | one value per subpath `(len(path_lengths),)`, slot `color`, domain `item`; mutually exclusive with `colors`; default null |
| `dash` | `StrokeDash` or null | one pattern for every subpath; default null (solid) |

`GSP-VIS-008`: segment independence and path connectivity are distinct semantics. Converting one to the other is an adaptation unless topology and cap/join behavior remain exactly equivalent.

`GSP-VIS-022`: `PathVisual.dash` dashes the stroke with a `StrokeDash`: `pattern` alternates on and off lengths (first on) and `offset` advances it, both in logical pixels (physical pixels are logical pixels times the device-pixel ratio). Lengths are not data units and not stroke widths: navigation, resize and width changes never change them. An odd-length pattern is repeated once and `offset` is reduced modulo the period `sum(pattern)`; the record stores the normalized values. Patterns are rejected when empty, longer than 16 entries after repetition, negative, non-finite, or with a zero period (use null for solid). At arc length `s` along a subpath, measured from its first vertex in screen space for the current view, the stroke is on when `(s + offset) mod period` lies in an on interval. Arc length is continuous across vertices and joins and restarts at the first vertex of every subpath; it never restarts at clip, view or storage boundaries, so panning does not move dashes along the stroke. `cap` applies to both ends of every dash, including subpath ends (SVG `stroke-linecap`); a zero on length paints only its caps. `join` and `miter_limit` apply where a dash spans a vertex. A subpath whose last vertex repeats its first starts and ends its pattern there, with no seam join. Dashing changes coverage, not identity or footprint: queries and picking report what they would for the solid stroke, gap pixels included, as Matplotlib's `Line2D.contains` does. Dashed paths are always stroked (path rendering reason `ineligible_dashed`). Adapters advertise `pathvisual.dash.logical_px.v1` and refuse dashes otherwise; drawing a requested dash solid is not an adaptation. The Matplotlib reference realizes it with unscaled Agg dashes and inherits one Agg deviation: Agg restarts the pattern where a stroke enters the canvas from outside, so conformance scenes keep dashed subpaths inside the canvas.

## Images

`ImageVisual` represents RGBA or scalar sampled fields with explicit origin, interpolation, coordinate placement, and optional color scale. Scalar values are normalized before canonical colormap application. Image rendering and image-texel query support are separate capabilities.

### ImageVisual

| Field | Type | Required/default
|---|---|---|
| `image` | contiguous array | required; `(H,W,4)` RGBA or `(H,W)` scalar
| `extent` | four finite values | required for DATA placement; panel-NDC default may be full panel
| `origin` | `upper` or `lower` | required; no backend default
| `interpolation` | `nearest`, `linear` or `hanning` | default `nearest`
| `color_encoding` | scalar encoding | required for non-RGBA scalar mapping beyond the fixed gray shorthand |

`GSP-VIS-009`: image row orientation is defined before view transforms. Interpolation describes sampling, not color normalization. Scalar normalization uses the color-scale contract; NaN/under/ over behavior must be explicit when supported.

`GSP-VIS-021`: `ImageInterpolation.HANNING` resamples the colour-mapped RGBA image (after scalar colour mapping) with a separable Hanning kernel w(d) = 0.5 + 0.5·cos(π·d/r) at texel centres, clamped edges and premultiplied-alpha averaging. The radius r per image axis is max(1, source texels per display pixel), so upsampling is cosine interpolation between the two nearest texels and downsampling averages the display-pixel footprint. This is Agg's `image_filter_hanning` as Matplotlib draws `interpolation="hanning"` at the `rgba` stage. Adapters advertise `imagevisual.interpolation.hanning.v1` and refuse it otherwise.

## Text

`TextVisual` contains strings, positions, logical-pixel size, anchors, rotation, color, and a generic font role. Two-dimensional DATA text requires `View2D`; two-dimensional NDC text is viewless. Three-dimensional text is DATA-only screen-facing overlay text, requires `View3D`, and does not accept a 2D visual transform. Guide labels and titles remain guides rather than ordinary text visuals.

### TextVisual

| Field | Type | Cardinality/default
|---|---|---|
| `text` | tuple of Unicode strings | `N`
| `positions` | float array | `(N,2)` or accepted `(N,3)`
| `size` | positive logical pixels | scalar or `(N,)`
| `anchor_x` | left/center/right | scalar or `N`
| `anchor_y` | baseline/top/center/bottom | scalar or `N`
| `rotation` | finite radians | scalar or `(N,)`; default `0`
| `colors` | RGBA | `(N,4)`
| `font_role` | default/sans/serif/monospace | generic role, not a font handle |
| `offset_px` | finite float logical pixels, +x right, +y up | `(N,2)` or absent (zero); 2D positions only |

`GSP-VIS-010`: anchor semantics refer to the resolved text layout box. A backend that cannot shape or measure the requested text may adapt only under an advertised font/text capability and reports the deviation. Guide text retains guide identity.

`GSP-VIS-020`: `textvisual.pixel_offset.v1` shifts each resolved 2D anchor by its display-plane logical-pixel offset before the layout-box anchor applies. The offset is not rotated with the text and does not scale with navigation, so DATA text keeps a fixed on-screen distance from its DATA point (Matplotlib `annotate(..., textcoords="offset points")`). Backends without the capability fail explicitly.

`GSP-VIS-019`: `textvisual.billboard3d.v1` preserves the projected DATA anchor, logical-pixel font size, RGBA, layout-box anchor, display-plane rotation, item order, and visual overlay order across retained camera updates. Billboard text is a logical overlay and does not imply fragment depth occlusion. `textvisual.billboard3d.depth_occlusion.v1` is registered but remains unadvertised until strict depth behavior is proven. Multiline layout, rich text, exact font files, shaping guarantees, glyph identity, atlas access, and text/glyph query are deferred.

## Meshes

`MeshVisual` uses triangle geometry with indexed or accepted unindexed topology. The bounded contract includes uniform or per-face RGBA, opaque depth, flat Lambert face-normal shading, projected face culling, and unlit Texture2D records. Vertex-normal shading, broad material graphs, arbitrary transparency, instancing, and volume rendering are outside this contract.

Mesh rendering does not imply mesh-triangle picking. Identity, geometry, barycentric, depth, and facing query payloads are separately capability-gated.

### MeshVisual geometry and color

| Field | Type | Required/default
|---|---|---|
| `positions` | finite float `(N,2)` or `(N,3)` | required
| `faces` | integer `(M,3)` | required for indexed topology; indices in `[0,N)`
| `color` | RGBA `(4,)`, `(M,4)`, or accepted `(N,4)` | required unless material supplies the slot
| `color_mode` | uniform/face/vertex | inferred only when cardinality is unambiguous
| `depth_mode` | auto/disabled/enabled | bounded by view/material capability
| `face_culling` | none/back/front | default none
| `shading` | unlit_rgba/flat_lambert/texture2d_unlit | default unlit_rgba |

### Flat Lambert fields

| Field | Type | Rule
|---|---|---|
| `normal_mode` | none/face/vertex | bounded strict contract accepts face normals only
| `normals` | finite float `(M,3)` | normalized or normalized by the specified deterministic rule
| `normal_generation` | none/face_flat | generated face normals use declared winding
| directional light | direction, color, intensity | finite, typed View3D lighting state |

### Texture2D unlit fields

| Field | Type | Rule
|---|---|---|
| `texture2d_id` | Texture2D resource ID | required
| `uv_mode` | vertex | fixed bounded mode
| `uvs` | finite float `(N,2)` | one UV per mesh vertex
| `texture_filter` | nearest/linear | visual-owned; default nearest; one value controls min and mag
| base color | uniform RGBA | multiplicative color under the accepted equation |

`GSP-VIS-011`: mesh topology is triangles. Degenerate triangles, projected clipping, depth, culling, and transparency support are capability-scoped; successful rasterization is not proof of strict semantics.

`GSP-VIS-012`: flat Lambert uses deterministic face normals and accepted light/color arithmetic. Smooth/Phong shading is outside GSP 0.2. Texture protocol validation is independent from renderer material support.

`GSP-VIS-013`: strict opaque 3D depth requires per-fragment ordering for the advertised view and mesh combination. CPU average-face sorting is adapted reference behavior, not strict GPU depth.

`GSP-VIS-014`: face culling is evaluated from projected NDC winding under the accepted front-face convention. Query picking excludes culled and projected-degenerate contributions under the same snapshot.

## Color scales

A `ColorScale` identifies a canonical colormap and finite normalization domain. Linear normalization maps `(value-vmin)/(vmax-vmin)` before clamping or explicit under/over policy. `vmin < vmax`.

`GSP-VIS-015`: named colormap identity is protocol vocabulary, not a backend registry lookup. Displayed RGBA, normalized scalar, and source scalar query payloads remain separately requested and capability-gated.

### Additive scalar color resource revision

`ListedPalette(rgba8, label=None)` owns 1–65,536 straight RGBA8 rows. Lookup selects
`min(N-1, floor(N * clamp(u, 0, 1)))`; there is no interpolation between rows. The label is
descriptive: immutable content identity and equality include shape and all bytes. Mapping cache
keys also include normalization and extreme colors. Arrays cannot be mutated through retained
caller memory or by re-enabling NumPy writes.

`LinearNormalize` retains `clip=True` as its default and accepts only a boolean clip flag.
With `clip=False`, out-of-range values select `ExtremeColors.under/over`; absent colors use the
first/last palette rows. Exact endpoints remain ordinary rows. Raw range classification is
preserved when clipped. Apply scalar-encoding alpha once after row/special selection. Finite-only
mapping rejects nonfinite inputs and unrepresentable binary64 coordinates explicitly.

`ColorScale.to_dict/from_dict` is a strict standalone JSON codec: `gsp.color-scale@0.1` retains
legacy defaults and fields, while `@0.2` requires `gsp.color-plan@0.2`. New fields must never be
silently dropped by an old reader. `requires_color_plan` identifies scales needing this capability
before adapter allocation. `ScalarColorQueryV2` uses `gsp.scalar-color-query@0.2` with palette-sized
index bounds and no invented ordinary index for a special color; it records semantic RGBA and a
scene revision. Existing named, clipped linear scenes and query payload `@0.1` stay compatible.

`BoundaryNormalize(edges, indices, clip=False, extend=NEITHER)` owns finite increasing edges and
one resolved palette index per ordinary half-open bin. Equality at an interior edge selects the
upper bin; equality at the final edge selects over. Clipped under values use the first bin index;
at/above the final edge clipped values use the final palette row, even when a one-bin ordinary
region uses the middle row. Normalizer extension regions reserve palette capacity independently
of guide end geometry. Clipping and normalizer extensions are incompatible. Indexed queries have
no continuous raw/clipped coordinate.

`ContourBands` is a separate scene resource with original edges, representatives and typed optional
end representatives. Triangle encodings reference it by ID and one ordinal per emitted triangle;
all three vertices must repeat the original representative, and indexed vertices cannot alias two
bands. Empty intervals remain present. Guide bodies explicitly select continuous, bins, or a shared
bands resource. A contour guide can span different bounds from its scale. Guide spacing and axis
transform are independent of scalar normalization; inversion applies once after canonical fractions.
`guide_plan` supplies immutable flat colors/cell fractions, deterministic ticks and labels; source
address inspection preserves point/path ordinals, (row, column) texels and original flat triangles.
It performs no pointer picking or synthetic interpolation inside a contour face.

Scalar encodings and linked scalar images may append owned boolean `valid` arrays and uint8
`invalid_reasons` of exactly the scalar shape. Reason codes are valid=0, masked=1, nonfinite=2,
nonpositive=3 and must agree with the mask. Stored scalar payloads remain finite; nonfinite source
provenance uses a finite inert payload and an absent query source. Explicit masks retain a finite
source value and resolve bad before clipping. Mapping and source-address inspection apply the bad
color's alpha exactly once. Flat contour triangles require consistent validity across all vertices.

`GuideEnds` specifies side, triangle/rectangle shape, positive low/high body fractions and a retained
length policy: fixed, auto_uniform, auto_data or auto_guide. This separates source automatic end
length conventions from effective guide-axis transforms. In particular log contour axes can draw
proportional logarithmic bodies with data-proportional auto ends. Band ends map their original
representatives through the shared scale; clipped normalizers ignore custom extremes when their
source would select endpoint rows. `anchor_fraction` positions the shortened total guide. The
shared guide hit helper inspects physical body fractions, applies inversion once and returns
`gsp.colorbar-query@0.2` with semantic provenance and revision; extension hits have no invented
body coordinate. Adapter picking additionally checks the actual extension triangle's lateral area.

`LogNormalize(vmin, vmax, clip=False)` uses binary64 log10 coordinates with strictly positive,
noncollapsed transformed limits. Positive out-of-domain values retain source-comparison range
classification. Unclipped nonpositive values are bad with a nonpositive reason; clipped nonpositive
values select the first row with under classification and an absent raw logarithmic coordinate.
Explicit masks precede either policy. Exact endpoints snap to zero/one. A source LogNorm can round
an adjacent out-of-range value to an endpoint; authored GSP retains its declared under/over color.
A source importer must diagnose that source color/precision mismatch explicitly.

Continuous palette cell edges are inverse-normalized k/N coordinates mapped through the independent
guide function. `auto_ticks=False` distinguishes an explicitly empty major tick set from automatic
selection. Explicit major and minor label markup is per label, defaults plain and uses the existing
restricted mathtext capability; dollar characters never infer markup. Minor tick values/labels and
style are explicit and use the same body-coordinate function as majors. Core plans preserve all
requested items; adapters must advertise and enforce their own labeled/unlabeled tick limits before
allocation. Legacy guide JSON omits new fields and keeps its original style defaults.

Expanded flat triangle encodings can retain owned `source_cell_ids`, one nonnegative integer per
triangle. An explicit source-address query returns the original cell as item ID and the emitted
triangle as face index, including paired triangles sharing one cell. New metadata forces scalar
query revision 2 even when the linked palette/normalizer uses legacy defaults.

`gsp.color_updates.prepare_color_scene_update` validates complete immutable color replacement and
returns affected scale/visual/guide identities, semantic scene fingerprints and a revision. It
supports palette-size/domain changes, validity/labels added or removed, and 2D flat contour geometry
replacement. It preserves unrelated scene fields and visual identity/order. A no-op keeps its old
revision. The backend must allocate a candidate, recheck `validate_color_scene_update` immediately
before publication, swap once and own rollback/teardown; this core descriptor publishes nothing.
Legacy point/frame APIs refuse new color-plan metadata and retain their original bounded contract.

`required_color_capabilities` and `validate_color_capabilities` audit rendering requirements and
explicit backend palette/tick limits. Rendering support does not imply query/update support.
`guide_query_result` separately requires GUIDES scope, PANEL logical coordinates and FRONTMOST
policy, checks measured body rectangles plus triangular/rectangular end containment, and follows
reverse guide paint order. The adapter validates snapshot freshness before calling it. It returns
explicit hit/miss/unsupported/invalid status with `gsp.colorbar-query@0.2`; the query capability is
`query.colorbar.color_plan.v1`. Color scene replacement is `scene.update.color_plan.v1`.

Both in-process adapters expose `session.inspect_scalar_color(visual_id, index=..., scene_id=...)`
for a source address. Use a row and column for a scalar image or an item ordinal for a path,
point or flat triangle. A guide may use an independent band resource for a continuous image,
including explicit linear guide boundaries on a logarithmic image. Only contour geometry carries
the corresponding band ordinals. Measured guide queries use top-left panel-local logical pixels.
Reuse the returned layout ID to require the same measured geometry and scene revision.

For adapter-resolved offscreen scenes, `session.update_color_scene(scene, expected_revision=n)`
draws a complete candidate and rechecks the proposal before swapping. Use the returned revision
for the next replacement. A stale revision or failed draw leaves the old scene available.
Consumed layouts, figure layers and native live views require their own layout or frame lifecycle.
Datoviz accepts up to 16 labeled readings including major ticks, 256 additional unlabeled minor
ticks and labels shorter than 128 UTF-8 bytes. Exceeding these bounds fails before native allocation.

## Related chapters

- [Views, transforms, and layout](views-layout.md): coordinate spaces (`DATA`, `NDC`, logical pixels), `GSP-VIEW-001`/`GSP-VIEW-002`, and affine transforms used by `coordinate_space` and `transform`.
- [Coordinate transforms and projected views](xform.md): the optional `VIEW2D_PROJECTED` view kind, the `POLAR` registry entry, and `VisualAttachment.interpolation`.
