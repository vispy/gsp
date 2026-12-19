# Views, transforms, and layout

On a linear x axis spanning 0 to 10, a marker at 2.5 lands a quarter of the way across the plot. Its normalized device coordinate (NDC) is −0.5. What happens when you pan the view, change the margins or resize the window?

For the exact mapping and layout rules, see the [implementer reference](#implementer-reference). See also [visual fields](visuals.md) and [projected views](xform.md).

## Understanding the model

### Three coordinate spaces

Each visual declares which of two spaces its coordinates are in:

- **`DATA`**: values interpreted by the attached `View2D` or `View3D`.
- **`NDC`**: plot normalized device coordinates, with x and y in `[-1,+1]`.

A third space, **logical pixels**, measures resolved panel and layout lengths from a top-left screen origin.

Every conversion is computed from records: the visual's declared space, its transforms, its view and the resolved layout. None of it comes from backend convention. An implementation must never decide that an array is NDC because its values fall inside `[-1,+1]`, or that it is DATA because of its rank (`GSP-VIEW-001`).

Drawing uses the forward mapping and queries use the inverse mapping. Both come from the same accepted snapshot (`GSP-VIEW-002`). A query result must report whether the inverse mapping is exact, unavailable or ambiguous.

<span id="mapping-a-range-to-ndc"></span>
<span id="composing-affine-transforms"></span>

### Following a point to the screen

A 2D point passes through these steps:

1. Source coordinates.
2. The listed affine transforms, applied in order.
3. The `View2D` ranges, which map to NDC.
4. The panel's `plot_rect_px`, in logical pixels.
5. Framebuffer pixels, through the device scale.

Each step is a record, so changing any step produces a new snapshot.

#### Step 2: affine transforms, in listed order

Matrices act on homogeneous column vectors `[x, y, 1]`. A transform list is written from the source toward the view, so a list `T1, T2` produces `p' = T2·T1·p`.

For example, let T1 scale by 2 and T2 translate by (1,0). The point (1,1) goes to (2,2) and then to (3,2). If you reverse the list, the point ends at (4,2) instead. Order matters, and GSP never infers it. Every matrix must be invertible so that queries can map pixels back to source coordinates.

#### Step 3: view range to NDC

An x range `(x0,x1)` maps linearly onto `[-1,+1]`:

`ndc_x = -1 + 2*(x-x0)/(x1-x0)`

| Range | x | `ndc_x` |
|---|---|---|
| `(0,10)` | 2.5 | -0.5 |
| `(10,0)` | 2.5 | +0.5 |

A reversed range gives a negative denominator, which flips the axis. No special case is needed.

#### Step 4: NDC to the plot rectangle

NDC fills the plot rectangle. In the current implementation's helpers, `x_px = plot.x + (ndc_x+1)/2 * plot.width`. With a top-left pixel origin, y is flipped: `y_px = plot.y + (1-ndc_y)/2 * plot.height`. As a result, NDC +1 is the top edge of the plot.

### Clipping is not mapping

Each attachment chooses how its pixels are clipped: to the plot, the panel or the whole render target. For example, a marker near the plot edge with `panel` scope may spill into the axis lane. Picking, queries and navigation still measure that marker against the plot rectangle. Clip scope affects raster output only.

### Navigation is a versioned edit

Pan, zoom-about, set-view and reset are semantic actions. Each one names the view revision it applies to.

Suppose two clients both hold revision 7:

1. The first client pans, and the server returns revision 8.
2. The second client also pans, but it still cites revision 7. Its action is rejected and the view is unchanged.
3. The second client must fetch revision 8 and try again.

Mouse and touch handling only produces these actions. It never defines their result.

### Cameras and projection snapshots

A 3D camera is a plain value made of eye, target and up. It is not a live controller object. The camera and a projection, orthographic or perspective, together define a projection snapshot.

The snapshot ID changes whenever any of these change: the camera, the projection, the relevant layout or the coordinate mapping. Query rays and mesh picks carry this ID, so a result computed against an old camera can always be detected.

## Resolved layout

Layout decides where each panel and its plot sit on the render target. The interactive diagram below splits a target between two panels. Drag the width slider to an odd value and see how the shared edge is computed.

<div class="gsp-layout-demo" data-layout-demo>
<div class="gsp-demo-controls"><label>Logical target width <output data-width-label>801 px</output><input data-width type="range" min="200" max="1200" value="801" step="1"></label><label>Shared normalized edge <output data-split-label>0.500</output><input data-split type="range" min="100" max="900" value="500" step="1"></label></div>
<div class="gsp-demo-presets"><button type="button" data-preset="800">800 px</button><button type="button" data-preset="801">801 px</button><button type="button" data-preset="802">802 px</button><label><input type="checkbox" data-guides> Show illustrative guide reserves</label></div>
<svg data-canvas viewBox="0 0 801 400" role="img" aria-label="Two panels share the quantized edge x equals 401 in an 801 by 400 logical target"><rect data-left x="0" y="0" width="401" height="400" class="demo-panel-left"/><rect data-right x="401" y="0" width="400" height="400" class="demo-panel-right"/><rect data-plot-left x="24" y="24" width="353" height="352" class="demo-plot" visibility="hidden"/><rect data-plot-right x="425" y="24" width="352" height="352" class="demo-plot" visibility="hidden"/><path data-edge d="M401 0V400" class="demo-shared-edge"/><text data-left-label x="200.5" y="212" text-anchor="middle" class="demo-width-label" font-size="30">401 px</text><text data-right-label x="601" y="212" text-anchor="middle" class="demo-width-label" font-size="30">400 px</text></svg>
<div class="gsp-demo-result" aria-live="polite" aria-atomic="true"><strong data-result>Shared edge x = 401</strong><code data-formula>Q(0.500, 801) = floor(400.500 + 0.5) = 401</code><span data-extents>Left: (0, 0, 401, 400) · Right: (401, 0, 400, 400)</span></div>
<p class="gsp-demo-note">The target height is 400 logical pixels. Both panels use the same quantized edge. Guide reserves are illustrative, not calculated from measured guide content. Without JavaScript, the diagram shows the 801 px example.</p>
</div>

### Panels, plots and guides: a worked layout

#### Splitting the target into panels

Take an 801×400 logical target split halfway into two panels:

| Panel | `left` | `top` | `width` | `height` |
|---|---|---|---|---|
| left | 0 | 0 | 0.5 | 1 |
| right | 0.5 | 0 | 0.5 | 1 |

GSP quantizes each normalized edge with `Q(u,N) = min(N, max(0, floor(u*N + 0.5)))`:

- `Q(0,801) = 0`, `Q(0.5,801) = floor(400.5+0.5) = 401`, `Q(1,801) = 801`.
- `Q(0,400) = 0`, `Q(1,400) = 400`.

The left panel is therefore `(0, 0, 401, 400)` and the right panel is `(401, 0, 400, 400)`. Both panels compute their shared vertical edge, x = 401, from the same value with the same function. They meet exactly, with no gap column and no overlapping column, even though 801 is odd. The left panel gets width 401 and the right panel gets width 400. Adapters never round edges themselves.

#### What sits inside a panel

The split above covers allocation only. It does not reserve any room for axes, ticks or titles. Each panel has three nested parts:

| Part | Record | Role |
|---|---|---|
| Panel allocation | normalized `allocation_rect`, resolved to `panel_rect_px` | The panel's whole share of the target. |
| Plot rectangle | `plot_rect_px`, contained in the panel | The inner data viewport. All data mapping, rendering, queries, rays, picking and navigation use it. |
| Guides | guide boxes | Axis, tick-label, axis-label, title, legend, colorbar and grid boxes. They describe guide geometry. When strict layout behavior is advertised, grid lines are clipped to the plot rectangle. |

In the current core resolver, a panel resolved from explicit intent starts with `plot_rect_px` equal to `panel_rect_px`. Guide reserves are added only when guides are resolved.

### Aligning plots across panels

Per-panel guide reserves can leave neighbouring plots misaligned. For example, one panel may have longer y tick labels than its neighbour. An aligned grid fixes this by grouping panels into rows and columns. An adapter that supports grids sizes each shared guide band from the measured guides. Then:

- Plots in the same row share their top and bottom edges.
- Plots in the same column share their left and right edges.

Optional settings tune the grid:

- **Weights** make tracks unequal.
- **Gaps** space out the guide bands.
- **Minimum outer margins** keep plots at least a script-chosen distance from the target edges.

A separate, optional plot background fills the plot area, like a Matplotlib axes face.

### One snapshot for every consumer

The resolved layout snapshot records the concrete rectangles of every panel, plot and guide, together with the device scale and DPI. Rendering, hit testing, guide drawing and screen queries all read this one snapshot instead of recomputing layout.

Sizing policies separate pixel-exact output from physical intent expressed in reference pixels. For example, an 800×400 logical target at device scale 2 gives a 1600×800 framebuffer, and the backend reports all of these values.

## Implementer reference

This reference states the rules that the worked examples above illustrate. The field tables are normative. Each rule ID (`GSP-VIEW-…`) appears next to the rule it names.

### Coordinate spaces

A visual declares which space its coordinates use. The associated view and transform records define every conversion between spaces. Backend convention never does.

| Space | Meaning |
|---|---|
| `DATA` | Values interpreted by the attached `View2D` or `View3D`. |
| `NDC` | Plot normalized device coordinates after data/view mapping; x and y use `[-1,+1]`. |
| logical pixels | Resolved panel/layout lengths with top-left screen origin where a screen coordinate is required. |

| Rule | Requirement |
|---|---|
| `GSP-VIEW-001` | A record declares its coordinate space. No implementation may guess DATA versus NDC from numeric range, array rank, or backend defaults. |
| `GSP-VIEW-002` | DATA→NDC mapping and the inverse mapping used by queries come from the same accepted view/transform snapshot. Conversion to screen or logical pixels uses the matching resolved layout and device-scale metadata. |

### Affine transforms

An accepted 2D transform is finite and invertible. Inline and named transforms mean the same thing, and transforms are applied in a deterministic order. Query results must report whether inverse mapping is exact, unavailable, or ambiguous.

#### AffineTransform2D

| Field | Type | Required/default |
|---|---|---|
| `id` | identifier | named resource only |
| `matrix` | finite float `(3,3)` | required; the last row must be a valid homogeneous row |
| `placement` | where it is applied: client, server, or backend | negotiated; does not change the result |

Matrices act on homogeneous column vectors. The composition order is listed explicitly, from source coordinates toward the view. Singular matrices are invalid, because the core transform model requires every matrix to have an inverse (`GSP-VIEW-003`). An inline matrix and a referenced matrix with equal values produce the same forward and inverse mappings.

### 2D views <span id="view2d"></span>

`View2D` defines finite x and y ranges whose two endpoints differ. Reversed ranges are valid and reverse the corresponding mapping. Navigation uses the semantic pan, zoom-about, set-view, and reset actions. Input-device adapters may translate pointer events into those actions, but they do not define the navigation result.

<span id="view2d_1"></span>

#### View2D record

| Field | Type | Required/default |
|---|---|---|
| `id` | identifier | required |
| `panel_id` | panel identifier | required |
| `x_range`, `y_range` | two finite unequal numbers | default `(-1,+1)`; order preserved |
| `aspect_policy` | auto | `auto` fills the plot rectangle. Choose `equal` to enforce the ratio set by `data_aspect`. |
| `plot_background_rgba` | straight RGBA in [0, 1] or none | default none; see `GSP-VIEW-013` |

For an x range `(x0,x1)`, `ndc_x = -1 + 2*(x-x0)/(x1-x0)`. The y mapping is analogous. Reversed ranges need no special case as long as the sign of the denominator is preserved.

#### Clip scope

Clipping is not a view property. Each `VisualAttachment` owns a `clip_scope`:

| `clip_scope` | Raster output is clipped to |
|---|---|
| `plot` | the plot rectangle; the default and canonical serialized value |
| `panel` | the panel rectangle |
| `render_target` | the whole render target |

The scope changes raster clipping only. DATA transforms, queries, rays, picking, and navigation always use the resolved plot rectangle. An unsupported scope is rejected before rendering.

#### View2D navigation

A navigation action names the view, its base revision, its parameters and, where applicable, the expected snapshot. If the action is accepted, the response contains the new view and revision. If the base revision is stale, the action is rejected and nothing changes (`GSP-VIEW-004`).

| Action | Parameters |
|---|---|
| pan | finite data or normalized delta under the action schema |
| zoom-about | positive finite scale and anchor |
| set-view | complete valid ranges |
| reset | accepted initial view identity/revision |

### 3D views <span id="view3d"></span>

`View3D` associates a camera with an orthographic or perspective projection. Camera basis vectors and ranges must be finite and must not be degenerate. The navigation actions are orbit, pan, zoom, camera replacement, projection replacement, and reset. Each action states explicitly which snapshot it was computed against, so stale actions can be detected.

Exact opaque depth ordering is guaranteed only for the mesh and view combinations that an adapter declares as supported. Partially clipped triangles, arbitrary transparency, and backend-native camera behavior are not covered by that guarantee unless they are declared.

#### Camera3D

| Field | Type | Validation |
|---|---|---|
| `eye` | finite vec3 | distinct from target |
| `target` | finite vec3 | defines forward direction with eye |
| `up` | finite vec3 | non-zero and not collinear with forward |

The canonical basis is derived deterministically from eye, target, and up. Camera records are plain values, not mutable native controllers (`GSP-VIEW-005`). Backend-native interaction must either emit canonical actions and state, or be explicitly marked as non-canonical behavior that is used only for review.

#### Projections

| Projection | Fields | Validation |
|---|---|---|
| orthographic | x/y bounds, near/far | finite non-degenerate bounds; ordered near/far |
| perspective | vertical FOV degrees, near/far | `0 < fov < 180`; positive ordered clipping range |

A view's projection snapshot ID changes whenever the camera, the projection, the relevant layout, or the coordinate mapping changes. Query rays and mesh picks name the snapshot they use (`GSP-VIEW-006`).

#### View3D navigation

The canonical actions are orbit, pan, center-dolly zoom, set-camera, set-projection, and reset.

- **Orbit** keeps the accepted target and camera distance unless the action explicitly changes them.
- **Center dolly** moves the eye along the eye-target line. Target, up, FOV, and clipping range stay the same.

Non-blocking or native controllers do not change how actions replay. A canonical action gives a deterministic result from its inputs, within the documented floating-point tolerance (`GSP-VIEW-007`).

### Layout <span id="layout-reference"></span>

#### Explicit panel layout intent

`Scene.panel_layout` is required. Two variants exist:

| Variant | Status |
|---|---|
| `ExplicitPanelLayoutV1` (`layout.panel.explicit_rects.v1`) | Set each panel rectangle explicitly. |
| `PlotTrackLayoutV1` | Optional grid layout (`layout.panel.plot_tracks.v1`). Check for `layout.plot_tracks.v1` before using it. See [Python layout records](#implementation-evidence-and-open-questions). |

In the explicit variant, each placement contains a `panel_id` and an `allocation_rect` with finite normalized `left`, `top`, `width`, and `height`. Coordinates start at the logical target's top-left corner and increase rightward and downward. Placements must satisfy these rules:

- Width and height are positive.
- All edges lie in `[0,1]`.
- Interiors do not overlap.
- Touching edges and gaps are allowed.
- Placement order has no compositing meaning.

GSP resolves normalized edges centrally with `Q(u,N) = min(N, max(0, floor(u*N + 0.5)))`. Use a whole number of logical pixels for the extent `N` in the Python resolver. The four quantized edges define the panel rectangle in logical pixels. A zero-area result fails. Adapters do not round or expand edges themselves.

| Worked check (801×400, halves) | left edge | right edge | width |
|---|---|---|---|
| left panel | `Q(0,801)=0` | `Q(0.5,801)=401` | 401 |
| right panel | `Q(0.5,801)=401` | `Q(1,801)=801` | 400 |

#### Aligned panel grids

`ExplicitPanelLayoutV1.aligned_grids` optionally groups placed panels into alignment grids (`GSP-VIEW-011`).

| `AlignedPanelGridV1` field | Meaning |
|---|---|
| `rows`, `cols` | Track counts. |
| `cells` | `PanelGridCell` origin (`row`, `col`) and span per panel. |
| `region` | Normalized target area that the grid divides. |
| `row_weights`, `col_weights` | Positive weights; empty means equal. |
| `row_gap_px`, `col_gap_px` | Non-negative gaps, in canvas logical px. |
| `min_plot_margins` | Optional `GridPlotMargins` (`GSP-VIEW-012`). |

Every grid panel has a placement. A panel belongs to at most one grid, and cells do not overlap.

**Adapters that support alignment.** An adapter that declares the extension `layout.aligned_reserves.v1` (`LAYOUT_ALIGNED_RESERVES_CAPABILITY`) sizes the guide band at every row and column boundary from the panels' measured guide content. As a result:

- Plots in one row share their top and bottom edges.
- Plots in one column share their left and right edges.
- Weighted tracks get plot extents proportional to their weights.

Gaps separate neighbouring guide bands. With a gap of zero, plots touch where no guide sits between them. A plot box with a fixed aspect shrinks inside its aligned cell, and the shrink is reported.

**Adapters without alignment.** The placements remain the per-panel allocation. A host that sends a grid to such an adapter drops the grid explicitly and refuses anything that depends on it, such as touching panels. An adapter asked to realize a grid it cannot realize refuses with `GSP_LAYOUT_ALIGNED_GRID_UNSUPPORTED`.

**Datoviz.** The Datoviz adapter declares the extension when the runtime exposes the native aligned-reserve API. It needs a Datoviz build that places aligned Y labels outside the tick-label column. The API probe cannot tell such builds apart, so producers pin such a wheel.

**Minimum outer margins.** `AlignedPanelGridV1.min_plot_margins` optionally carries script-set outer margins as `GridPlotMargins` (`left`, `right`, `top`, `bottom`) (`GSP-VIEW-012`):

- Each value is a fraction in [0, 1) of the render-target width or height, and opposite margins sum to less than 1.
- Each value is a lower bound on the distance from that render-target edge to the grid's outer plot edge. An aligning adapter may move a plot edge further in when its guide bands need the room, but never further out.
- A value of zero sets no bound.
- Producers set a margin only when the source chose it explicitly (for example Matplotlib `subplots_adjust`). They do not set default margins, because the adapter's own outer padding replaces them.

#### Plot background

`View2D.plot_background_rgba` (straight RGBA in [0, 1], default none) fills the view's plot area, like a Matplotlib axes face (`GSP-VIEW-013`). It is painted below the grid and every attached visual. The scene background (`GSP-SCENE-033`) does not replace it. None leaves the plot area unfilled.

| `LayoutCapability.view2d_plot_background` | Meaning |
|---|---|
| `rgba` | Any alpha. |
| `opaque` | Alpha 1 only. |
| `unsupported` | No plot face. |

An adapter refuses any face it cannot paint.

#### ResolvedLayoutSnapshot

The resolved layout records concrete logical-pixel rectangles for every panel, plot region, and guide. Device scale and output DPI are explicit metadata.

| Field | Type | Meaning |
|---|---|---|
| `id` | identifier | Snapshot identity. |
| `canvas_logical_size` | positive width/height | Reference layout space. |
| `device_scale` | positive finite x/y scale | Logical→framebuffer conversion. |
| `output_dpi` | positive finite value or null | Output metadata where meaningful. |
| `panels` | tuple of `ResolvedPanelLayout` | Exactly one entry per resolved panel. |

Each `ResolvedPanelLayout` contains `panel_id`, a positive `panel_rect_px`, a positive `plot_rect_px` contained in it, an optional view identity, transforms, guide boxes, layers, and diagnostics. There is no canonical single top-level panel or plot rectangle.

Logical rectangles use `(x, y, width, height)` with positive extent and an explicit pixel-origin enum. Rendering, hit testing, guide geometry, and screen-coordinate queries all use the same snapshot identity instead of recomputing layout independently (`GSP-VIEW-008`). When an adapter declares exact (strict) layout behavior, grid lines are clipped to the plot rectangle.

#### Sizing policies and the data domain

| Rule | Requirement |
|---|---|
| `GSP-VIEW-009` | Canvas sizing policies distinguish pixel-exact output from physical intent expressed in reference pixels. A backend reports the resolved logical, framebuffer, device-scale, and DPI values. It does not silently reinterpret one policy as another. |
| `GSP-VIEW-010` | DATA transforms, rendering, queries, rays, picking, and navigation use `plot_rect_px`. The outer allocation and guide lanes do not redefine the data domain. |

For guides to count as exact (strict), grid lines must be clipped to the plot rectangle and ticks must be placed explicitly and deterministically. Backend-native automatic ticks are reported as adapted unless they reproduce the accepted GSP tick values and labels exactly.

<span id="implementation-evidence-and-open-questions"></span>

#### Python layout records

The Python API in `gsp.protocol.layout` uses the following names and constraints. The tables above define the protocol records.

- **Choosing a layout.** Use `resolve_panel_layout_intent` for `ExplicitPanelLayoutV1`. Passing a `PlotTrackLayoutV1` here raises `TypeError`. The scene validates a plot-track layout separately.
- **Snapshot field names.** The code uses `snapshot_id` and a `render_target` (`RenderTarget`: `logical_width_px`, `logical_height_px`, scalar `device_scale`, `dpi`, `pixel_origin`, `query_coordinate_space`). This chapter uses `id`, `canvas_logical_size`, x/y `device_scale`, and `output_dpi`. The [protocol record](#resolvedlayoutsnapshot) can describe separate horizontal and vertical scales. The Python record can represent them only when both values are equal. Do not silently average unequal scales.
- **Integral targets.** Supply whole numbers for logical width and height when calling the Python layout resolver.

**Further behavior in the code**

- **Pixel origin.** `PixelOrigin` is `top-left` or `bottom-left`. Framebuffer size is `round(logical * device_scale)`.
- **Rectangle extents.** `LogicalPixelRect` accepts zero extent in general. Panel and plot rectangles are validated as positive, contained, and inside the target.
- **Per-panel extras.** `ResolvedPanelLayout` also carries `data_to_screen_transform` (6 or 9 finite values, applied after `x_scale`/`y_scale` per `GSP-SCENE-029`), typed guide-box tuples, `grid_clip_rect_px`, and `z_layers`.
- **Query routing.** Logical coordinates are classified as `outside-panel`, `panel-guide-lane`, or `data-plot`.
- **Resolve outcomes.** Results are `resolved`, `adapted`, `unsupported`, or `failed`. Every result other than `resolved` carries diagnostics (for example `grid_clip_not_enforced` or `layout_snapshot_not_used`).

## Related chapters

- [Visual semantics](visuals.md): common visual fields, including `coordinate_space` (`data` or `ndc`) and `transform`.
- [Coordinate transforms and projected views](xform.md): `VIEW2D_PROJECTED`, `View2D.projection`, and the three-step projected mapping in `GSP-VIEW-022`.
- [Mixed coordinates](mixed-coordinates.md): DATA/plot-fraction mappings projected into a resolved `plot_rect_px`.
