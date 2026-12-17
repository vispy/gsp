# Views, transforms, and layout

This chapter defines how the coordinates declared by visuals are interpreted and converted. It names three spaces. `DATA` values are interpreted by the attached `View2D` or `View3D`. `NDC` is plot normalized device coordinates, with x and y in `[-1,+1]`. Logical pixels are resolved panel and layout lengths with a top-left screen origin. The chapter also covers accepted affine transforms and layout.

The core rule is that conversion comes from records, not from backend convention. Under `GSP-VIEW-001`, a record declares its space, and no implementation may guess DATA versus NDC from numeric range, array rank or backend defaults. Under `GSP-VIEW-002`, DATA→NDC mapping and the inverse query mapping use the same accepted view/transform snapshot. [Visual semantics](visuals.md) defines the visual fields that refer to these spaces. [Coordinate transforms and projected views](xform.md) extends this model with an optional projected view kind.

## Coordinate spaces

Visuals declare whether coordinates are data values or plot-normalized device coordinates. Conversion between spaces is defined by the associated view and transform records, not by backend convention.

| Space | Meaning
|---|---|
| `DATA` | Values interpreted by the attached `View2D` or `View3D`.
| `NDC` | Plot normalized device coordinates after data/view mapping; x and y use `[-1,+1]`.
| logical pixels | Resolved panel/layout lengths with top-left screen origin where a screen coordinate is required. |

`GSP-VIEW-001`: a record declares its coordinate space. No implementation may guess DATA versus NDC from numeric range, array rank, or backend defaults.

`GSP-VIEW-002`: DATA→NDC and inverse query mapping use the same accepted view/transform snapshot. Screen/logical-pixel conversion uses the corresponding resolved layout and device-scale metadata.

## Affine transforms

The accepted 2D transform is finite and invertible. Inline and named transforms have equivalent semantics. Transform order is deterministic, and query results must report whether inverse mapping is exact, unavailable, or ambiguous.

### AffineTransform2D

| Field | Type | Required/default
|---|---|---|
| `id` | identifier | named resource only
| `matrix` | finite float `(3,3)` | required; homogeneous last row valid
| `placement` | client/server/backend policy | negotiated; semantics unchanged |

Matrices act on homogeneous column vectors. Composition order is explicitly listed from source coordinates toward the view. `GSP-VIEW-003`: singular matrices are invalid in the core invertible contract. Inline and referenced matrices with equal values produce equal forward/inverse semantics.

## View2D

`View2D` defines finite non-degenerate x and y ranges. Reversed ranges are valid and reverse the corresponding mapping. Navigation is expressed through semantic pan, zoom-about, set-view, and reset actions. Input-device adapters may translate pointer events into those actions but do not define the navigation result.

### View2D

| Field | Type | Required/default
|---|---|---|
| `id` | identifier | required
| `panel_id` | panel identifier | required
| `x_range`, `y_range` | two finite unequal numbers | default `(-1,+1)`; order preserved
| `aspect_policy` | auto | fixed bounded core policy |

For x range `(x0,x1)`, `ndc_x = -1 + 2*(x-x0)/(x1-x0)`; y is analogous. Reversed ranges require no special case beyond preserving denominator sign.

Clipping is not a view property. Each `VisualAttachment` owns a `clip_scope`: `plot`, `panel`, or `render_target`. The default and canonical serialized value is `plot`. Scope changes raster clipping only; DATA transforms, queries, rays, picking, and navigation always use the resolved plot rectangle. Unsupported scopes reject before rendering.

`GSP-VIEW-004`: navigation actions name the view, base revision, parameters, and expected snapshot where applicable. An accepted action returns the new view and revision. Stale base revision rejects without mutation.

| Action | Parameters
|---|---|
| pan | finite data or normalized delta under the action schema
| zoom-about | positive finite scale and anchor
| set-view | complete valid ranges
| reset | accepted initial view identity/revision |

## View3D

`View3D` associates a camera with an orthographic or perspective projection. Camera basis vectors and ranges must pass degeneracy and finite-value checks. Navigation actions include orbit, pan, zoom, camera replacement, projection replacement, and reset with explicit snapshot freshness.

Strict opaque depth applies only to advertised supported mesh and view combinations. Partially clipped triangles, arbitrary transparency, and backend-native camera behavior are not implicitly strict.

### Camera3D

| Field | Type | Validation
|---|---|---|
| `eye` | finite vec3 | distinct from target
| `target` | finite vec3 | defines forward direction with eye
| `up` | finite vec3 | non-zero and not collinear with forward |

The canonical basis is derived deterministically from eye, target, and up. `GSP-VIEW-005`: camera records are values, not mutable native controllers. Backend-native interaction must either emit canonical actions/state or remain explicitly non-canonical review behavior.

### Projections

| Projection | Fields | Validation
|---|---|---|
| orthographic | x/y bounds, near/far | finite non-degenerate bounds; ordered near/far
| perspective | vertical FOV degrees, near/far | `0 < fov < 180`; positive ordered clipping range |

`GSP-VIEW-006`: a view projection snapshot ID changes when camera, projection, relevant layout, or coordinate mapping changes. Query rays and mesh picking name the snapshot they use.

### View3D navigation

Orbit, pan, center-dolly zoom, set-camera, set-projection, and reset are canonical actions. Orbit preserves the accepted target and camera distance unless its action explicitly changes them. Center dolly moves eye along the eye-target line while preserving target, up, FOV, and clipping range.

`GSP-VIEW-007`: non-blocking/native controllers do not redefine replay semantics. Canonical actions are deterministic from their inputs within documented floating-point tolerance.

## Resolved layout

### Explicit panel layout intent

`Scene.panel_layout` is required and currently accepts only the closed `layout.panel.explicit_rects.v1` variant. Each placement contains a `panel_id` and an `allocation_rect` with finite normalized `left`, `top`, `width`, and `height`. Coordinates originate at the logical target's top-left and increase rightward and downward. Width and height are positive, all edges lie in `[0,1]`, interiors do not overlap, touching edges and gaps are allowed, and placement order has no compositing meaning.

Normalized edges resolve centrally in GSP with `Q(u,N) = min(N, max(0, floor(u*N + 0.5)))`. The four quantized edges define the logical-pixel panel rectangle. Zero-area results fail; adapters do not independently round or expand them.

Resolved layout records concrete logical-pixel rectangles for every panel, plot region, and guide. The same snapshot identity must be used by rendering and layout-aware queries. Device scale and output DPI are explicit metadata. Grid lines are clipped to the plot rectangle when strict layout behavior is advertised.

`GSP-VIEW-011`: `ExplicitPanelLayoutV1.aligned_grids` optionally groups placed panels into alignment grids (`AlignedPanelGridV1`: `rows`, `cols`, `cells` of `PanelGridCell` origin and span, a normalized `region`, positive `row_weights`/`col_weights` (empty means equal) and non-negative `row_gap_px`/`col_gap_px` in canvas logical px). Every grid panel has a placement, a panel belongs to at most one grid and cells do not overlap. An adapter that advertises the extension `layout.aligned_reserves.v1` (`LAYOUT_ALIGNED_RESERVES_CAPABILITY`) resolves the guide bands of every row and column boundary from the panels' measured guide content, so plots in one row share their top and bottom edges, plots in one column share their left and right edges, and weighted tracks get plot extents proportional to their weights; the gaps separate neighbouring guide bands (zero lets plots touch where no guide sits between them). A fixed plot-box aspect shrinks its box inside the aligned cell and is reported. The placements stay the per-panel allocation for adapters without the extension; hosts that send a grid to such an adapter drop it explicitly (and refuse what depends on it, such as touching panels), and an adapter asked to realize a grid it cannot refuses with `GSP_LAYOUT_ALIGNED_GRID_UNSUPPORTED`. The Datoviz adapter advertises the extension when the runtime exposes the native aligned-reserve API; it needs a Datoviz build that places aligned Y labels outside the tick-label column (31710821 or later), which the API probe cannot distinguish, so producers pin such a wheel.

`GSP-VIEW-012`: `AlignedPanelGridV1.min_plot_margins` optionally carries script-set outer margins as `GridPlotMargins` (`left`, `right`, `top`, `bottom`, each a fraction in [0, 1) of the render-target width or height; opposite margins sum below 1). Each value is a lower bound for the distance from that render-target edge to the grid's outer plot edge: an aligning adapter may move a plot edge further in when its guide bands need the room, never further out, and zero sets no bound. Producers set it only for margins the source chose explicitly (for example Matplotlib `subplots_adjust`), not for default margins, which the adapter's own outer padding replaces.

`GSP-VIEW-013`: `View2D.plot_background_rgba` (straight RGBA in [0, 1], default none) fills the view's plot area, like a Matplotlib axes face. It is painted below the grid and every attached visual, and the scene background (`GSP-SCENE-033`) does not replace it. None leaves the plot area unfilled. Adapters advertise `LayoutCapability.view2d_plot_background` as `rgba` (any alpha), `opaque` (alpha 1 only) or `unsupported`, and refuse a face they cannot paint.

### ResolvedLayoutSnapshot

| Field | Type | Meaning
|---|---|---|
| `id` | identifier | Snapshot identity.
| `canvas_logical_size` | positive width/height | Reference layout space.
| `device_scale` | positive finite x/y scale | Logical→framebuffer conversion.
| `output_dpi` | positive finite value or null | Output metadata where meaningful.
| `panels` | tuple of `ResolvedPanelLayout` | Exactly one entry per resolved panel. |

Each `ResolvedPanelLayout` contains `panel_id`, positive `panel_rect_px`, positive contained `plot_rect_px`, optional view identity, transforms, guide boxes, layers, and diagnostics. There is no canonical singular top-level panel or plot rectangle.

Logical rectangles use `(x, y, width, height)` with positive extent and an explicit pixel-origin enum. `GSP-VIEW-008`: render, hit testing, guide geometry, and screen-coordinate queries use the same snapshot rather than independently recomputed layout.

`GSP-VIEW-009`: canvas sizing policies distinguish pixel-exact output from reference-pixel physical intent. A backend reports resolved logical, framebuffer, device-scale, and DPI values; it does not silently reinterpret one policy as another.

`GSP-VIEW-010`: DATA transforms, rendering, queries, rays, picking, and navigation use `plot_rect_px`; outer allocation and guide lanes do not redefine the data domain. Strict guides require plot-rectangle grid clipping and deterministic explicit tick placement. Backend-native auto ticks are adapted unless they realize the accepted GSP tick values and labels exactly.

## Related chapters

- [Visual semantics](visuals.md): common visual fields, including `coordinate_space` (`data` or `ndc`) and `transform`.
- [Coordinate transforms and projected views](xform.md): `VIEW2D_PROJECTED`, `View2D.projection`, and the three-step projected mapping in `GSP-VIEW-022`.
