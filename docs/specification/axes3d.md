# 3D data box and axes guide

Suppose a 3D scatter has x values near one million, y values between 0 and 1, and z values in seconds, and you want a cube-shaped plot whose ticks and labels stay readable while the user orbits it. Two optional records on a `View3D` cover this:

- `DataBox3D`, set through `View3D.data_box`, normalises DATA coordinates into a box with chosen proportions.
- `Axes3DGuide`, listed in `Scene.axes3d_guides`, draws the box's panes, grids, axis lines, ticks and labels.

A scene that uses neither one is unchanged. Statements about Datoviz describe how that backend implements this specification; they are not extra requirements on other adapters. For the 2D equivalents, see [twin domains and axis sides](axes2.md) and [polar axis guides](polar-guides.md).

## Data box

### Mapping and fields (`GSP-VIEW-020`)

`View3D.data_box` (a `DataBox3D`, default none) maps each DATA coordinate into the box with `world_i = (x_i - lo_i) / (hi_i - lo_i) * box_aspect_i`. `limits` sets the data range on each axis; `box_aspect` sets the box's proportions.

| Field | Type | Default | Constraint |
|---|---|---|---|
| `limits` | Three float64 `(lo, hi)` pairs in x, y, z order | none | Finite, with `lo < hi`; reversed limits are refused. |
| `box_aspect` | Three float64 values | `(1, 1, 1)` | Positive. |

An overflowing span or scale is refused with `view3d_data_box_invalid`.

### Which units apply where

When a box is present, some quantities are measured in box-world units and others stay in DATA units:

| Box-world units | DATA units |
|---|---|
| The camera, the orthographic bounds and the near/far planes | Visual positions |
| Navigation deltas (orbit, pan and zoom act on the box-world camera) | Guide limits and tick values |
| | Query results |

`project_view3d_data_point` and `unproject_view3d_plot_ndc_point` apply the box. `View3DProjectionSnapshot` identity includes the box only when one is set, so snapshot ids of scenes without a box do not change.

### Adapter support

Adapters advertise `view3d.data_box.v1`. An adapter without it refuses a data-box scene with `view3d_data_box_not_supported`; it never draws the scene as if it had no box.

### Float32 precision

Adapters that store positions as float32 must not silently lose precision on a box far from the origin:

- When `max(|lo|, |hi|) / (hi - lo)` exceeds `1e3` on an axis (`data_box3d_float32_offset_ratio`), the adapter subtracts a per-axis offset from the float64 positions and from the box limits on the CPU before upload.
- Tick labels are still given in unshifted DATA units.
- Float32 producer positions on such an axis are refused with `view3d_data_box_precision_insufficient`, because the original values are already lost.
- Producer arrays are never mutated.

### Serialization

`DataBox3D.to_dict` and `from_dict` give a validated JSON form (`gsp.data_box3d.v1`) whose floats round-trip exactly.

## Axes guide

### Guide record (`GSP-SCENE-050`)

An `Axes3DGuide` describes the box panes, grids, axis lines, ticks and labels of one `View3D`.

| Field | Rule |
|---|---|
| `id` | Unique among scene entities. |
| `view_id` | Names a `View3D` (`axes3d_requires_view3d`). At most one guide per view (`axes3d_duplicate_for_view`). |
| `limits` | Three finite float64 `(lo, hi)` pairs with `lo < hi` (`axes3d_limits_invalid`), in DATA units. They equal `view.data_box.limits` exactly when the view has a box (`axes3d_limits_mismatch`). |
| `vertical_axis` | `z` only (`axes3d_vertical_axis_unsupported`). |
| `axes` | Three `Axis3DSpec` in x, y, z order: `label_text`, `tick_spec`, `axis_visible`, `grid_visible`, `pane_visible` and `pane_color` (RGBA or none). |
| `style` | `Axes3DGuideStyle` logical-pixel hints (tick length and width, tick and axis label sizes and padding, grid width, grid and axis line colours). None means the backend default. Invalid values are refused with `axes3d_style_invalid`. |
| `query_policy` | `non-queryable` only (`axes3d_query_unsupported`). |

### Tick specifications

| `tick_spec` kind | Behaviour |
|---|---|
| `auto-linear-nice-v0` | The target count is the view-dependent `tick_target` from the [selection rule](#rule); the spec's `target_count` is not used. |
| `explicit` | Uses the given values and labels. |

Other tick kinds and minor ticks are refused with `axes3d_tick_spec_invalid`.

### Validation and serialization

Malformed records are refused with `axes3d_record_invalid`. `Axes3DGuide.to_dict` and `from_dict` give a JSON form (`gsp.axes3d_guide.v1`) that refuses unknown keys and mistyped values, and whose floats round-trip exactly.

<span id="guide-capabilities-and-depth-order"></span>

### Capabilities and draw passes

Adapters advertise `guide.axes3d.v1`. An adapter without it refuses a guide scene with `axes3d_not_supported`; it never omits the guide silently. `negotiate_axes3d_capabilities` lists the capabilities a scene needs that the adapter lacks.

A backend advertises `view3d.depth_order.v1` only if it draws in this order:

1. Panes and grids, before data and without depth.
2. Data, depth-tested.
3. Axis lines, ticks and labels, after all data.

#### Translucent meshes

With `view3d.depth_order.v1`, a `MeshVisual` that meets all of these conditions is accepted unchanged (its RGBA colours, positions, faces and ids are kept):

- in DATA space on a `View3D`;
- `unlit_rgba` shading;
- depth testing on;
- any face or vertex alpha below one.

Datoviz draws such meshes with native weighted blended order-independent transparency. Translucent fragments are hidden by nearer opaque data and do not write depth. Where translucent surfaces overlap, the colour is a weighted average that does not depend on attachment order. It can differ from a back-to-front painter sort such as Matplotlib's, so the session reports the adaptation `view3d.depth_order.v1: translucent_weighted_blended`.

Without the capability, translucent View3D meshes are refused before any native resource is created, with `mesh3d_alpha_not_strict`. Even with it, lit, textured, NDC and depth-disabled translucent meshes are refused, as are translucent lines and markers.

## Rendering

### Draw order (`GSP-SCENE-051`)

The backend draws the guide itself; adapters never project it into 2D geometry. The draw order is:

1. Panes: one opaque quad per visible pane on the far face of its axis, before data, without depth. A translucent `pane_color` is pre-blended with the background and reported as `axes3d_adapted`.
2. Grids: before data.
3. Data: normal depth testing. The guide does not clip or transform data.
4. Axis lines, ticks and text: on the tick edge, after data.

Picking is unchanged, and the guide is not queryable.

### Datoviz

Datoviz implements the guide with its native data box and `DvzAxes3D`. The native guide tracks the live camera, viewport and device scale, so the adapter sends no camera-dependent geometry. Native SOURCE paint order is refused with 3D axes; GSP 3D panels use the pass order above.

<span id="view-dependent-selection-rule"></span>

<span id="rule"></span>

## Choosing faces, edges and tick counts

### Selection rule (`GSP-SCENE-052`)

As the camera moves, the guide recomputes which faces carry panes and which edges carry ticks and labels. These values come from the rule `axes3d_far_panes_v1` (`gsp.protocol.axes3d_rule`):

| Value | Meaning or formula |
|---|---|
| `far_side`, `tick_edge` | Selected far face and tick-carrying edge. |
| `outward_px`, `edge_length_px` | Screen-space measurements of the edge. |
| `label_rotation_deg` | Folded into (-75, 105]. |
| `tick_target` | `tick_target = clamp(floor(len / 45), 2, 6)` |
| `labels_hidden` | Set for an edge shorter than 40 px. |

### Face selection

For a perspective camera, apply the following test near the eye plane.

- In perspective, an eye outside the slab `lo <= x_i <= hi` selects the face away from the eye.
- Inside the slab, and in orthographic projection, forward depth decides, with ties going to `lo` within a relative `1e-9`.

The amendment does not change the prototype's logged views or any view with a centred target.

A box corner at or behind the eye plane makes selection fail in either projection (`axes3d_box_behind_camera`), as in the reference code and the native rule. `resolve_view3d_axes3d_selection` runs the rule through a view's data box.

## Related chapters

- [Twin domains, axis sides and secondary axes](axes2.md): optional axis additions for Cartesian `View2D` panels.
- [Polar axis guides](polar-guides.md): the guide record for polar projected 2D views.
- [Coordinate transforms](xform.md): projected views and their coordinate mappings.
