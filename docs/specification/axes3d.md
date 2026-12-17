# 3D data box and axes guide

This chapter covers the two optional records that ARCH-3D-1 stage 3D-5 adds for 3D views. The first is `DataBox3D`, which is set on a `View3D` through `View3D.data_box`. The second is `Axes3DGuide`, which is listed in `Scene.axes3d_guides`. A scene that uses neither one is unchanged.

Think of the data box as a normalising container. Each DATA coordinate maps into the box with `world_i = (x_i - lo_i) / (hi_i - lo_i) * box_aspect_i`. Here `limits` sets the data range on each axis and `box_aspect` (default `(1, 1, 1)`) sets the box's proportions. When a box is present, the camera, the orthographic bounds, the near/far planes and the navigation deltas use box-world units. Visual positions, guide limits and tick values stay in DATA units. For the 2D equivalents, see [twin domains and axis sides](axes2.md) and [polar axis guides](polar-guides.md).

ARCH-3D-1 stage 3D-5. Two records are added to the scene model, each optional:

- `DataBox3D` on a `View3D`;
- `Axes3DGuide` in `Scene.axes3d_guides`.

Neither changes a scene that does not use it.

## Data box

`GSP-VIEW-020`: `View3D.data_box` (a `DataBox3D`, default none) maps the view's DATA coordinates into a box: `world_i = (x_i - lo_i) / (hi_i - lo_i) * box_aspect_i`.

The record holds:

- `limits`: three float64 `(lo, hi)` pairs in x, y, z order;
- `box_aspect`: three positive float64 values, default `(1, 1, 1)`.

Limits must be finite with `lo < hi`, and reversed limits are refused. An overflowing span or scale is refused with `view3d_data_box_invalid`.

With a data box, the following are in box-world units:

- the camera, the orthographic bounds and the near/far planes;
- navigation deltas (orbit, pan and zoom act on the box-world camera).

The following stay in DATA units:

- visual positions;
- guide limits and tick values;
- query results.

`project_view3d_data_point` and `unproject_view3d_plot_ndc_point` apply the box. `View3DProjectionSnapshot` identity includes the box only when one is set, so existing snapshot ids are unchanged.

Adapters advertise `view3d.data_box.v1` and refuse a data-box scene without it (`view3d_data_box_not_supported`). They never draw it as an unboxed scene.

Precision rules for adapters that store positions as float32:

- They must not lose a large-offset box silently. When `max(|lo|, |hi|) / (hi - lo)` exceeds `1e3` on an axis (`data_box3d_float32_offset_ratio`), the adapter subtracts a per-axis offset from float64 positions and from the box limits on the CPU before upload.
- Tick labels are then given in unshifted DATA units.
- Float32 producer positions on such an axis are refused (`view3d_data_box_precision_insufficient`), because the original values are already lost.
- Producer arrays are never mutated.

`DataBox3D.to_dict` and `from_dict` give a strict JSON form (`gsp.data_box3d.v1`) whose floats round-trip exactly.

## Axes guide

`GSP-SCENE-050`: An `Axes3DGuide` describes the box panes, grids, axis lines, ticks and labels of one `View3D`. ADR-0046 records the implemented guide and the ARCH-3D-1 data-box addition.

| Field | Rule |
|---|---|
| `id` | Unique among scene entities. |
| `view_id` | Names a `View3D` (`axes3d_requires_view3d`). At most one guide per view (`axes3d_duplicate_for_view`). |
| `limits` | Three finite float64 `(lo, hi)` pairs with `lo < hi` (`axes3d_limits_invalid`), in DATA units. They equal `view.data_box.limits` exactly when the view has a box (`axes3d_limits_mismatch`). |
| `vertical_axis` | `z` only (`axes3d_vertical_axis_unsupported`). |
| `axes` | Three `Axis3DSpec` in x, y, z order: `label_text`, `tick_spec`, `axis_visible`, `grid_visible`, `pane_visible` and `pane_color` (RGBA or none). |
| `style` | `Axes3DGuideStyle` logical-pixel hints (tick length and width, tick and axis label sizes and padding, grid width, grid and axis line colours). None means the backend default. Invalid values are refused with `axes3d_style_invalid`. |
| `query_policy` | `non-queryable` only (`axes3d_query_unsupported`). |

`tick_spec` takes:

- `auto-linear-nice-v0`, whose target count is the view-dependent `tick_target` of the rule (the spec's `target_count` is not used);
- `explicit` values and labels.

Other tick kinds and minor ticks are refused (`axes3d_tick_spec_invalid`).

Malformed records are refused with `axes3d_record_invalid`. `Axes3DGuide.to_dict` and `from_dict` give a strict JSON form (`gsp.axes3d_guide.v1`) that refuses unknown keys and mistyped values, and whose floats round-trip exactly.

Adapters advertise `guide.axes3d.v1` and refuse a guide scene without it (`axes3d_not_supported`), never with a silent omission. `negotiate_axes3d_capabilities` lists the missing capabilities of a scene.

`view3d.depth_order.v1` is advertised only by a backend that realizes the ARCH-3D-1 pass order:

- panes and grids before data, without depth;
- data depth-tested;
- axis lines, ticks and labels after all data.

Translucent data under that capability:

- A `MeshVisual` in DATA space on a `View3D`, with `unlit_rgba` shading, depth testing on and any face or vertex alpha below one, keeps its RGBA colours, positions, faces and ids.
- Datoviz draws it with native weighted blended order-independent transparency. Translucent fragments are hidden by nearer opaque data and do not write depth.
- Where translucent surfaces overlap, the colour is a weighted average and does not depend on attachment order. It can differ from a back-to-front painter sort such as Matplotlib's, so the session reports the adaptation `view3d.depth_order.v1: translucent_weighted_blended`.
- Without the capability, translucent View3D meshes are refused before any native resource with `mesh3d_alpha_not_strict`. Lit, textured, NDC and depth-disabled translucent meshes are still refused, as are translucent lines and markers.

## Rendering

`GSP-SCENE-051`: Guides are drawn by the backend, never as adapter-projected 2D geometry. The draw order is:

1. Panes: one opaque quad per visible pane on the far face of its axis, before data, without depth. A translucent `pane_color` is pre-blended with the background and reported as `axes3d_adapted`.
2. Grids: before data.
3. Data: normal depth testing. The guide does not clip or transform data.
4. Axis lines, ticks and text: on the tick edge, after data.

Picking is unchanged, and the guide is not queryable.

Datoviz realizes the guide with the native data box and `DvzAxes3D` (native 3D-1 to 3D-3 contract with the repair amendments). The native guide tracks the live camera, viewport and device scale, and the adapter sends no camera-dependent geometry.

Paint order: native SOURCE paint order is refused with 3D axes, and GSP 3D panels use the phased order.

## Rule

`GSP-SCENE-052`: View-dependent values come from the rule `axes3d_far_panes_v1` (`gsp.protocol.axes3d_rule`). The values are:

- `far_side` and `tick_edge`;
- `outward_px` and `edge_length_px`;
- `label_rotation_deg`, folded into (-75, 105];
- `tick_target = clamp(floor(len / 45), 2, 6)`;
- `labels_hidden` for an edge shorter than 40 px.

The rule is a port of the ADR reference file (sha256 `d3b95b49…5060ce`). It adopts the native perspective eye-slab amendment by default: a perspective eye outside the slab `lo <= x_i <= hi` selects the face away from the eye. Forward depth decides inside the slab and in orthographic projection, with ties going to `lo` within a relative `1e-9`.

The prototype's logged views and every centred-target view are unchanged by the amendment.

A box corner at or behind the eye plane fails the selection in either projection (`axes3d_box_behind_camera`), as in the reference code and the native rule. `resolve_view3d_axes3d_selection` runs the rule through a view's data box.

## Related chapters

- [Twin domains, axis sides and secondary axes](axes2.md): optional axis additions for Cartesian `View2D` panels.
- [Polar axis guides](polar-guides.md): the guide record for polar projected 2D views.
- [Coordinate transforms](xform.md): projected views and their coordinate mappings.
