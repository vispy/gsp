# Polar axis guides

This chapter defines `PolarAxisGuide`, the single optional scene record added by ARCH-POLAR-1 stage P6 (ADR-0045). It decorates polar `VIEW2D_PROJECTED` views. The projection itself is specified in [coordinate transforms](xform.md), and this page covers only the guide drawn over it. A projected view without a guide draws no spine, labels or grid, so existing scenes render as before.

The guide has two families of ticks. Angle ticks (`theta_ticks`) are in radians of the angle range and draw rays when `theta_grid_visible` is true. Radius ticks (`r_ticks`) are in radius units and draw rings when `r_grid_visible` is true. The radius labels sit along one ray, at angle `rlabel_position_rad`, which defaults to 22.5 degrees. `Scene.polar_axis_guides` holds at most one guide per polar projected view. Cartesian guides are covered in [twin domains and axis sides](axes2.md).

ARCH-POLAR-1 stage P6 (ADR-0045). This page adds one optional scene record, `PolarAxisGuide`, for polar projected views ([coordinate transforms](xform.md)). A scene without one renders as before: a projected view without a guide draws no spine, labels or grid.

## Record

`GSP-SCENE-059`: `Scene.polar_axis_guides` lists at most one `PolarAxisGuide` per polar `VIEW2D_PROJECTED` view.

| Field | Default | Meaning |
|---|---|---|
| `id`, `view_id` | | Guide id; the polar projected view it decorates. |
| `theta_ticks` | `TickSpec()` | Angle ticks, in radians of the angle range. |
| `r_ticks` | `TickSpec()` | Radius ticks, in radius units. |
| `rlabel_position_rad` | 22.5 degrees | Angle of the ray that carries the radius labels (full circle). |
| `theta_grid_visible` | `True` | Rays at the angle ticks. |
| `r_grid_visible` | `True` | Rings at the radius ticks. |
| `style` | `AxisGuideStyle()` | Restricted style, below. |

**Angle ticks.**

- `auto-linear-nice-v0` is Matplotlib's `ThetaLocator`: every 45 degrees from the angle minimum on a full circle, and the 2D nice-step generator in degrees on a sector. Labels are thinned until they fit (every other tick on a full circle, fewer nice steps on a sector).
- `explicit` takes values in radians, with optional labels. Values outside the angle range are not drawn, and on a full circle a value one turn after the minimum is drawn once.
- `none` draws no angle label and no ray.

Labels are formatted in degrees with Matplotlib's `ThetaFormatter` (`max(-int(log10(span) - 1.5), 0)` decimals, no `-0°`).

**Radius ticks.** They are resolved over the drawn radius, from the inner radius to the spine.

- `auto-linear-nice-v0` on a linear radius, `auto-log-v1` on a log radius, and `auto-symlog-v1` on a symlog radius. Any other pairing is refused with `GSP_POLAR_GUIDE_TICKS_INVALID`.
- `explicit` values must be accepted by the radius scale.
- `none` draws no radius label and no ring.

A full circle without a hole drops the ticks at or below `r_origin`, so there is no label at the pole (Matplotlib's `RadialLocator`). Minor ticks and tick marks are not part of v1, because Matplotlib draws no polar tick marks. Target counts are `None` or 2 to 64, and explicit ticks are at most 64.

**Style.** Only these `AxisGuideStyle` fields are accepted:

- `tick_label_font_size_px`, `tick_label_padding_px` (gap between the spine and the angle labels, and between the start edge and sector radius labels);
- `grid_width_px`, `grid_rgba`, `grid_dash` (a GPU dash in logical pixels);
- `spine_width_px` (0 hides the spine), `spine_rgba`.

Any other non-default field is refused with `GSP_POLAR_GUIDE_STYLE_UNSUPPORTED`.

**JSON.** `to_dict` / `from_dict` use schema `gsp.polar_axis_guide.v1`. Every key is required, unknown keys are refused, and floats round-trip exactly.

## Drawing rules

These rules apply to both the reference solver and the native guide.

- **Spine.** On a full circle, the outer circle at the spine radius, plus an inner circle when the drawn region has a hole (`r_origin` below the radius minimum). On a sector, the closed outline: both edges, the outer arc, and the inner arc with a hole. It is drawn above the data with DATA interpolation.
- **Grid.** Rays at the angle ticks from the inner radius to the spine, and rings at the radius ticks over the angle range. Both use DATA interpolation and are drawn below the data.
- **Angle labels.** Outside the spine on the outward normal. The label box touches the point at the spine radius plus the padding and half the spine width.
- **Radius labels.** On a full circle, the box's bottom-left corner sits at the label's DATA point on the radius-label ray (Matplotlib's alignment). On a sector, the labels sit outside the start edge (the minimum angle when counter-clockwise, the maximum when clockwise) on that edge's outward normal.
- **Reserves.** The labels are measured with the drawing font and reserve bands on the four sides of the plot box. The plot box keeps equal aspect over the tight projected box (the native fit, not Matplotlib's square sector padding). The solver lays out at most six times. It stops when the bands agree within half a logical pixel, and keeps the larger band after three passes. `resolve_polar_guide_layout(view, guide, available, measure, metrics)` is the float64 reference.
- **Panel title.** A panel title keeps its gap above the guide's top band (the labels and spine above the plot box), not above the plot box. Matplotlib's `PolarAxes` also keeps its title above the top angle label.

Ticks, positions and labels stay in DATA units. Producer arrays and records are never modified.

## Validation and capabilities

| Code | Meaning |
|---|---|
| `GSP_POLAR_GUIDE_VIEW` | The guide's view is missing or is not a polar projected view. |
| `GSP_POLAR_GUIDE_DUPLICATE` | A second guide targets the same view. |
| `GSP_POLAR_GUIDE_RECORD_INVALID` | Malformed record or JSON (types, keys, schema, ids). |
| `GSP_POLAR_GUIDE_TICKS_INVALID` | Tick kind, count, values or labels not accepted. |
| `GSP_POLAR_GUIDE_STYLE_UNSUPPORTED` | A style field without polar meaning. |
| `GSP_POLAR_GUIDE_UNSUPPORTED` | The adapter lacks `guide.polar.v1` (refused before drawing). |
| `GSP_POLAR_GUIDE_TEXT_ESTIMATED` | After a frame, the runtime estimated label sizes without the drawing font. |
| `GSP_POLAR_QUERY_UNSUPPORTED` | A query on a projected view reached a family the adapter cannot hit-test there. |

Adapters list `guide.polar.v1` in `LayoutCapability.view2d_projected_guides`. `negotiate_polar_guide_capabilities` refuses a scene with a guide by name when the id is missing. The view still needs `transform.polar.v1` (see [coordinate transforms](xform.md)).

Cartesian `AxisGuide`s, twin domains, secondary axes and 3D stay refused on projected views (`GSP_VIEW2D_PROJECTED_GUIDE`).

## Queries

Guides are non-queryable. A query on a projected view hits items on the drawn geometry, and reports in `data_coordinate` the exact float64 `(theta, r)` of the queried pixel (SHARED_FOUNDATIONS F2). The transform payload carries inverse status `EXACT`. The item's own source position stays in `visual_coordinate`. A pixel outside the drawn region (beyond the spine, in the hole or outside the sector) misses.

## Matplotlib reference

The reference adapter advertises `guide.polar.v1` with `transform.polar.v1`. A scene with a `PolarAxisGuide` is refused with `GSP_POLAR_GUIDE_UNSUPPORTED` when the capability is missing.

- **Layout.** The guide is drawn from the core layout reference, not from Matplotlib's `PolarAxes`.
  - The measured-label reserve is solved on the guide-fitted axes box, before the fixed-aspect fit. The box keeps the native tight sector fit, not Matplotlib's square sector padding.
  - Ticks, labels and lines are then laid out on the final plot box.
  - The panel titles are then raised by the labels' top overflow, so the title pad starts at the top label.
- **Drawing.** Rays and rings are DATA-interpolated lines through the projection in original `(theta, r)` units.
  - The grid is drawn below the data (z-order -10) and the spine above it (999).
  - Labels are centred where the native rules put them.
  - Grid dashes use the shared GSP dash conversion with butt caps.
- **Defaults.** Matplotlib's polar defaults: 10 pt labels, a 3.5 pt pad, a 0.8 pt black spine and a 0.8 pt `#b0b0b0` solid grid. No tick marks are drawn.
- **Without a guide.** A projected view draws no decorations.
- **Lifecycle.** Every render rebuilds the guide from the scene. Removing the record removes the decorations, and changed settings take effect on the next render.
- **Queries.**
  - Points and markers are hit on their drawn Matplotlib paths at the projected display offsets, including the stroke.
  - The read-out inverts the drawn plot box in float logical pixels, not the rounded layout-snapshot rectangle.
  - DATA images are hit through the inverse and report the texel under the read-out.
  - Only the `DATA` scope is answered. `GUIDES`, `ALL_RENDERED`, extension payloads, and panels with other families or non-DATA images are refused with `GSP_POLAR_QUERY_UNSUPPORTED`, which names the visuals.

## Datoviz lowering

The Datoviz adapter maps a `PolarAxisGuide` onto the panel-owned native polar axes (`DvzPolarAxes`). Native code draws the geometry, measures the labels and keeps the tight sector fit with its reserve bands. GSP substitutes no CPU guide.

- **Axes.** `dvz_panel_polar_axes` is called after the projection is set, then `dvz_polar_axes_set_visible(true)`. Without a guide the polar axes are never created.
- **Ticks.** Each dimension is set separately (`DVZ_DIM_X` for the angle, `DVZ_DIM_Y` for the radius).
  - Automatic ticks use the native generators through a `DvzAxisTickPolicy`, with `target_count`, `log_numticks` and the themed `min_pixel_spacing`.
  - `explicit` ticks use `dvz_polar_axes_set_ticks` in original units (radians for the angle), with their labels.
  - `none` is an empty explicit set.
- **Grids and style.**
  - `dvz_polar_axes_set_grid` controls the rays and rings.
  - `dvz_polar_axes_set_style` maps each dimension's style: label size, gap and colour, grid width and colour, and the shared GPU grid dash with butt caps. The spine is set on the angle style, and a zero spine width hides it. Tick marks stay hidden.
  - The defaults are the Matplotlib polar values, in theme points.
- **Radius labels and navigation.** `dvz_polar_axes_set_rlabel_angle` places the radius labels. `dvz_polar_axes_set_navigation(0)` sets no navigation, because projected views are static in v1.
- **Lifecycle.**
  - If the guide is removed from a panel whose polar axes exist, they are hidden and native code keeps their settings.
  - Changed settings are reapplied on the same axes.
  - Clearing the projection hides them natively.
- **After a frame.** `dvz_polar_axes_state` is read. An estimated label size raises `GSP_POLAR_GUIDE_TEXT_ESTIMATED`, and an undrawn guide raises `GSP_POLAR_GUIDE_UNSUPPORTED`. Neither fails the frame.
- **Queries.**
  - The native item query hits the drawn geometry, in panel pixels, with identity payloads.
  - `data_coordinate` is `dvz_panel_position_to_data`, the float64 inverse of the affine fit, the projection and the scales. Its status is `EXACT`.
  - DATA requests are converted to panel pixels through the native transform.
  - A read-out outside the drawn region misses.
  - The native query reports only the frontmost item, so the `ALL` hit policy is refused with `GSP_POLAR_QUERY_UNSUPPORTED`, as are payloads other than identity and coordinate.
- **Capability.** `guide.polar.v1` is advertised only with a qualified `transform.polar.v1`, a matching polar axes ABI and a passing behaviour check.
  - The ABI check covers the symbols and constants, and the record sizes `DvzPolarAxesState` 48 bytes, `DvzAxisTickPolicy` 168 and `DvzAxisTicks` 32.
  - `DvzAxisStyle` is versioned by `struct_size`: native code accepts earlier sizes, and later runtimes append fields (416 bytes, then 512 with the ARCH-AXES-2 label colours and minor grid). GSP starts from the native default record, so it needs at least 416 bytes with every field it writes inside them.
  - The behaviour check runs on a CPU-only native scene. A Cartesian panel must get no polar axes. A polar panel must accept every guide setting, including hiding and reapplying it, and must read its own pixels back to `(theta, r)` within 1e-9.

  The audited `d0d136fdc` pin advertises neither capability, so polar guide scenes are refused by name there.

## Related chapters

- [Coordinate transforms](xform.md): the polar projection that this guide decorates.
- [Twin domains, axis sides and secondary axes](axes2.md): guides and secondary ranges for Cartesian 2D views.
- [3D data box and axes guide](axes3d.md): the axes guide for `View3D`.
