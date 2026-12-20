# Polar axis guides

Say you have a polar plot of wind direction against speed. You want degree labels around the rim, a ring at each speed tick, and the speed labels on a ray at 22.5 degrees. In GSP you get all of this by adding one `PolarAxisGuide` to the scene. This chapter defines that record, how it is drawn and validated, and how each adapter renders it.

A guide decorates a polar `VIEW2D_PROJECTED` view. It draws the spine (the outline of the drawn region), the grid and the tick labels. The projection itself is specified in [coordinate transforms](xform.md). This page covers only what is drawn on top of it.

The guide is optional. A projected view without a guide draws no spine, labels or grid, so scenes written before guides existed still render the same way. Cartesian guides are covered in [twin domains and axis sides](axes2.md).

## Record

`Scene.polar_axis_guides` lists at most one `PolarAxisGuide` per polar `VIEW2D_PROJECTED` view. (`GSP-SCENE-059`)

| Field | Default | Meaning |
|---|---|---|
| `id`, `view_id` | | Guide id; the polar projected view it decorates. |
| `theta_ticks` | `TickSpec()` | Angle ticks, in radians of the angle range. |
| `r_ticks` | `TickSpec()` | Radius ticks, in radius units. |
| `rlabel_position_rad` | 22.5 degrees | Angle of the ray that carries the radius labels (full circle). |
| `theta_grid_visible` | `True` | Rays at the angle ticks. |
| `r_grid_visible` | `True` | Rings at the radius ticks. |
| `style` | `AxisGuideStyle()` | Restricted style, see [guide style](#guide-style). |

The guide has two tick families. Angle ticks draw rays from the centre outwards, and radius ticks draw concentric rings. Each grid can be turned off on its own while its labels stay visible.

<span id="angle-ticks"></span><span id="radius-ticks"></span>

### Choosing ticks

Angle ticks are resolved over the angle range. Radius ticks are resolved over the drawn radius, from the inner radius out to the spine.

| Kind | `theta_ticks` (angle) | `r_ticks` (radius) |
|---|---|---|
| Automatic | `auto-linear-nice-v0` follows the same full-circle spacing as Matplotlib’s `ThetaLocator`: every 45 degrees from the angle minimum on a full circle, and the 2D nice-step generator in degrees on a sector. | Must match the radius scale: `auto-linear-nice-v0` on a linear radius, `auto-log-v1` on a log radius, `auto-symlog-v1` on a symlog radius. Any other pairing is refused with `GSP_POLAR_GUIDE_TICKS_INVALID`. |
| `explicit` | Values in radians, with optional labels. Values outside the angle range are not drawn. On a full circle, a value one turn after the minimum is drawn once. | Values must be accepted by the radius scale. |
| `none` | No angle label and no ray. | No radius label and no ring. |

For angle ticks:

- Automatic labels are thinned until they fit: every other tick on a full circle, fewer nice steps on a sector.
- Labels are formatted in degrees with Matplotlib's `ThetaFormatter`, using `max(-int(log10(span) - 1.5), 0)` decimals and never printing `-0°`.

For radius ticks, a full circle without a hole drops the ticks at or below `r_origin`, so no label appears at the pole. This matches Matplotlib's `RadialLocator`.

Limits that apply to both families:

- Target counts are `None` or 2 to 64.
- Explicit ticks are at most 64.
- Minor ticks and tick marks are not part of v1, because Matplotlib draws no polar tick marks.

### Guide style

A polar guide accepts only the `AxisGuideStyle` fields below. Any other field set to a non-default value is refused with `GSP_POLAR_GUIDE_STYLE_UNSUPPORTED`.

| Field | Controls |
|---|---|
| `tick_label_font_size_px` | Label font size. |
| `tick_label_padding_px` | Gap between the spine and the angle labels, and between the start edge and the radius labels on a sector. |
| `grid_width_px`, `grid_rgba` | Ray and ring width and colour. |
| `grid_dash` | Grid dash pattern, applied on the GPU in logical pixels. |
| `spine_width_px` | Spine width; 0 hides the spine. |
| `spine_rgba` | Spine colour. |

### JSON encoding

`to_dict` / `from_dict` use schema `gsp.polar_axis_guide.v1`. Every key is required, unknown keys are refused, and floats round-trip exactly.

## Drawing rules

The float64 reference solver and the native Datoviz guide both follow these rules.

| Element | Full circle | Sector | Layer |
|---|---|---|---|
| Spine | The outer circle at the spine radius, plus an inner circle when the drawn region has a hole (`r_origin` below the radius minimum). | The closed outline: both edges, the outer arc, and the inner arc when there is a hole. | Above the data, DATA interpolation. |
| Grid | Rays at the angle ticks from the inner radius to the spine; rings at the radius ticks over the angle range. | Same. | Below the data, DATA interpolation. |
| Angle labels | Outside the spine on the outward normal. The label box touches the point at the spine radius plus the padding and half the spine width. | Same. | |
| Radius labels | The box's bottom-left corner sits at the label's DATA point on the radius-label ray (Matplotlib's alignment). | Outside the start edge, on that edge's outward normal. The start edge is the minimum angle when counter-clockwise and the maximum when clockwise. | |

Ticks, positions and labels stay in DATA units. Producer arrays and records are never modified.

### Space for labels

The labels sit outside the plot box, so the layout has to set aside room for them:

- The labels are measured with the drawing font, and they reserve bands on the four sides of the plot box.
- The plot box keeps an equal aspect over the tight projected box. This is the native fit, not Matplotlib's square sector padding.
- Because the bands change the box and the box changes the labels, the solver repeats the layout at most six times. It stops when the bands agree within half a logical pixel. After three passes it keeps the larger band.

`resolve_polar_guide_layout(view, guide, available, measure, metrics)` is the float64 reference implementation.

A panel title keeps its gap above the guide's top band (the labels and spine above the plot box), not above the plot box. Matplotlib's `PolarAxes` also keeps its title above the top angle label.

## Validation and capabilities

| Code | Meaning |
|---|---|
| `GSP_POLAR_GUIDE_VIEW` | The guide's view is missing or is not a polar projected view. |
| `GSP_POLAR_GUIDE_DUPLICATE` | A second guide targets the same view. |
| `GSP_POLAR_GUIDE_RECORD_INVALID` | Malformed record or JSON (types, keys, schema, ids). |
| `GSP_POLAR_GUIDE_TICKS_INVALID` | Tick kind, count, values or labels not accepted. |
| `GSP_POLAR_GUIDE_STYLE_UNSUPPORTED` | A style field without polar meaning. |
| `GSP_POLAR_GUIDE_UNSUPPORTED` | Before drawing, the adapter rejects a missing `guide.polar.v1`. After a frame, Datoviz can also report this code if the requested guide was never drawn. |
| `GSP_POLAR_GUIDE_TEXT_ESTIMATED` | After a frame, the runtime estimated label sizes without the drawing font. |
| `GSP_POLAR_QUERY_UNSUPPORTED` | A query on a projected view reached a family the adapter cannot hit-test there. |

An adapter that can draw polar guides lists `guide.polar.v1` in `LayoutCapability.view2d_projected_guides`. If that id is missing, `negotiate_polar_guide_capabilities` refuses any scene containing a guide and names the missing capability. The view also needs `transform.polar.v1` (see [coordinate transforms](xform.md)).

Cartesian `AxisGuide`s, twin domains, secondary axes and 3D remain refused on projected views (`GSP_VIEW2D_PROJECTED_GUIDE`).

## Queries

Guides cannot be queried; only the data items can. A query on a projected view hits items on their drawn geometry and reports:

| Field | Content |
|---|---|
| `data_coordinate` | The exact float64 `(theta, r)` of the queried pixel. The transform payload carries inverse status `EXACT`. |
| `visual_coordinate` | The item's own source position. |

A pixel outside the drawn region misses: beyond the spine, in the hole, or outside the sector.

## Matplotlib reference

The reference adapter advertises `guide.polar.v1` together with `transform.polar.v1`. A scene with a `PolarAxisGuide` is refused with `GSP_POLAR_GUIDE_UNSUPPORTED` when the capability is missing.

### Layout

The guide is drawn from the core layout reference, not from Matplotlib's `PolarAxes`. The steps run in this order:

1. The measured-label reserve is solved on the guide-fitted axes box, before the fixed-aspect fit. The box keeps the native tight sector fit, not Matplotlib's square sector padding.
2. Ticks, labels and lines are laid out on the final plot box.
3. The panel titles are raised by the labels' top overflow, so the title pad starts at the top label.

### Drawing and defaults

- Rays and rings are DATA-interpolated lines through the projection in original `(theta, r)` units.
- The grid is drawn below the data (z-order -10) and the spine above it (999).
- Labels are centred where the native rules put them.
- Grid dashes use the shared GSP dash conversion with butt caps.
- Defaults follow Matplotlib's polar defaults: 10 pt labels, a 3.5 pt pad, a 0.8 pt black spine and a 0.8 pt `#b0b0b0` solid grid. No tick marks are drawn.
- Without a guide, a projected view draws no decorations.
- Every render rebuilds the guide from the scene. Removing the record removes the decorations, and changed settings take effect on the next render.

### Query behaviour

- Points and markers are hit on their drawn Matplotlib paths at the projected display offsets, including the stroke.
- The read-out inverts the drawn plot box in float logical pixels, not the rounded layout-snapshot rectangle.
- DATA images are hit through the inverse and report the texel under the read-out.
- Only the `DATA` scope is answered. `GUIDES`, `ALL_RENDERED`, extension payloads, and panels with other families or non-DATA images are refused with `GSP_POLAR_QUERY_UNSUPPORTED`, which names the visuals.

## Datoviz lowering

Datoviz 0.4.0rc4 with gsp-datoviz 1.0.0a1 reports both `transform.polar.v1` and `guide.polar.v1`. The axes are static. You can query the drawn geometry, but you cannot pan or zoom with polar gestures.

The Datoviz adapter maps a `PolarAxisGuide` onto the panel-owned native polar axes (`DvzPolarAxes`). Native code draws the geometry, measures the labels and keeps the tight sector fit with its reserve bands. GSP does not replace it with a guide drawn on the CPU.

### Native calls

Ticks are set per dimension: `DVZ_DIM_X` for the angle and `DVZ_DIM_Y` for the radius.

| Concern | Native API | Behaviour |
|---|---|---|
| Creation | `dvz_panel_polar_axes`, then `dvz_polar_axes_set_visible(true)` | Called after the projection is set. Without a guide the polar axes are never created. |
| Automatic ticks | `DvzAxisTickPolicy` | Native generators, with `target_count`, `log_numticks` and the themed `min_pixel_spacing`. |
| `explicit` ticks | `dvz_polar_axes_set_ticks` | Original units (radians for the angle), with their labels. `none` is an empty explicit set. |
| Grids | `dvz_polar_axes_set_grid` | Turns the rays and rings on or off. |
| Style | `dvz_polar_axes_set_style` | Per dimension: label size, gap and colour, grid width and colour, and the shared GPU grid dash with butt caps. The spine is set on the angle style; a zero spine width hides it. Tick marks stay hidden. Defaults are the Matplotlib polar values, in theme points. |
| Radius labels | `dvz_polar_axes_set_rlabel_angle` | Places the radius labels. |
| Navigation | `dvz_polar_axes_set_navigation(0)` | No navigation, because projected views are static in v1. |
| Frame status | `dvz_polar_axes_state` | Read after each frame. An estimated label size raises `GSP_POLAR_GUIDE_TEXT_ESTIMATED`, and an undrawn guide raises `GSP_POLAR_GUIDE_UNSUPPORTED`. Neither fails the frame. |

### Updates and removal

- If the guide is removed from a panel whose polar axes exist, the axes are hidden and native code keeps their settings.
- Changed settings are reapplied to the same axes.
- Clearing the projection hides them natively.

### Queries

- The native item query hits the drawn geometry, in panel pixels, with identity payloads.
- `data_coordinate` is `dvz_panel_position_to_data`, the float64 inverse of the affine fit, the projection and the scales. Its status is `EXACT`.
- DATA requests are converted to panel pixels through the native transform.
- A read-out outside the drawn region misses.
- The native query reports only the frontmost item. The `ALL` hit policy is therefore refused with `GSP_POLAR_QUERY_UNSUPPORTED`, as are payloads other than identity and coordinate.

### When the capability is advertised

`guide.polar.v1` is advertised only when all three conditions hold:

1. `transform.polar.v1` is itself advertised, having passed its own checks.
2. The polar axes ABI matches.
3. A behaviour check passes.

The ABI check covers the symbols and constants, and these record sizes:

| Record | Size |
|---|---|
| `DvzPolarAxesState` | 48 bytes |
| `DvzAxisTickPolicy` | 168 bytes |
| `DvzAxisTicks` | 32 bytes |
| `DvzAxisStyle` | Versioned by `struct_size`, at least 416 bytes |

`DvzAxisStyle` grows over time. Native code accepts earlier sizes, and later runtimes append fields: 416 bytes, then 512 with the label colours and minor grid. GSP starts from the native default record, so it needs at least 416 bytes, with every field it writes inside them.

The behaviour check runs on a native scene that uses only the CPU:

- A Cartesian panel must get no polar axes.
- A polar panel must accept every guide setting, including hiding and reapplying it.
- The polar panel must read its own pixels back to `(theta, r)` within 1e-9.

## Related chapters

- [Coordinate transforms](xform.md): the polar projection that this guide decorates.
- [Twin domains, axis sides and secondary axes](axes2.md): guides and secondary ranges for Cartesian 2D views.
- [3D data box and axes guide](axes3d.md): the axes guide for `View3D`.
