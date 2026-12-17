# Coordinate transforms and projected views

This chapter (ARCH-XFORM-1 stage X4, ADR-0044, revising ADR-0019) adds three optional parts to the scene model. The first is the `VIEW2D_PROJECTED` view kind, with a `View2D.projection` of type `CoordinateTransform`. The second is a closed transform registry whose only v1 entry is `POLAR`. The third is `VisualAttachment.interpolation`, which is either `CHORD` or `DATA`. A scene that uses none of these renders as before.

A projected view is the usual 2D DATA mapping with one extra step in the middle. Under `GSP-VIEW-022`, the per-axis scales are applied first. Next comes the registry projection, computed in float64. Finally, an affine map fits the result to the plot box. The source example builds a polar view with `CoordinateTransform.polar(theta_offset=math.pi / 2, ...)`. [Views, transforms, and layout](views-layout.md) defines the coordinate spaces and the base DATA→NDC rules. [Visual semantics](visuals.md) defines the visual records that are mapped.

ARCH-XFORM-1 stage X4 (ADR-0044, revising ADR-0019). This page adds three things to the scene model, each optional:

- the view kind `VIEW2D_PROJECTED` with `View2D.projection`, a `CoordinateTransform`;
- the closed transform registry, whose only v1 entry is `POLAR`;
- `VisualAttachment.interpolation` (`CHORD` or `DATA`).

A scene that uses none of them renders as before.

## Projected views

`GSP-VIEW-022`: A `View2D` of kind `VIEW2D_PROJECTED` maps DATA in three steps:

1. The per-axis scales (GSP-SCENE-029) are applied.
2. The registry projection is applied, in float64.
3. The result is fitted to the plot box by an affine map.

`projection` is required exactly when the kind is `VIEW2D_PROJECTED`, otherwise `GSP_VIEW2D_PROJECTION_INVALID`. A `View2D` takes no other kind.

```python
View2D(
    id="v",
    panel_id="p",
    kind=ViewKind.VIEW2D_PROJECTED,
    projection=CoordinateTransform.polar(theta_offset=math.pi / 2, theta_direction=-1.0),
    x_range=(0.0, 2 * math.pi),
    y_range=(1.0, 1e3),
    y_scale=AxisScale.log(),
    aspect_policy=AspectPolicy.EQUAL,
)
```

Rules:

- **Aspect.** A projected view has equal aspect over the tight bounding box of the drawn region. It needs `aspect_policy=EQUAL`, `aspect_adjustable=BOX`, `data_aspect=1` and no `box_aspect`, otherwise `GSP_VIEW2D_PROJECTED_ASPECT`.
  - `plot_box_ratio` and `fixed_aspect_box_ratio` return the ratio of that box.
  - `aspect_anchor` places the box.
  - This is the native fit, not Matplotlib's square padding of partial sectors.
- **Units.** Ranges, positions and read-outs stay in DATA units. Producer arrays are never modified.
- **Guides.** A projected view takes no Cartesian `AxisGuide`, including secondary (converter) guides, otherwise `GSP_VIEW2D_PROJECTED_GUIDE`.
  - Registry-specific guides (polar) are a later record.
  - Until then a projected view draws no guide, and an adapter must not add automatic decorations such as polar grids, spines or tick labels.
- **Twins and links.**
  - Twin domains are refused: `GSP_AXES2_DOMAIN_INVALID`.
  - View links are refused, because a projected view has a fixed aspect: `GSP_VIEW2D_ASPECT_UNSUPPORTED`.
- **3D.** A panel has one primary view, so a projected view never shares a panel with a `View3D`.

## Registry

`CoordinateTransform(kind, params)` is a frozen, hashable record. `params` is strict:

- Unknown names, booleans, non-numbers and non-finite values are refused (`GSP_TRANSFORM_PARAMS_INVALID`).
- Defaults are filled in, so equal transforms compare equal.
- Kinds outside the registry, including the affine kinds, are refused with `GSP_TRANSFORM_UNSUPPORTED_KIND`.

The wire record is:

```json
{"schema": "gsp.coordinate_transform.v1", "kind": "polar",
 "params": {"theta_offset": 1.5707963267948966, "theta_direction": -1.0}}
```

It has exactly these keys, otherwise `GSP_TRANSFORM_RECORD_INVALID`.

| Entry | Capability | Parameters |
|---|---|---|
| `polar` | `transform.polar.v1` | `theta_offset` (radians, default 0, at most 1e6 in absolute value); `theta_direction` (+1 counter-clockwise, -1 clockwise; default +1); `r_origin` (DATA radius at the pole; default: the radius-range minimum) |

Geographic projections, logit and asinh are not v1 entries. A producer that needs them sends a static, pre-transformed scene. That declared adaptation belongs to the producer, and the scene is neither live nor invertible in original coordinates.

### Polar

On a polar view, `x` is the angle in radians and `y` the radius:

- `rho = f_r(r) - f_r(r_origin)`, where `f_r` is the radius scale.
- A point with `rho < 0` is hidden. It breaks a path.
- The projected point is `(rho cos theta, rho sin theta)`, rotated by `theta_offset` and mirrored when `theta_direction = -1`.

The inverse reports theta in `[theta_min, theta_min + 2 pi)`. The pole (`rho < 1e-12 rho_max`) reads as `(theta_min, r_origin)`. Forward and inverse round-trip within 1e-12 relative error.

View rules:

| Rule | Code |
|---|---|
| The angle scale is linear. | `GSP_POLAR_THETA_SCALE` |
| The angle range is increasing and within 1e6 radians. | `GSP_POLAR_THETA_DOMAIN` |
| The radius range is increasing. | `GSP_POLAR_R_REVERSED` |
| `r_origin` lies in the radius scale's domain and below the radius maximum. | `GSP_POLAR_R_ORIGIN` |

The drawn region is the angle range between the hole radius `max(0, f_r(r_min) - f_r(r_origin))` and the spine radius. Its tight box is found from the sector corners and from the outer-arc points where the rotated angle crosses an axis (`projected_box`).

`gsp.protocol` exposes the reference math:

- `view_project` and `view_unproject`;
- `projected_box` and `projected_region_contains`;
- `plane_to_plot_px` and `projected_readout`, the exact float64 read-out from plot pixels.

## Interpolation

`GSP-VIEW-023`: `VisualAttachment.interpolation` says how a visual's edges follow the projection between consecutive vertices:

- `CHORD` (default) joins projected vertices with straight segments, as Matplotlib does by default.
- `DATA` follows the transform between vertices. For example, a four-vertex ring at constant radius draws a circle, not a square.

`DATA` needs a DATA visual attached to a `View2D`, otherwise `GSP_ATTACH_INTERPOLATION_INVALID`. On a Cartesian view it is accepted and has no effect: this policy controls registry projection interpolation, not per-axis scaling. Read-out never depends on interpolation: a pixel on a chord reads as its own exact coordinates.

## Capabilities and adapters

`GSP-SCENE-058`: Adapters list the registry entries they realize, by capability id, in `LayoutCapability.view2d_transforms`:

- `xform_required_capabilities(scene)` names the ids a scene needs.
- `negotiate_xform_capabilities` returns one `GSP_VIEW2D_TRANSFORM_UNSUPPORTED` refusal per missing id.

An adapter refuses before any resource exists and never draws a Cartesian fallback.

Adapter refusals and diagnostics:

| Code | Meaning |
|---|---|
| `GSP_VIEW2D_TRANSFORM_UNSUPPORTED` | The adapter or its runtime lacks the entry, or the runtime failed qualification. The scene is refused. |
| `GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED` | The adapter cannot realize one field or operation on a projected view (named in the message), such as live navigation in v1. |
| `GSP_ATTACH_INTERPOLATION_UNSUPPORTED` | The adapter cannot follow the projection for this visual family with `DATA`. The scene is refused before drawing. |
| `GSP_ATTACH_PROJECTED_UNSUPPORTED` | After a frame, the runtime reports that it did not draw one attachment. The frame continues. |
| `GSP_ATTACH_TESSELLATION_BUDGET_EXCEEDED` | After a frame, one attachment exceeded the runtime tessellation budget and was not drawn. The frame continues. |
| `GSP_ATTACH_TESSELLATION_DEPTH_LIMITED` | After a frame, one attachment's tessellation stopped at its depth limit. It is drawn with coarser curves. |
| `GSP_ATTACH_PROJECTED_ITEMS_HIDDEN` | After a frame, some items were hidden because they are outside the transform's domain (`rho < 0`). |

## Matplotlib reference

The reference adapter advertises `transform.polar.v1`. It draws a projected view on an ordinary Cartesian axes, never on a `projection="polar"` axes, so Matplotlib's automatic polar grid, spine, labels and round background never appear without a scene record.

- **DATA artists.** They keep producer values, in float64 up to the artist transform with no float32 narrowing of positions, and carry `ProjectionTransform + transData`, which runs the core float64 math.
  - `CHORD` transforms vertices only.
  - `DATA` subdivides path and segment edges in scaled `(theta, f_r(r))` space (at most 0.25 degree per step) before projecting.
  - Retained point updates stay in DATA units.
- **Limits.** The axes limits are the tight projected box, with equal aspect.
- **Clipping.** DATA artists are clipped to the drawn region (angle range, hole, spine).
- **Images.** DATA images are resampled through the exact inverse at the figure's pixel resolution, and pixels outside the image extent stay transparent. Hanning images are refused by name.
- **Refusals (v1).**
  - DATA interpolation of meshes, primitives and vectors (`GSP_ATTACH_INTERPOLATION_UNSUPPORTED`).
  - Live navigation, retained image updates, consumed layout snapshots and figure layers on projected views (`GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED`).
- **Queries and guides.** Item queries and the `PolarAxisGuide` follow [Polar axis guides](polar-guides.md) (ARCH-POLAR-1 P6).

## Datoviz lowering

The Datoviz adapter maps a projected view onto the native coordinate-transform API:

- **Transform.** `dvz_panel_set_coord_transform` with params `[theta_offset, theta_direction, r_origin]`. A NaN `r_origin` means the radius-range minimum. It is set after the panel scales and domains and before any attachment. The native fit is the tight projected box.
- **Interpolation.** `DATA` on a projected panel sets `DvzVisualAttachDesc.interpolation`. Native code tessellates paths and triangle primitives. GSP refuses DATA on segments, meshes, vectors and line or point primitives by name before drawing. On Cartesian panels DATA is not forwarded.
- **Images.** DATA images on a projected panel use the native generated-quad item form (`position`, signed `extent`, `anchor`, `tex_rect`), sampled through the GPU inverse.
- **States.** After each captured frame, `dvz_panel_visual_coord_state` is read per DATA attachment. `UNSUPPORTED`, `BUDGET_EXCEEDED`, depth-limited tessellation and hidden items become the `GSP_ATTACH_*` diagnostics above. The frame is not failed by GSP.
- **Capability probe.** `transform.polar.v1` is advertised only when the runtime passes four checks:
  - exported symbols and constants;
  - the X1–X3 record sizes and fields;
  - a GPU-free float64 check of the native entry against the GSP math;
  - a CPU-only qualification gate for the native polar audit, which requires an atomic refusal of `dvz_panel_set_view2d` (PA2).

  Older runtimes, and the audited `d0d136fdc` pin, advertise nothing. Projected scenes are then refused with `GSP_VIEW2D_TRANSFORM_UNSUPPORTED` and the reason.
- **Refusals.** Live navigation on projected panels is refused in v1. The session enables no controller on a projected view, and the raw renderer entry `apply_retained_view2d_navigation` refuses a View2D with `GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED` when the incoming view, the active view or the target panel's view is projected. It refuses before any renderer, guide or native change. `enable_gsp_view2d_navigation` refuses with the same code, before it activates a panel or creates a live view, input router or subscription, when the requested view or the view of the panel it would drive is projected. A Cartesian panel stays navigable while a projected panel is active. Item queries and the polar guide follow [Polar axis guides](polar-guides.md).

## Related chapters

- [Views, transforms, and layout](views-layout.md): `DATA`, `NDC` and logical-pixel spaces, `GSP-VIEW-001`/`GSP-VIEW-002`, and affine transforms.
- [Visual semantics](visuals.md): common visual fields such as `coordinate_space` and `transform`.
