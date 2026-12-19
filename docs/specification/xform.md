# Coordinate transforms and projected views

How do you draw a polar plot with a logarithmic radius, the zero angle pointing straight up and angles running clockwise, without the renderer adding a polar grid you never asked for? You use a *projected view*:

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

Each data point goes through the log radius scale, then the polar projection, then an affine fit to the plot box. Your arrays are never modified, and positions and read-outs stay in data units.

This chapter adds three optional parts to the scene model. A scene that uses none of them renders exactly as before.

| Addition | Scene-model token | Defined in |
|---|---|---|
| Projected view kind | `VIEW2D_PROJECTED`, with `View2D.projection` of type `CoordinateTransform` | [Projected views](#projected-views) |
| Closed transform registry | only v1 entry: `POLAR` | [Transform registry](#registry) |
| Edge interpolation | `VisualAttachment.interpolation`: `CHORD` or `DATA` | [Interpolation](#interpolation) |



This page states the target behavior. Whether a particular adapter or runtime actually provides it is shown only by the capabilities it advertises and the runtime checks it passes (see [Capabilities and adapters](#capabilities-and-adapters)). The Matplotlib and Datoviz sections describe what those adapters do today, not guarantees for every build.

[Views, transforms, and layout](views-layout.md) defines the coordinate spaces and the base DATA→NDC rules. [Visual semantics](visuals.md) defines the visual records that get mapped.

## Projected views

A projected `View2D` (`VIEW2D_PROJECTED`) maps data in three steps (`GSP-VIEW-022`).

1. The per-axis scales (GSP-SCENE-029) are applied.
2. The registry projection is applied, in float64.
3. The result is fitted to the plot box by an affine map.

`projection` is required exactly when the kind is `VIEW2D_PROJECTED`, otherwise `GSP_VIEW2D_PROJECTION_INVALID`. A `View2D` takes no other kind.

### Requirements on a projected view

| Topic | Requirement | Refusal code |
|---|---|---|
| Aspect | `aspect_policy=EQUAL`, `aspect_adjustable=BOX`, `data_aspect=1` and no `box_aspect` | `GSP_VIEW2D_PROJECTED_ASPECT` |
| Cartesian guides | No Cartesian `AxisGuide`, including secondary (converter) guides | `GSP_VIEW2D_PROJECTED_GUIDE` |
| Twin axes | Twin domains are refused | `GSP_VIEW2D_DOMAIN_INVALID` |
| View links | Refused, because a projected view has a fixed aspect | `GSP_VIEW2D_ASPECT_UNSUPPORTED` |
| 3D | A panel has one primary view, so a projected view never shares a panel with a `View3D` | — |

**Aspect.** A projected view has equal aspect over the tight bounding box of the region it draws. `plot_box_ratio` and `fixed_aspect_box_ratio` return the ratio of that box, and `aspect_anchor` places it. This is the native fit, not Matplotlib's square padding of partial sectors: a half-disc gets a 2:1 box, not a square with empty space.

**Units.** Ranges, positions and read-outs stay in DATA units. Producer arrays are never modified.

**Guides.** Polar-specific guides are defined by a later record. Until a scene includes one, a projected view draws no guide, and an adapter must not add automatic decorations such as polar grids, spines or tick labels.

## Transform registry
<span id="registry"></span>

`CoordinateTransform(kind, params)` is an immutable, hashable record. Its `params` are validated with no leniency, and missing defaults are filled in so that equal transforms compare equal.

| Input | Result |
|---|---|
| Unknown parameter names, booleans, non-numbers, non-finite values | `GSP_TRANSFORM_PARAMS_INVALID` |
| A kind outside the registry, including the affine kinds | `GSP_TRANSFORM_UNSUPPORTED_KIND` |
| A wire record with keys other than exactly those below | `GSP_TRANSFORM_RECORD_INVALID` |

The wire record is:

```json
{"schema": "gsp.coordinate_transform.v1", "kind": "polar",
 "params": {"theta_offset": 1.5707963267948966, "theta_direction": -1.0}}
```

| Entry | Capability | Parameters |
|---|---|---|
| `polar` | `transform.polar.v1` | `theta_offset` (radians, default 0, at most 1e6 in absolute value); `theta_direction` (+1 counter-clockwise, -1 clockwise; default +1); `r_origin` (DATA radius at the pole; default: the radius-range minimum) |

Geographic projections, logit and asinh are not v1 entries. A producer that needs them must send a static scene that it has already transformed. The producer declares and owns that adaptation, and the resulting scene is neither live nor invertible back to the original coordinates.

### Polar

On a polar view, `x` is the angle in radians and `y` is the radius. With `f_r` the radius scale:

- `rho = f_r(r) - f_r(r_origin)`.
- A point with `rho < 0` is hidden and breaks the path it belongs to.
- The projected point is `(rho cos theta, rho sin theta)`, rotated by `theta_offset` and mirrored when `theta_direction = -1`.

The inverse reports theta in `[theta_min, theta_min + 2 pi)`. The pole (`rho < 1e-12 rho_max`) reads as `(theta_min, r_origin)`. Forward and inverse round-trip within 1e-12 relative error.

| View rule | Refusal code |
|---|---|
| The angle scale is linear. | `GSP_POLAR_THETA_SCALE` |
| The angle range is increasing and within 1e6 radians. | `GSP_POLAR_THETA_DOMAIN` |
| The radius range is increasing. | `GSP_POLAR_R_REVERSED` |
| `r_origin` lies in the radius scale's domain and below the radius maximum. | `GSP_POLAR_R_ORIGIN` |

The drawn region covers the angle range between the hole radius `max(0, f_r(r_min) - f_r(r_origin))` and the spine radius. Its tight box comes from the sector corners plus the outer-arc points where the rotated angle crosses an axis (`projected_box`).

`gsp.protocol` exposes the reference math:

| Functions | Purpose |
|---|---|
| `view_project`, `view_unproject` | Forward and inverse mapping |
| `projected_box`, `projected_region_contains` | Tight box and drawn-region membership |
| `plane_to_plot_px`, `projected_readout` | Plot-pixel mapping; `projected_readout` is the exact float64 read-out from plot pixels |

## Interpolation

Suppose you draw a ring of four vertices at constant radius. Should it look like a square or a circle? `GSP-VIEW-023`: `VisualAttachment.interpolation` decides how a visual's edges follow the projection between consecutive vertices.

| Value | Behavior |
|---|---|
| `CHORD` (default) | Joins projected vertices with straight segments, as Matplotlib does by default. The ring is a square. |
| `DATA` | Follows the transform between vertices. The ring is a circle. |

`DATA` needs a DATA visual attached to a `View2D`, otherwise `GSP_ATTACH_INTERPOLATION_INVALID`. On a Cartesian view it is accepted and has no effect, because this setting controls interpolation through the registry projection, not per-axis scaling. Read-out never depends on interpolation: a pixel on a chord reads as its own exact coordinates.

## Capabilities and adapters

Each adapter lists the registry entries it supports, by capability id, in `LayoutCapability.view2d_transforms`. `xform_required_capabilities(scene)` names the ids a scene needs, and `negotiate_xform_capabilities` returns one `GSP_VIEW2D_TRANSFORM_UNSUPPORTED` refusal per missing id. (`GSP-SCENE-058`)

An adapter refuses before creating any resource and never falls back to drawing a Cartesian view.

The first three codes refuse the scene or field. The last four are reported after a frame is drawn, and the frame continues.

| Code | Meaning |
|---|---|
| `GSP_VIEW2D_TRANSFORM_UNSUPPORTED` | The adapter or its runtime lacks the entry, or the native runtime failed a compatibility check. The scene is refused. |
| `GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED` | The adapter cannot realize one field or operation on a projected view (named in the message), such as live navigation in v1. |
| `GSP_ATTACH_INTERPOLATION_UNSUPPORTED` | The adapter cannot follow the projection for this visual family with `DATA`. The scene is refused before drawing. |
| `GSP_ATTACH_PROJECTED_UNSUPPORTED` | The runtime did not draw one attachment. |
| `GSP_ATTACH_TESSELLATION_BUDGET_EXCEEDED` | One attachment exceeded the runtime tessellation budget and was not drawn. |
| `GSP_ATTACH_TESSELLATION_DEPTH_LIMITED` | One attachment's tessellation stopped at its depth limit. It is drawn with coarser curves. |
| `GSP_ATTACH_PROJECTED_ITEMS_HIDDEN` | Some items were hidden because they are outside the transform’s domain (for example, `rho < 0` for polar coordinates). |

## Matplotlib reference adapter
<span id="matplotlib-reference"></span>

The reference adapter advertises `transform.polar.v1`. It draws a projected view on an ordinary Cartesian axes, never on a `projection="polar"` axes, so Matplotlib's automatic polar grid, spine, labels and round background never appear unless the scene contains a record for them.

| Aspect | Behavior |
|---|---|
| DATA artists | Keep producer values in float64 up to the artist transform, with no float32 narrowing of positions, and carry `ProjectionTransform + transData`, which runs the core float64 math. Retained point updates stay in DATA units. |
| `CHORD` | Transforms vertices only. |
| `DATA` | Subdivides path and segment edges in scaled `(theta, f_r(r))` space (at most 0.25 degree per step) before projecting. |
| Limits | The axes limits are the tight projected box, with equal aspect. |
| Clipping | DATA artists are clipped to the drawn region (angle range, hole, spine). |
| Images | DATA images are resampled through the exact inverse at the figure's pixel resolution; pixels outside the image extent stay transparent. Hanning images are refused by name. |

In v1 the adapter refuses:

- DATA interpolation of meshes, primitives and vectors (`GSP_ATTACH_INTERPOLATION_UNSUPPORTED`);
- live navigation, retained image updates, consumed layout snapshots and figure layers on projected views (`GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED`).

Item queries and the `PolarAxisGuide` follow [Polar axis guides](polar-guides.md).

## Datoviz adapter
<span id="datoviz-lowering"></span>

The Datoviz adapter translates a projected view into Datoviz's native coordinate-transform API.

**Transform.** It calls `dvz_panel_set_coord_transform` with params `[theta_offset, theta_direction, r_origin]`; a NaN `r_origin` means the radius-range minimum. The call comes after the panel scales and domains are set and before any attachment. The native fit is the tight projected box.

**Interpolation.** `DATA` on a projected panel sets `DvzVisualAttachDesc.interpolation`, and native code tessellates paths and triangle primitives. GSP refuses DATA on segments, meshes, vectors and line or point primitives by name before drawing. On Cartesian panels DATA is not forwarded.

**Images.** DATA images on a projected panel use the native generated-quad item form (`position`, signed `extent`, `anchor`, `tex_rect`), sampled through the GPU inverse.

**Per-frame states.** After each captured frame, the adapter reads `dvz_panel_visual_coord_state` for each DATA attachment. `UNSUPPORTED`, `BUDGET_EXCEEDED`, depth-limited tessellation and hidden items become the `GSP_ATTACH_*` diagnostics in the table above. GSP does not fail the frame.

**When polar is advertised.** `transform.polar.v1` is advertised only when the runtime passes four checks:

1. exported symbols and constants are present;
2. the native transform record sizes and fields match;
3. a GPU-free float64 check of the native entry agrees with the GSP math;
4. a CPU check confirms that when `dvz_panel_set_view2d` rejects a request, it leaves the entire view unchanged.

Datoviz 0.4.0rc4 with gsp-datoviz 1.0.0a1 reports `transform.polar.v1`. If a runtime fails these checks, the adapter rejects projected scenes with `GSP_VIEW2D_TRANSFORM_UNSUPPORTED` and gives the reason.

**Navigation.** Live navigation on projected panels is refused in v1:

- The session enables no controller on a projected view.
- The raw renderer entry `apply_retained_view2d_navigation` refuses a View2D with `GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED` when the incoming view, the active view or the target panel's view is projected. It refuses before any renderer, guide or native change.
- `enable_gsp_view2d_navigation` refuses with the same code when the requested view, or the view of the panel it would drive, is projected. It does so before activating a panel or creating a live view, input router or subscription.
- A Cartesian panel stays navigable while a projected panel is active.

Item queries and the polar guide follow [Polar axis guides](polar-guides.md).

## Related chapters

- [Views, transforms, and layout](views-layout.md): `DATA`, `NDC` and logical-pixel spaces, `GSP-VIEW-001`/`GSP-VIEW-002`, and affine transforms.
- [Visual semantics](visuals.md): common visual fields such as `coordinate_space` and `transform`.
