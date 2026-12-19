# Diameter zoom scale

When you zoom a scatter plot 4× along both axes, should the dots stay the same pixel size or grow with the data? By default, point and marker diameters stay fixed in pixels. If you opt in with `ZoomScale(.5)`, diameters follow the view: at 4× magnification each dot becomes 4^0.5 = 2 times larger.

## Opting in <span id="authoring-the-scale"></span>

`PointVisual` and `MarkerVisual` accept a keyword-only `gsp.zoom_scale.ZoomScale` argument.

| Setting | Behavior |
| --- | --- |
| Exponent | Defaults to zero, so existing rendered pixel sizes stay the same. `ZoomScale(.5)` opts in. |
| Multiplier | Geometric mean magnification raised to the exponent, clamped to `[min_scale, max_scale]`. |
| `min_scale`, `max_scale` | Default to `[.5, 4]`. They must be positive and finite, and the range must include identity (1). |
| Home and current spans | Each must be a pair of positive, finite values. |

## What can be scaled <span id="supported-subset"></span>

Scaling works only for untransformed, linear, two-dimensional DATA attachments. If you enable it with other projections, 3D or mixed coordinates, it fails with an explicit error. Datoviz also rejects custom marker symbols.

It does not change diameter arrays or zero sizes. Stroke widths and device scaling work as they did before.

## How backends apply the scale <span id="backend-evaluation-and-availability"></span>

Each immutable visual stores its home spans as authored state, and they survive snapshots.

| Backend | Evaluation |
| --- | --- |
| Matplotlib | Static rendering and export compute the multiplier once. Display and interactive frame rendering are refused. Static renders install no live View2D navigation callbacks. |
| Datoviz | Takes one scalar per native draw through `dvz_point_set_size_scale` or `dvz_marker_set_size_scale`. The adapter requires both functions to advertise `visual.diameter_zoom_scale.v1`, even for a scene with just one of these families. |

Datoviz provider metadata advertises `visual.diameter_zoom_scale.v1` only when both entry points exist. This flag covers only the render subset described above. It does not mean arbitrary symbols, projections or queries are supported.

## Navigating a rendered scene <span id="retained-navigation"></span>

In Datoviz, `apply_retained_view2d_navigation` on a live (retained) scene updates only the per-draw scalars. Navigating back to the authored home ranges returns the multiplier to identity. You cannot temporarily override the scale by hand. Setting a new home is a scene revision: you must apply the updated scene, because navigating an existing backend session does not change it.

## Operations rejected on opted-in scenes <span id="unsupported-operations"></span>

When a scene uses the scale, the following operations are rejected before the scene is modified:

- GSP session queries outside the narrow Datoviz point identity profile
- retained point/color replacement
- visual changes through retained 2D transactions
- linked or multiple views/panels
- fixed aspect
- custom markers

To change authored values or rules, render a fresh scene. Scenes that keep the default scale still support all their existing operations. With the identity scale, scene fingerprints match those produced before this feature existed.

## Tested coverage and known gaps <span id="qualification-status"></span>

Testing covers:

- Vulkan GSP retained navigation and reset for points and ordinary square markers, using real captures, with no visual-data API uploads during navigation
- static Agg exports
- buffer identity and control-call probes at 1k and 1M

These tests do not cover WebGPU adapter integration, physical GPU upload accounting, hardware size ceilings, and extensive DPI, rotation and stroke cases.

See [scaled point picking](scaled-point-picking.md) for details on how Datoviz identifies a point after zooming.
