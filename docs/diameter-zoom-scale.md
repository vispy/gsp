# Diameter zoom scale

`PointVisual` and `MarkerVisual` accept a keyword-only `gsp.zoom_scale.ZoomScale`.
The default exponent is zero and preserves existing rendered pixels. `ZoomScale(.5)`
opts in. The multiplier is the geometric mean magnification raised to the exponent,
clamped to `[min_scale, max_scale]` (defaults `[.5, 4]`). Bounds are positive, finite
and contain identity. Home and current spans must be positive finite pairs.

Scaling supports untransformed linear two-dimensional DATA attachments only.
Custom marker symbols are rejected by Datoviz. Other projections, 3D and mixed
coordinates fail explicitly when enabled. Diameter arrays and zero sizes are
unchanged; stroke widths and device scaling retain their existing semantics.

Home spans are authored state in each immutable visual and survive snapshots.
Static Matplotlib rendering/export evaluates the multiplier once. Datoviz consumes
one scalar per native draw using `dvz_point_set_size_scale` or
`dvz_marker_set_size_scale`; missing native APIs reject opt-in before allocation.
`visual.diameter_zoom_scale.v1` is available from Datoviz provider metadata only
when both entry points exist. It describes the supported render subset, not a
promise of arbitrary symbol, projection or query support.

Retained Datoviz `apply_retained_view2d_navigation` updates only draw scalars.
Navigation to the authored home ranges returns identity. There is no transient
manual override. Authoring a new home is a scene revision and requires applying
the updated scene, not merely navigating an existing backend session.

Unsupported operations are rejected before mutation: GSP session queries outside the narrow Datoviz point identity profile on an
opted-in scene, retained point/color replacement, visual changes through retained
2D transactions, linked or multiple views/panels, fixed aspect and custom markers.
Use a fresh scene render for authored value/rule changes. Matplotlib supports static
render/export only and refuses display or interactive frame rendering; static
renders install no live View2D navigation callbacks. Default scenes retain all their
existing operations. Identity rules preserve legacy scene fingerprints.

Qualification covers Vulkan GSP point and ordinary square-marker retained navigation
and reset (real captures, no visual-data API uploads during navigation), static Agg
exports and buffer identity/control-call probes at 1k/1M. WebGPU adapter integration,
physical GPU upload accounting, hardware size ceilings and extensive DPI/rotation/
stroke cases remain release-level qualification gaps.

See [scaled point picking](scaled-point-picking.md) for the qualified native identity profile.
