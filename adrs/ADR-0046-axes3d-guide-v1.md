# ADR-0046: Scientific 3D axes guide

Status: accepted; records the implemented PLAN-3D-1 decision.

Date: 2026-12-12

## Decision

`Axes3DGuide` describes the panes, grids, axis lines, major ticks and labels of one `View3D`. It is separate from the 2D `AxisGuide`. `DataBox3D` maps retained DATA coordinates into box-world coordinates before the camera. The complete records, validation codes, capabilities and precision rules are specified in [3D data box and axes guide](../docs/specification/axes3d.md).

The guide selects `axes3d_far_panes_v1`. Camera-dependent choices are derived values, not producer fields: far faces, tick edges, label angles, automatic tick targets and culled labels come from the current projection snapshot and viewport. The Python reference and native adapter must agree. In perspective views, an eye outside an axis's DATA slab selects the opposite face; inside the slab and in orthographic views, camera-forward depth selects the far face. This includes the panned-camera correction.

Ticks and labels honour explicit producer settings. Default tick density follows projected edge length; short edges hide tick labels, and a deterministic greedy cull removes overlapping tick labels. The rule remains stateless and accepts edge jumps where the selected far face changes.

The adapter advertises `guide.axes3d.v1` and, for boxed data, `view3d.data_box.v1`. It must refuse unmet requirements by name. Panes and grids draw before data; axis lines, ticks and labels draw after opaque and weighted-blended data. A translucent pane color is pre-blended with the background and reported as an adaptation. Surface transparency follows the separate material contract.

## Boundary

`gsp-core` owns the records, strict JSON representation, scene validation, negotiation and float64 reference. Adapters own native realization and diagnostics. Producers own import recognition, source-array preservation and named refusals. Large-offset float64 coordinates may be shifted before upload under the documented precision rule; already-lost float32 detail is refused.

The first policy accepts Z as the vertical axis and finite, increasing linear limits. Reversed limits, other vertical axes, log scales, minor ticks, guide picking, translucent native panes and a stateful horizon dead band remain outside it. Browser transport support requires its own approved call subset; the existence of these records does not add transport calls.

This closes the earlier unnumbered 3D-guide draft for the implemented records. It adds no protocol field or implementation stage. Native and reference selection checks, record round trips, precision controls and importer qualification remain the acceptance evidence; this ADR makes no performance or release-readiness claim.
