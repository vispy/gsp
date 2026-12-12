# ADR-0045: Polar axis guides

Status: accepted (extends ADR-0044)

Date: 2026-12-12

## Context

ADR-0044 added projected 2D views and the closed transform registry, with polar as its first
entry. It refused Cartesian axis guides on projected views and left registry-specific guides to
a later record, so a polar view drew no guide at all. Matplotlib's `PolarAxes`, Datoviz's
`DvzPolarAxes` and VisPy2 all draw a spine, angle and radius labels and a circular grid, but
each owns different defaults, tick rules and layout. ARCH-POLAR-1 (stage P6, PLAN-POLAR-1)
approved one GSP guide record that adapters lower onto their native guide.

## Decision

- `PolarAxisGuide(id, view_id, theta_ticks, r_ticks, rlabel_position_rad, theta_grid_visible,
  r_grid_visible, style)` draws the guides of one polar `VIEW2D_PROJECTED` view, at most one per
  view, listed in `Scene.polar_axis_guides`. A projected view without one draws no guide;
  adapters never add automatic polar decorations.
- Ticks stay in DATA units: angle ticks in radians of the angle range (`auto-linear-nice-v0`,
  meaning Matplotlib's `ThetaLocator`: 45 degrees on a full circle, the 2D nice-step generator
  in degrees on a sector, thinned until labels fit; `explicit` with optional labels; `none`),
  radius ticks over the drawn radius (`auto-linear-nice-v0`, `auto-log-v1` or `auto-symlog-v1`
  matching the radius scale, `explicit` or `none`). Angle labels use Matplotlib's
  `ThetaFormatter`. Minor ticks and tick marks are outside v1, as Matplotlib draws none.
- `rlabel_position_rad` is the radius-label ray (Matplotlib default 22.5 degrees); on a sector
  the radius labels sit outside the start edge.
- The style reuses `AxisGuideStyle` restricted to the fields a polar guide draws (label size and
  padding, grid width, colour and GPU dash, spine width and colour). Other fields are refused by
  name (`GSP_POLAR_GUIDE_STYLE_UNSUPPORTED`), never ignored.
- Labels are measured and reserve bands on the four sides of the plot box, which keeps equal
  aspect over the tight projected box (the native fit, not Matplotlib's square sector padding).
  `resolve_polar_guide_layout` is the float64 reference solver, mirroring the native one.
- Capability `guide.polar.v1` (`LayoutCapability.view2d_projected_guides`) is negotiated besides
  `transform.polar.v1`. Guides are non-queryable. A query on a projected view reports the exact
  float64 `(theta, r)` of the queried pixel with inverse status `EXACT`.
- Validation codes: `GSP_POLAR_GUIDE_VIEW`, `GSP_POLAR_GUIDE_RECORD_INVALID`,
  `GSP_POLAR_GUIDE_TICKS_INVALID`, `GSP_POLAR_GUIDE_STYLE_UNSUPPORTED`,
  `GSP_POLAR_GUIDE_DUPLICATE`; adapter codes `GSP_POLAR_GUIDE_UNSUPPORTED`,
  `GSP_POLAR_GUIDE_TEXT_ESTIMATED`, `GSP_POLAR_QUERY_UNSUPPORTED`.

## Boundary

`gsp-core` owns the record, its strict JSON form, the scene rules, negotiation and the layout
reference. Adapters own realization: the Matplotlib reference draws the guide itself on its
Cartesian axes; Datoviz lowers it onto `DvzPolarAxes`. Polar navigation gestures, the VisPy2
producer mapping (P7) and static fallbacks are not part of this record. See
[the specification](../docs/specification/polar-guides.md).
