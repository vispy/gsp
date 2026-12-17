# Twin domains, axis sides and secondary axes

This chapter explains two things for 2D Cartesian panels: how one dimension can show a second data range, and how axis guides can sit on the top and right sides. It belongs to ARCH-AXES-2 stage 5. Everything it adds is optional: the `AxisDomain` record with `Scene.axis_domains`, the `x_domain_id` and `y_domain_id` fields of `VisualAttachment`, the `domain_id` and `converter` fields of `AxisGuide`, and the `TOP` and `RIGHT` axis sides.

Think of a twin domain as an extra range attached to an existing `View2D`, not as a second view. ADR-0036 allows one primary data view per panel. A twin therefore reuses one of that view's dimensions (`x` or `y`) and gives it a second pair of DATA endpoints, with at most one twin per dimension. The numbered rules below define the protocol contract. A scene that uses none of these additions renders as before.

ARCH-AXES-2 stage 5. This page adds four records or fields to the scene model, each optional:

- the `AxisDomain` record and `Scene.axis_domains`;
- `VisualAttachment.x_domain_id` and `y_domain_id`;
- `AxisGuide.domain_id` and `converter`;
- the axis sides `TOP` and `RIGHT`.

A scene that uses none of them renders as before.

## Twin domains

`GSP-VIEW-021`: An `AxisDomain` is a second data range of one dimension of a `View2D`. ADR-0036 allows one primary data view per panel, so a twin is not a second view.

| Field | Rule |
|---|---|
| `id` | Unique among domains, views, guides and panels. |
| `view_id` | A Cartesian `View2D`, otherwise `GSP_VIEW2D_DOMAIN_UNKNOWN` or `GSP_VIEW2D_DOMAIN_INVALID`. |
| `dimension` | `x` or `y`. A view has at most one twin per dimension (`GSP_VIEW2D_DOMAIN_LIMIT`). |
| `range` | Two finite float64 DATA endpoints that differ in scaled space. A reversed range is allowed, as for `View2D`. |
| `scale` | The twin's own `AxisScale`. Its endpoints must lie in the scale's domain (log needs positive values). |

Rules:

- A twin is refused on a view with equal data aspect (`GSP_VIEW2D_DOMAIN_ASPECT`).
- A DATA visual binds to a twin through `VisualAttachment.x_domain_id` / `y_domain_id`. The id must name a domain of the attachment's view in that dimension (`GSP_VIEW2D_DOMAIN_UNKNOWN`). Only DATA visuals bind (`GSP_VIEW2D_DOMAIN_INVALID`).
- Every domain is fitted to the same plot box:
  - The twin value `v` sits where the primary value `domain_to_primary(view, domain, v)` sits, with `t = (f_twin(v) - c) / (d - c)` on the twin's scaled range `[c, d]`.
  - Positions, ticks and query values stay in the bound domain's DATA units.
  - Producer arrays are never modified.
- Navigation is shared (F6), and a twin owns no navigation state. A pan, zoom, set or reset that maps the primary's scaled range `[a, b]` to `[a', b']` maps every domain of the view by the same affine map in normalized coordinates, in float64 (`navigate_axis_domains`). A pan therefore moves both ranges by the same pixels, and a zoom about the cursor zooms both about the same pixel.
- A `View2DLink` acts on primary ranges, and a twin follows its panel. No record can link a twin. `GSP_VIEW2D_DOMAIN_LINK_UNSUPPORTED` is the stable code producers use when a source links one.
- Queries on a twin-bound visual report DATA values in the twin's units.

`AxisDomain.to_dict` and `from_dict` give a strict JSON form (`gsp.axis_domain.v1`).

## Axis sides

`GSP-SCENE-053`:

- `AxisSide` gains `TOP` and `RIGHT`. X guides take the bottom or the top, Y guides the left or the right (`GSP_GUIDE_SIDE_INVALID`).
- On a view that uses AXES-2, each side carries one axis (`GSP_GUIDE_SIDE_DUPLICATE`). By default a primary axis sits at the bottom or left and the extra axis on the opposite side.
- A twin without a guide still occupies the side opposite its primary guide.
- Views that do not use AXES-2 keep their existing rules.

A guide with `domain_id` (and no converter) is the twin's guide. A twin has at most one guide. Its tick kinds follow the twin's scale, under the GSP-SCENE-029/030/034 rules.

## Secondary axes

`GSP-SCENE-054`: A guide with a `converter` is a secondary axis. It is a guide with no data. Its parent is `domain_id` if set, otherwise the primary range. Its visible range is `converter(parent visible range)`, and a tick `t` is drawn where the parent value `converter.inverse(t)` sits.

- `AxisConverter`: 1 to 4 `ConverterStep`s, applied in order. The inverse is the reversed chain of inverses. Any other count is refused (`GSP_GUIDE_CONVERTER_INVALID`).
- Steps (float64):
  - `affine(a, b)` = `a x + b`, with `a != 0`;
  - `reciprocal(k)` = `k / x`, with `k != 0`, undefined at 0;
  - `log10()`, undefined at `x <= 0`;
  - `exp10()`.
- A value outside a step's domain gives NaN. `map_interval` returns None when a step is undefined anywhere on the parent's visible range.
- In that case ("reciprocal across zero"), the secondary guide keeps its spine and label. GSP and native Datoviz share one matching policy (native AX2-04 fix, Datoviz `73bf9347a`):
  - `valid_intervals` / `secondary_guide_intervals` cut each step's singular set out of the parent range.
  - `secondary_guide_tick_piece` keeps only the widest valid piece, measured in the parent's scaled coordinate, where the plot mapping is linear. On a tie it keeps the lowest piece.
  - Each end at a singular parent value moves inward by `CONVERTER_SINGULAR_EXCLUSION_PX` (12 logical px of the plot side). An outer end is trimmed only where the converter is undefined at that end, as with log10 starting at 0.
  - Ticks outside the piece are dropped.
  - With no valid piece at all (log10 over negative values only), only the spine is drawn. Native Datoviz also drops the axis label in that case, because a guide without ticks has no text; the Matplotlib reference keeps it.
  - Adapters report `GSP_GUIDE_CONVERTER_UNDEFINED_RANGE` once per transition, and nothing crashes.
- Over a `LOG` parent whose converted range is positive, automatic secondary ticks are base-10 log ticks, as with Matplotlib's `secondary_axis` (native AX2-02 fix, Datoviz `9034b96de`). Symlog parents stay linear.
- Ticks: `auto-linear-nice-v0`, `explicit` (values in secondary units) or `none`, with no minor ticks (`GSP_GUIDE_CONVERTER_INVALID`).
- v1 allows one extra axis per dimension: a twin domain or a secondary guide, not both (`GSP_VIEW2D_DOMAIN_LIMIT`).
- Arbitrary producer functions are not converters. They stay refused until the static fallback of ARCH-XFORM-1 X5. No adapter guesses a converter.

`AxisConverter.to_dict` and `from_dict` give a strict JSON form (`gsp.axis_converter.v1`).

## Capabilities

`GSP-SCENE-055`:

| Capability | Needed by | Refusal when missing |
|---|---|---|
| `view2d.multi_axis.v1` | an `AxisDomain` or a twin binding | `GSP_VIEW2D_MULTI_AXIS_NOT_SUPPORTED` |
| `view2d.secondary_axis.v1` | a converter guide | `GSP_GUIDE_SECONDARY_AXIS_NOT_SUPPORTED` |
| `guide.axis.sides.v1` | a `TOP` or `RIGHT` guide, a twin, or a secondary guide | `GSP_GUIDE_AXIS_SIDE_NOT_SUPPORTED` |

- Adapters advertise these ids in `LayoutCapability.view2d_axes` and refuse an unsupported field by name, never with a fallback drawing. `negotiate_axes2_capabilities` lists the refusals of a scene.
- Datoviz advertises the ids only when the runtime passes all of these checks:
  - it exports the AXES-2 symbols and has the expected record sizes;
  - it passes a GPU-free converter round trip;
  - it has the layouts of the native audit fixes of checkpoint 2 (`f2ecc3d7d`). Layout, not field presence, is checked: `DvzTextPlacement` is 80 bytes with `domain_x` at offset 68 and `domain_y` at 72, and `DvzGuideLayout` and `DvzGuideHit` are 224 bytes with the appended `axis_role`, `axis_side` and `axis_domain`;
  - it passes a GPU-free AX2-01 behaviour probe: twin text is refused without a twin axis and accepted with one, and a 72-byte V0 placement is accepted.
- The b103249f2 runtime fails the audit-fix layout check, so it advertises nothing and AXES-2 scenes are refused by name. Checkpoint 2 passes every check. The paired native tests (`GSP_NATIVE_AXIS_QUALIFICATION=1`) are its qualification evidence; the gate alone is not.
- The Matplotlib reference adapter draws twin data in the host axes through `domain_to_primary`, which keeps one GSP z-order. It draws twin and secondary guides as Matplotlib secondary axes with GSP-resolved ticks.

## Adapter realization (stage 5)

Both adapters refuse the following by name (`GSP_AXES2_FIELD_UNSUPPORTED`), with no approximate drawing:

- AXES-2 with a consumed `layout_snapshot` (reserve bands are adapter-resolved);
- minor ticks on an extra guide (so no minor grid either).

A twin or secondary guide with `grid_visible` draws major grid lines at its own ticks, placed in the plot through its domain or converter. They follow `grid_z_order` (`GSP-SCENE-037`) like a primary grid: after every attachment with `z_order` up to the value, before the others, and below every visual when it is null. The panel's bands cover the values of every guide, extra guides included. At equal values the x grid draws first, then the y grid, then the extra guides in the order their axes are added: twin domains in `Scene.axis_domains` order, then secondary guides in `Scene.axis_guides` order. A hidden guide draws no grid, and grid colour, width and dash follow the guide style.

- Datoviz turns on the grid of the extra guide's own native axis (`dvz_axis_set_grid`) and places it with `dvz_axis_set_grid_paint` on that axis, so native ranks it after the primary grids. Dashes use the native grid dash. A runtime without `dvz_axis_set_grid_paint` refuses a placed extra grid with `GSP_VIEW2D_GRID_ORDER_UNSUPPORTED`, as it does a placed primary grid.
- The Matplotlib reference draws the lines with ordinary host-axes lines at the converted positions. They redraw after navigation and keep their place in the order.

Datoviz also refuses sphere and image visuals bound to a nonlinear twin. The b103249f2 audit refusals are lifted on a qualified runtime, each after a paired native proof:

- DATA text on a twin (AX2-01), including a log twin in both clip modes (native f17a670b8 text placement domains);
- straight `VectorVisual` on a log twin, with `ClipScope.PLOT` (checkpoint 2, 5bb10dab wheel). Native S1 maps both endpoints through the twin chain. The proof covers the twin log oracle, plot clipping of a head beyond the twin range, the Matplotlib plot fractions, a twin-only domain change, a pan, and unchanged producer arrays. The runtime must also report S1 vector anchors through `dvz_panel_visual_coord_supported`. `ClipScope.PANEL` stays refused for vectors, as for every non-text visual;
- a secondary over a log parent (AX2-02);
- a colorbar on a side an AXES-2 guide uses (AX2-03);
- a partially undefined converter (AX2-04).

An unqualified runtime refuses all AXES-2 scenes by capability name.

Producers bind twin text and vectors through `VisualAttachment` domain ids and never pre-map them.

**Datoviz** (native, Datoviz `b103249f2` or later):

- A twin is `dvz_panel_add_axis(DVZ_AXIS_ROLE_TWIN)` with `dvz_panel_set_scale_at` and `dvz_panel_set_domain_at`.
- DATA attachments bind through `DvzVisualAttachDesc.domain_x` and `domain_y`, and keep their source positions.
- DATA text binds through `DvzTextPlacement.domain_x` and `domain_y` (native AX2-01), on both the per-string and the batched text paths. The domains are part of the batch key, so twin text never shares a native object with primary text.
  - Clipped text attaches its glyphs with the domains. `NO_PLOT_CLIP` text (`ClipScope.PANEL`) projects its anchors through them, so a twin-only navigation moves it.
  - A runtime whose placement lacks the fields refuses twin text by name (`GSP_VIEW2D_MULTI_AXIS_NOT_SUPPORTED`).
  - Picking text is not part of GSP queries.
- A secondary guide is `DVZ_AXIS_ROLE_SECONDARY` with a `DvzAxisConvertDesc` built step by step.
- Sides go through `DvzAxisDesc.side` and `dvz_axis_set_side`. Native reserve bands follow the sides.
- Picks report `data_position` in the hit attachment's domains (Q1).
- Navigation sets every twin range from the source view by `navigate_axis_domains`. The native visible domain matches it to float64 precision.
- A twin without a guide keeps its native axis, hidden.
- While a converter is undefined, native checkpoint 2 keeps the spine and label and ticks the widest valid piece with its own locator, following the matching policy above. gsp-datoviz reports `GSP_GUIDE_CONVERTER_UNDEFINED_RANGE` once per transition, like the reference.
  - Known native limitation: near the trimmed singular end, native labels can overlap. For 1/x over [-2, 8], the labels 2, 3 and 4 are about 4 px apart; the reference drops overlapping labels.
  - b103249f2 hid the whole guide and is not qualified.
- Axis identity: guide snapshot records (224 bytes) name each extra axis's role, side and domain (AX2-09).

**Matplotlib** (reference):

- Twin-bound positions are mapped into new arrays. Producer arrays are never touched.
- Twin and secondary guides are secondary axes.
- While a converter is undefined on part of the range, the secondary guide is an identity secondary axis, because Matplotlib cannot hold a secondary transform across the singularity. GSP ticks sit at their parent positions `inverse(t)` on the widest valid piece only. Labels that would overlap are dropped, keeping those farthest from the singularity. The converter axis returns once navigation makes the converter defined.
- Over a log parent, automatic secondary ticks are base-10 log ticks.

## Related chapters

- [3D data box and axes guide](axes3d.md): the optional data box and axes guide for `View3D`.
- [Polar axis guides](polar-guides.md): guides for polar projected views, which this chapter's Cartesian twin domains do not cover.
- [Coordinate transforms](xform.md): the projections used by projected 2D views.
