# Twin domains, axis sides and secondary axes

To plot rainfall on the left and temperature on the right, give each series its own range with a **twin domain**. To label the same temperatures in °C and °F, use a **secondary axis** with a conversion between units. Both kinds of guide can appear on the top or right of a 2D Cartesian plot.

## What the scene model gains

All additions are optional. A scene that uses none of them renders exactly as before.

| Addition | Purpose |
|---|---|
| `AxisDomain` record, listed in `Scene.axis_domains` | Declares a twin range for one dimension of a view. |
| `VisualAttachment.x_domain_id`, `y_domain_id` | Binds a DATA visual to a twin instead of the primary range. |
| `AxisGuide.domain_id`, `converter` | Draws a guide for a twin, or a secondary axis through a converter. |
| `AxisSide.TOP`, `AxisSide.RIGHT` | Places guides on the top and right sides. |

### Twin or secondary axis?

- Use a **twin** when a second series has its own data range, such as rainfall next to temperature. The twin carries data.
- Use a **secondary axis** when the values are the same and only the units differ, such as °C and °F. It carries no data; its ticks come from converting the parent range.

In v1 a dimension can have one extra axis: a twin domain or a secondary guide, not both (`GSP_VIEW2D_DOMAIN_LIMIT`).

Twin domains and secondary axes are described first, then sides, then how adapters advertise support, and finally how the Datoviz and Matplotlib reference adapters implement the contract. The adapter section records runtime evidence and known limitations. Whether a feature is available on a given runtime is not part of the target contract.

## Twin domains

An `AxisDomain` is a second data range for one dimension of a `View2D`. It is not a second view: ADR-0036 allows one primary data view per panel. A twin reuses one of that view's dimensions (`x` or `y`) and gives it a second pair of DATA endpoints. (`GSP-VIEW-021`)

| Field | Rule |
|---|---|
| `id` | Unique among domains, views, guides and panels. |
| `view_id` | The view must exist (`GSP_VIEW2D_DOMAIN_UNKNOWN` if missing) and be Cartesian (`GSP_VIEW2D_DOMAIN_INVALID` if projected). |
| `dimension` | `x` or `y`. A view has at most one twin per dimension (`GSP_VIEW2D_DOMAIN_LIMIT`). |
| `range` | Two finite float64 DATA endpoints that differ in scaled space. A reversed range is allowed, as for `View2D`. |
| `scale` | The twin's own `AxisScale`. Its endpoints must lie in the scale's domain (log needs positive values). |

A view with equal data aspect cannot have a twin (`GSP_VIEW2D_DOMAIN_ASPECT`).

### Binding visuals to a twin

A DATA visual uses a twin by setting `VisualAttachment.x_domain_id` or `y_domain_id`.

- The id must name a domain of the attachment's view in that dimension (`GSP_VIEW2D_DOMAIN_UNKNOWN`).
- Only DATA visuals can bind (`GSP_VIEW2D_DOMAIN_INVALID`).
- Queries on a twin-bound visual report DATA values in the twin's units.

### Placement in the plot box

Every domain is fitted to the same plot box. A twin value `v` sits where the primary value `domain_to_primary(view, domain, v)` sits, with `t = (f_twin(v) - c) / (d - c)` on the twin's scaled range `[c, d]`. Positions, ticks and query values stay in the bound domain's DATA units, and producer arrays are never modified.

### Navigation and links

Navigation is shared; a twin has no navigation state of its own. When a pan, zoom, set or reset maps the primary's scaled range `[a, b]` to `[a', b']`, every domain of the view moves by the same affine map in normalized coordinates, computed in float64 (`navigate_axis_domains`). A pan therefore moves both ranges by the same number of pixels, and a zoom about the cursor zooms both about the same pixel.

A `View2DLink` acts on primary ranges only; a twin follows its panel. No record can link a twin. When a source links one, producers report the stable code `GSP_VIEW2D_DOMAIN_LINK_UNSUPPORTED`.

### Serialization

`AxisDomain.to_dict` and `from_dict` give a JSON record with a fixed set of fields (`gsp.axis_domain.v1`).

## Axis sides

`AxisSide` gains `TOP` and `RIGHT`. (`GSP-SCENE-053`)

| Rule | Detail |
|---|---|
| Allowed sides | X guides take the bottom or top; Y guides take the left or right (`GSP_GUIDE_SIDE_INVALID`). |
| One axis per side | On a view that uses AXES-2, each side carries one axis (`GSP_GUIDE_SIDE_DUPLICATE`). |
| Default placement | The primary axis sits at the bottom or left, the extra axis on the opposite side. |
| Twin without a guide | Still occupies the side opposite its primary guide. |
| Views not using AXES-2 | Keep their existing rules. |

A guide with `domain_id` and no converter is the twin's guide. A twin has at most one guide, and its tick kinds follow the twin's scale under the GSP-SCENE-029/030/034 rules.

## Secondary axes

A guide with a `converter` is a secondary axis, a guide with no data. Its parent is `domain_id` if set, otherwise the primary range. Its visible range is `converter(parent visible range)`, and a tick `t` is drawn where the parent value `converter.inverse(t)` sits. (`GSP-SCENE-054`)

### Converters

An `AxisConverter` is a chain of 1 to 4 `ConverterStep`s applied in order. Its inverse is the reversed chain of inverses. Any other count is refused (`GSP_GUIDE_CONVERTER_INVALID`). Steps compute in float64:

| Step | Value | Constraint / undefined at |
|---|---|---|
| `affine(a, b)` | `a x + b` | `a != 0` |
| `reciprocal(k)` | `k / x` | `k != 0`; undefined at 0 |
| `log10()` | log base 10 | undefined at `x <= 0` |
| `exp10()` | 10 to the power `x` | — |

A value outside a step's domain gives NaN. `map_interval` returns None when a step is undefined anywhere on the parent's visible range.

Arbitrary producer functions are not converters, and no adapter guesses one.

`AxisConverter.to_dict` and `from_dict` give a JSON record with a fixed set of fields (`gsp.axis_converter.v1`).

### Ticks

- Tick modes: `auto-linear-nice-v0`, `explicit` (values in secondary units) or `none`. Minor ticks are not allowed (`GSP_GUIDE_CONVERTER_INVALID`).
- Over a `LOG` parent whose converted range is positive, automatic secondary ticks are base-10 log ticks, as with Matplotlib's `secondary_axis`. Symlog parents stay linear.

### When the converter is undefined on part of the range

If `map_interval` returns None, for example for a reciprocal across zero, the secondary guide keeps its spine and label. GSP and native Datoviz share one policy for what else is drawn:

1. `valid_intervals` / `secondary_guide_intervals` cut each step's singular set out of the parent range.
2. `secondary_guide_tick_piece` keeps only the widest valid piece, measured in the parent's scaled coordinate, where the plot mapping is linear. On a tie it keeps the lowest piece.
3. Each end at a singular parent value moves inward by `CONVERTER_SINGULAR_EXCLUSION_PX` (12 logical px of the plot side). An outer end is trimmed only where the converter is undefined at that end, as with log10 starting at 0.
4. Ticks outside the piece are dropped.
5. With no valid piece at all (log10 over negative values only), only the spine is drawn. Native Datoviz also drops the axis label in that case, because a guide without ticks has no text; the Matplotlib reference keeps it.

Adapters report `GSP_GUIDE_CONVERTER_UNDEFINED_RANGE` once per transition, and nothing crashes.

## Capabilities

Each addition is tied to a capability id. An adapter that lacks one refuses the scene with the matching code. (`GSP-SCENE-055`)

| Capability | Needed by | Refusal when missing |
|---|---|---|
| `view2d.multi_axis.v1` | an `AxisDomain` or a twin binding | `GSP_VIEW2D_MULTI_AXIS_NOT_SUPPORTED` |
| `view2d.secondary_axis.v1` | a converter guide | `GSP_GUIDE_SECONDARY_AXIS_NOT_SUPPORTED` |
| `guide.axis.sides.v1` | a `TOP` or `RIGHT` guide, a twin, or a secondary guide | `GSP_GUIDE_AXIS_SIDE_NOT_SUPPORTED` |

Adapters advertise these ids in `LayoutCapability.view2d_axes`. They refuse an unsupported field by name and never draw a fallback. `negotiate_axes2_capabilities` lists the refusals for a scene.

### When Datoviz advertises support

Datoviz advertises the ids only when its runtime passes every check below:

| Check | Requirement |
|---|---|
| Symbols | The runtime exports the twin and secondary axis functions with the expected record sizes. |
| Converter round trip | A GPU-free converter round trip succeeds. |
| Record layouts | `DvzTextPlacement` is 80 bytes with `domain_x` at offset 68 and `domain_y` at 72; `DvzGuideLayout` and `DvzGuideHit` are 224 bytes with the appended `axis_role`, `axis_side` and `axis_domain`. |
| Twin text placement | GPU-free: twin text is refused without a twin axis and accepted with one, and a 72-byte V0 placement is accepted. |

The Matplotlib reference adapter draws twin data in the host axes through `domain_to_primary`, which keeps a single GSP z-order. It draws twin and secondary guides as Matplotlib secondary axes with GSP-resolved ticks.

## Adapter behaviour

<span id="adapter-realization-stage-5"></span>

### Refused by both adapters

Both adapters refuse the following by name (`GSP_AXES2_FIELD_UNSUPPORTED`), without an approximate drawing:

- AXES-2 combined with a consumed `layout_snapshot`, because the reserve bands are resolved by the adapter;
- minor ticks on an extra guide, and therefore no minor grid either.

### Grid lines of extra guides

A twin or secondary guide with `grid_visible` draws major grid lines at its own ticks, placed in the plot through its domain or converter.

- **Order.** They follow `grid_z_order` (`GSP-SCENE-037`) like a primary grid: after every attachment with `z_order` up to the value and before the others, or below every visual when it is null. The panel's bands cover the values of every guide, extra guides included.
- **Ties.** At equal values the x grid draws first, then the y grid, then the extra guides in the order their axes are added: twin domains in `Scene.axis_domains` order, then secondary guides in `Scene.axis_guides` order.
- **Style.** A hidden guide draws no grid. Grid colour, width and dash follow the guide style.

Datoviz turns on the grid of the extra guide's own native axis (`dvz_axis_set_grid`) and places it with `dvz_axis_set_grid_paint` on that axis, so native ranks it after the primary grids. Dashes use the native grid dash. A runtime without `dvz_axis_set_grid_paint` refuses a placed extra grid with `GSP_VIEW2D_GRID_ORDER_UNSUPPORTED`, as it does a placed primary grid.

The Matplotlib reference draws ordinary host-axes lines at the converted positions. They redraw after navigation and keep their place in the order.

### Datoviz

Datoviz supports text in data coordinates on a twin axis, including a logarithmic twin with either clipping mode. Straight vectors on a log twin require `ClipScope.PLOT`. The adapter transforms both endpoints and checks vector anchors with `dvz_panel_visual_coord_supported`. Spheres and images cannot bind to a nonlinear twin.

Set the domain IDs on `VisualAttachment` and leave text and vector coordinates in their original units. The adapter handles secondary axes over log scales, a colorbar on the same side as a guide, and converters defined over only part of the range.

**Native mapping.**

| GSP concept | Datoviz realization |
|---|---|
| Twin | `dvz_panel_add_axis(DVZ_AXIS_ROLE_TWIN)` with `dvz_panel_set_scale_at` and `dvz_panel_set_domain_at`. A twin without a guide keeps its native axis, hidden. |
| DATA attachment | `DvzVisualAttachDesc.domain_x` and `domain_y`; source positions are kept. |
| DATA text | `DvzTextPlacement.domain_x` and `domain_y`, on both the per-string and batched text paths. |
| Secondary guide | `DVZ_AXIS_ROLE_SECONDARY` with a `DvzAxisConvertDesc` built step by step. |
| Sides | `DvzAxisDesc.side` and `dvz_axis_set_side`. Native reserve bands follow the sides. |
| Picks | Report `data_position` in the hit attachment's domains. |
| Navigation | Every twin range is set from the source view by `navigate_axis_domains`; the adapter computes the new ranges in float64. |
| Axis identity | Guide snapshot records (224 bytes) name each extra axis's role, side and domain. |

Twin text details:

- The domains are part of the batch key, so twin text never shares a native object with primary text.
- Clipped text attaches its glyphs with the domains. `NO_PLOT_CLIP` text (`ClipScope.PANEL`) projects its anchors through them, so a twin-only navigation moves it.
- A runtime whose placement lacks the fields refuses twin text by name (`GSP_VIEW2D_MULTI_AXIS_NOT_SUPPORTED`).
- Picking text is not part of GSP queries.

When conversion fails for part of the range, Datoviz keeps the spine and label and ticks the widest valid piece with its own locator, following the shared policy above. gsp-datoviz reports `GSP_GUIDE_CONVERTER_UNDEFINED_RANGE` once per transition, like the reference.

- Known native limitation: near the trimmed singular end, native labels can overlap. For 1/x over [-2, 8], the labels 2, 3 and 4 are about 4 px apart; the reference drops overlapping labels.

### Matplotlib reference

- Twin-bound positions are mapped into new arrays; producer arrays are never touched.
- Twin and secondary guides are secondary axes.
- While a converter is undefined on part of the range, the secondary guide is an identity secondary axis, because Matplotlib cannot hold a secondary transform across the singularity. GSP ticks sit at their parent positions `inverse(t)` on the widest valid piece only. Overlapping labels are dropped, keeping those farthest from the singularity. The converter axis returns once navigation makes the converter defined.
- Over a log parent, automatic secondary ticks are base-10 log ticks.

## Related chapters

- [3D data box and axes guide](axes3d.md): the optional data box and axes guide for `View3D`.
- [Polar axis guides](polar-guides.md): guides for polar projected views, which this chapter's Cartesian twin domains do not cover.
- [Coordinate transforms](xform.md): the projections used by projected 2D views.
