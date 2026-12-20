# Scene model

A **scene** is the set of records a session has accepted and the links between them. For example, a line can refer to a panel and a `View2D`. The session rejects a request to delete that view while the line still uses it.

The session owns these records. They contain no backend handles. Implementations can choose how to store them.

Rules tagged `GSP-SCENE-nnn` are normative specification semantics. Sections titled *Optional* describe extensions that a host advertises; core GSP 0.2 does not require them.

## Identity

Every addressable protocol entity has a non-empty, validated identifier, and every reference must resolve within the relevant session state. A missing, duplicate, stale or wrong-kind reference must produce a deterministic validation error.

### Identifier contract

| Rule | Requirement |
|---|---|
| `GSP-SCENE-001` | An identifier is a non-empty Unicode string with no surrounding whitespace or control characters. |
| `GSP-SCENE-002` | Identity comparison is exact code-point equality; implementations must not case-fold or normalize identifiers implicitly. |
| `GSP-SCENE-003` | IDs are unique among simultaneously live entities of all core kinds unless a command schema explicitly defines a separate namespace. |
| `GSP-SCENE-004` | References are session-local. Cross-session references are invalid even when their text matches. |

Names such as `visual:temperature` are a recommended producer convention. The colon carries no meaning: it does not create a semantic hierarchy.

## Ownership and lifetime

Once the session accepts a semantic record, the session owns it. A producer may keep reusing its local values, but changing them afterwards must not change accepted state. Only an update command does that. (`GSP-SCENE-005`)

Deleting an entity that is still referenced is rejected, unless the same atomic batch first removes or replaces every reference to it. This is why the view in the opening example cannot be deleted on its own. Shutdown releases all session-owned entities. (`GSP-SCENE-006`)

### Revisions

Each mutable entity has a monotonic revision:

- Creating the entity establishes revision zero.
- Each accepted semantic update increments it exactly once.
- Rebuilds internal to a backend do not change the semantic revision.

## Panels

A panel is an identity node, scoped to its scene, that groups the views, attachments and guides shown together. Apart from its identity it carries one optional render hint, `msaa_samples` (`GSP-SCENE-060`).

### Panel record

| Field | Type | Required | Default | Meaning |
|---|---|---:|---|---|
| `id` | identifier | yes | — | Identity unique within the owning scene. |
| `msaa_samples` | integer, 1 or 4 | no | 1 | Multisample render hint for 2D or opaque View3D content (`GSP-SCENE-060`). |

The record is closed: unknown fields are invalid. A panel does not own producer topology (such as producer figure identity), allocation geometry or rectangles, clipping, styling (such as background), hierarchy, or generic metadata, and none of these are panel fields.

Geometry lives elsewhere. The panel's outer allocation belongs to the scene layout intent, and its concrete geometry belongs to the resolved layout snapshot.

Every scene contains one required `panel_layout`, which places every panel exactly once. Missing, duplicate and unknown panel references fail validation. Panel geometry is never stored as an unqualified backend rectangle. (`GSP-SCENE-007`)

## Views

A view supplies the mapping that gives data coordinates a place in a panel.

| View | Combines |
|---|---|
| `View2D` | Two-dimensional data domains mapped into a panel. |
| `View3D` | A camera and projection with a panel. |

A visual in data coordinates requires the appropriate view. A visual already expressed in plot NDC does not acquire data meaning implicitly.

In core GSP 0.2 a panel has at most one active primary data view, counted across all view roles. Multiple overlay views, and a View2D and a View3D on the same panel at once, are deferred. A view is never associated with a panel by inferring from creation order. (`GSP-SCENE-008`)

### Fixed data aspect

How do you make one unit on y look as long as one unit on x, so a circle stays round? `GSP-SCENE-019` covers this for a `View2D` with `aspect_policy=EQUAL`: one y data unit spans `data_aspect` (finite, positive; default 1) times the screen length of one x data unit.

#### Resolution

1. The adapter resolves the available plot rectangle: the panel allocation minus guide reserves.
2. `aspect_adjustable` selects what gives way:

| `aspect_adjustable` | Effect |
|---|---|
| `BOX` | The plot rectangle shrinks in exactly one dimension to the height/width ratio `data_aspect * abs(dy) / abs(dx)`. It is placed in the available rectangle by `aspect_anchor`, the fractions of the slack taken from the left and from the top (`(0.5, 0.5)` centres it). Guides follow the shrunk plot. |
| `DATALIM` | The plot rectangle is kept and exactly one axis range is expanded about its centre. Neither requested range ever shrinks and orientation is kept. The shown (effective) limits are what navigation, snapshots and queries start from. |

The normative resolvers are `fixed_aspect_plot_rect` and `fixed_aspect_view_limits` in `gsp.protocol`.

#### Worked example

With `data_aspect=1`, x range `[0, 10]`, y range `[0, 5]` and an available rectangle of 600 × 400 px:

- `BOX`: target ratio is `1 * 5 / 10 = 0.5`, so the plot becomes 600 × 300 px. With anchor `(0.5, 0.5)` the 100 px slack splits 50 above and 50 below.
- `DATALIM`: the plot stays 600 × 400 px. y must span `10 * 400 / 600 ≈ 6.667` units, so y expands about its centre 2.5 to about `[-0.833, 5.833]`; x is unchanged.

#### Navigation and limits

- Zooming a fixed-aspect view uses one uniform factor, so navigation keeps both the aspect and the box shape.
- `AUTO` views must keep the default aspect fields.
- Only linear scales are covered. A box aspect independent of the data limits is not part of this rule.

#### Capability

Adapters report `LayoutCapability.view2d_fixed_aspect`:

| Value | Meaning |
|---|---|
| `native` | Keeps the constraint live through resize. |
| `adapted` | Resolves it once at render and reports a diagnostic. |

Adapters refuse fixed-aspect views they cannot realize, including when rendering with consumed layout snapshots or figure layers.

### Linked 2D views

To make two plots pan and zoom together along x, link them. `GSP-SCENE-021`: `Scene.view2d_links` holds `View2DLink` values.

| Field | Requirement |
|---|---|
| `id` | Unique. |
| `view_ids` | At least two distinct IDs naming `View2D`s. |
| `dimension` | One dimension, x or y. |

#### Validity

- Linked views show the same range in the linked dimension, so the scene must start with equal `x_range` (or `y_range`) across each link.
- A view belongs to at most one link per dimension.
- Figure layers cannot be linked.
- Linked views with a fixed data aspect need two links, X and Y, with identical membership. Every member must be unprojected, use BOX adjustment and have no separate box aspect. Because both ranges then propagate together, uniform zoom and pan preserve each member’s scaled data ratio.

#### Propagation

When navigation changes the linked range of one view, adapters apply the same range to every other view in the link and leave their other dimension unchanged. The normative resolver is `linked_view2d_updates` in `gsp.protocol`. Links never change the ticks, tick labels or guides of the linked views.

#### Capability

Adapters advertise `LayoutCapability.view2d_links` (`native` or `unsupported`) and refuse links they cannot keep, including with consumed layout snapshots.

## Visuals

A visual is a semantic family, not a backend draw call. The accepted families are points, pixels, spheres, vectors, bounded primitives, markers, segments, paths, images, text, and triangle meshes. Each visual declares its coordinate space, geometry, styling inputs and referenced resources explicitly.

Some families add requirements:

| Family | Requirement |
|---|---|
| Spheres and vectors in three-dimensional DATA space | Require an explicit `View3D`. |
| Vectors | Scale and anchor are resolved to canonical endpoints before the visual is translated into backend drawing (backend lowering). |
| Bounded primitives | Primitive topology and optional public indices remain semantic records and never expose raw backend draw state. |
| Two-dimensional text | DATA text requires `View2D`; NDC text is viewless. |
| Three-dimensional text | Requires DATA coordinates and `View3D`, and rejects 2D visual transforms. It is drawn as ordered, screen-facing overlay text, not as geometry that other objects can hide by depth. |

### Visual attachment

An attachment places a visual in a panel and, for data-space visuals, connects it to a view.

| Field | Type | Required | Default | Meaning |
|---|---|---:|---|---|
| `visual_id` | visual identifier | yes | — | Attached visual. |
| `panel_id` | panel identifier | yes | — | Presentation/query panel. |
| `view_id` | view identifier or null | conditional | null | Required for DATA-space visuals. |
| `z_order` | signed integer | no | 0 | Ordering among contributions where depth semantics do not override it. |
| `visible` | boolean | no | true | Semantic participation flag. |

In core GSP 0.2 every rendered visual has exactly one explicit attachment. (`GSP-SCENE-009`)

- A DATA visual names the view of matching dimension; an NDC visual uses a null `view_id`.
- Attaching one visual several times is deferred.
- Attachment visibility, ordering between visuals, and clipping take precedence over any primitive ordering inside one visual family.

The figure below contrasts a DATA-anchored point, which moves when the view range changes, with AXES-space text, which stays fixed relative to the plot.

<div class="scene-example" role="group" aria-label="Compare data and axes coordinates">
  <div class="scene-demo-title"><strong>One plot, two coordinate systems</strong><a href="#GSP-SCENE-023">GSP-SCENE-023</a></div>
  <input type="checkbox" id="scene-zoom"><label for="scene-zoom">Zoom in 2× horizontally</label>
  <svg viewBox="0 0 360 174" role="img" aria-labelledby="scene-plot-title scene-plot-desc">
    <title id="scene-plot-title">A point and a fixed text label</title>
    <desc id="scene-plot-desc">Zooming changes the x range from zero through eight to two through six. The point at x equals five moves from five eighths to three quarters of the plot width. The axes label stays in the upper left.</desc>
    <rect x="20" y="12" width="320" height="128" rx="3" fill="var(--gsp-surface)" stroke="var(--md-default-fg-color--lighter)"/>
    <path d="M100 12V140M180 12V140M260 12V140M20 76H340" fill="none" stroke="var(--md-default-fg-color--lightest)"/>
    <text x="36" y="31.2" fill="var(--gsp-teal)" font-weight="700">AXES (0.05, 0.85)</text>
    <g class="data-anchor">
      <path d="M220 76V140" stroke="currentColor" stroke-dasharray="3 3"/>
      <circle cx="220" cy="76" r="5" fill="#ed8652"/>
      <text x="220" y="61" text-anchor="middle" fill="currentColor">DATA (5, 1)</text>
    </g>
    <g fill="currentColor" text-anchor="middle">
      <g class="scene-full"><text x="20" y="157">0</text><text x="100" y="157">2</text><text x="260" y="157">6</text><text x="340" y="157">8</text></g>
      <g class="scene-detail"><text x="20" y="157">2</text><text x="100" y="157">3</text><text x="260" y="157">5</text><text x="340" y="157">6</text></g>
      <text x="180" y="157">4</text>
    </g>
  </svg>
  <div class="scene-demo-result">View2D · x <span class="scene-full">[0, 8]</span><span class="scene-detail">[2, 6]</span> · y [0, 2]</div>
</div>

## Guides

Guides record annotation intent: what an axis, title, colorbar or legend should show. They are not pre-rendered decorations. Each guide is a typed record that the adapter realizes when it renders. Taking part in layout and answering geometry queries are separate backend capabilities.

| Family | Expresses | Scope |
|---|---|---|
| `AxisGuide` | Axis dimension, side, label, tick intent, grid intent and style. | One panel |
| `PanelTextGuide` | Panel-level text roles such as a title. | One panel |
| `ColorbarGuide` | The display of a scalar color scale. | One panel |
| `LegendGuide` | Labelled entries describing plotted visuals of one panel (`guide.legend.v1`). | One panel |
| `FigureTitleGuide` | One figure-level title above all panels (`Scene.figure_title_guides`). | Figure |

### Reading the guide rules

The rules in this section keep three kinds of statement apart:

- **Specification semantics** define what a field means for every conforming adapter.
- **Capabilities** are what an adapter advertises. Each rule states whether a missing capability leads to refusal or to a reported adaptation.
- **Backend evidence** records how Matplotlib, Datoviz or browser export behave today. It does not extend the contract.

To *refuse* is to fail explicitly instead of drawing an approximation. Where a rule says *including with consumed layouts*, refusal also applies when the adapter renders from a consumed layout snapshot: a layout it receives already resolved instead of resolving it itself.

### Guide common fields

Panel guides share these fields. The [figure title guide](#figure-title-guide-gsp-scene-017) belongs to the whole figure and has its own fields.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `id` | identifier | yes | Guide identity. |
| `panel_id` | panel identifier | yes | Owning panel. |
| `visible` | boolean | no | Defaults true. |
| `style` | typed guide-style record | no | Logical-pixel and RGBA styling only. |

A guide takes part in layout and queries only when the adapter advertises the corresponding capability. Rendering an axis line, for example, does not imply tick-label layout or guide-query support. (`GSP-SCENE-010`)

### Labels and titles

#### Axis and colorbar label position

`AxisGuide.label_position` and `ColorbarGuide.label_position` take the shared `GuideLabelPosition` enum. The JSON field is optional.

| JSON value | Horizontal axis or ramp | Vertical axis or ramp |
|---|---|---|
| `"start"` | left | bottom |
| `"center"` (default when omitted) | center | center |
| `"end"` | right | top |

- Positions are physical: reversing the scale does not move them.
- Only the label moves. Guide side, tick labels and markup are independent of it.
- Polar and 3D guides keep their own contracts.
- Retained view changes keep the position. Changing guide intent in a retained 2D transaction still requires a new scene.

Both guide families are covered by the extension `guide.label_position.v1`.

**Backend evidence.**

- Matplotlib uses stock label locations.
- Datoviz needs the matching setter for each endpoint request and advertises the extension only when it has both setters. Center needs neither.
- Browser scene-call export refuses endpoints before loading the runtime. Existing restrictions on colorbar export still apply.

#### Vertical colorbar title direction

| `ColorbarGuide.title_direction` | Reads | Requires |
|---|---|---|
| `forward` (default) | Left-to-right on horizontal bars, bottom-to-top on vertical bars | Nothing extra |
| `reverse` | Top-to-bottom | A vertical bar and the `guide.colorbar_title_direction.v1` extension |

The direction turns the glyph-local anchor and angle together; scalar readings do not change. Physical start and end stay at the bottom and top on both sides, including on inverted ramps. Changing the direction requires a new scene or a validated color-scene replacement.

**Encoding.** Forward titles keep the 0.1 or 0.2 colorbar encoding. A reverse title uses `gsp.colorbar@0.3`, with a required `title_direction` and an explicit capability list. If the payload has a color-plan body, the color-plan capability comes first in that list. Readers must reject unsupported versions and incompatible capability lists.

#### Panel title alignment

`PanelTextGuide.alignment` places a title on the panel's title band, over the plot rectangle. (`GSP-SCENE-022`)

| Value | Placement |
|---|---|
| `center` (default) | Centred over the plot rectangle. |
| `left` | Left edge on the plot rectangle's left edge. |
| `right` | Right edge on the plot rectangle's right edge. |

An adapter realizes at most one title per alignment on a panel. Title text may contain `\n` line breaks (not `\r`). Lines stack upward from the single-line baseline position at 1.2 × the font size, each aligned like the title, and the title band grows to fit them.

Capability: `GuideLayoutCapability.panel_text_title_alignment`. Adapters refuse alignments they cannot realize, including with consumed layouts, and refuse multi-line titles they cannot realize.

### Axis ticks, spines and grid dashes

#### Tick visibility (`GSP-SCENE-020`)

`AxisGuide.tick_marks_visible` and `AxisGuide.tick_labels_visible` (both boolean, default true) independently hide the tick marks or the tick labels of a visible axis. The spine, axis label and grid stay as they are. Hidden tick labels take no guide reserve, so an axis label moves up to follow the tick marks.

Capability: `AxisProviderCapability.supports_tick_visibility`. Adapters refuse hidden tick marks or labels they cannot realize, including with consumed layouts.

#### Rotated x tick labels (`GSP-SCENE-025`)

| Field | Value | Effect |
|---|---|---|
| `AxisGuide.tick_label_rotation_rad` | finite, default 0; x guides only | Rotates bottom x tick labels counter-clockwise. |
| `tick_label_rotation_centered` | boolean | When `True`, the rotated box stays horizontally centered on the tick at every angle (Matplotlib's default rotation mode with centered alignment). |

**Bottom labels.** By default, labels anchor like Matplotlib's `rotation_mode="xtick"`: the axis-aligned bounding box of each rotated label hangs below its tick, top edge on the tick-label line. `rotated_tick_label_anchor` returns the edge of that box placed on the tick:

| Angle | Edge on the tick |
|---|---|
| Within 10° of 0° or 180°, or within 5° of ±90° | Centre |
| Otherwise, rising to the right (0° to 85°, 190° to 265°) | Right edge |
| All other angles | Left edge |

The bottom guide reserve grows to the tallest rotated box, and the axis label moves below it.

**Top labels.** Rotating primary top x labels also requires `supports_top_tick_label_rotation` (default false). They keep the same angle, with their bottom edge on the reading line above the plot. The horizontal anchor swaps left and right and keeps center. The top reserve grows by the rotated height before the axis label and title are placed.

At 45°, for example, a bottom label puts its right edge on the tick; a top label at the same angle puts its left edge there.

Capability: `AxisProviderCapability.supports_tick_label_rotation`. Adapters refuse rotations they cannot realize, including with consumed layouts.

#### Guide dashes (`GSP-SCENE-028`)

| `AxisGuideStyle` field | Dashes | Capability |
|---|---|---|
| `grid_dash` | grid lines | `supports_grid_dash` |
| `spine_dash` | axis line (spine) | `supports_spine_dash` |
| `tick_dash` | tick marks | `supports_tick_dash` |

Each field is a `StrokeDash` or null (default null) and follows the `GSP-VIS-022` rules. The capabilities belong to `AxisProviderCapability`.

Where a pattern starts:

- Each grid line, spine and tick mark is its own subpath, with butt ends.
- Horizontal lines (y grid lines, the x spine) start at the left edge of the plot rectangle. Vertical lines (x grid lines, the y spine) start at its bottom edge, whatever the axis direction, as in Matplotlib. Tick marks start at the spine.
- The pattern is therefore fixed on screen while ticks move under navigation, and navigation never changes dash lengths.

Null keeps today's solid guides. Dashes leave tick selection, reserves, colours and widths unchanged.

Adapters refuse dashes they cannot realize, including with consumed layouts. Matplotlib realizes grid and spine dashes and refuses tick dashes, because its tick marks are markers.

<span id="GSP-SCENE-023"></span>

### AXES-space text and panel clipping

`CoordinateSpace.AXES` places a 2D `TextVisual` at fractions of the plot rectangle of its attached `View2D`. `(0, 0)` is the bottom-left corner and `(1, 1)` the top-right corner, whatever the view ranges, so such labels stay fixed relative to the plot through navigation and resize. Text offsets, anchors and rotation apply as in data space. (`GSP-SCENE-023`)

| Aspect | Rule |
|---|---|
| Accepted use (version 1) | Only a 2D `TextVisual` with a `View2D` attachment and no visual transform. Scene validation refuses other uses. |
| Capability | `LayoutCapability.axes_text`. Adapters refuse AXES text they cannot realize. |
| Glyph overflow | Explicit `panel` clipping follows `GSP-SCENE-026`. Under the default `plot` scope, version 1 leaves AXES glyph overflow backend-dependent. |

Matplotlib clips to the plot and Datoviz clips to the panel.

#### Clipping text to the panel

A `VisualAttachment` with `clip_scope=panel` clips glyphs to the panel rectangle, guide reserves included. It requires a 2D `TextVisual` on a `View2D` and a layout resolved by the adapter. (`GSP-SCENE-026`)

| Anchor space | Behaviour | Required capabilities |
|---|---|---|
| DATA | Follows navigation. | `LayoutCapability.panel_clip_text` |
| AXES | Stays at the same plot fractions through navigation and tracks the plot rectangle through layout changes. | `axes_text` and `panel_clip_axes_text` (defaults to false when absent) |

Clipping changes neither the anchor nor the default `plot` scope. `gsp.scene.is_panel_clippable_text` defines which attachments are structurally eligible. Adapters refuse other attachments, missing capabilities and unsupported layouts.

### Plot box and scales

#### Plot box aspect

`View2D.box_aspect` (finite, positive, or `None`) fixes the height/width ratio of the plot rectangle independently of the view ranges, like Matplotlib `set_box_aspect`. (`GSP-SCENE-024`)

- The plot becomes the largest rectangle with that ratio inside the guide-fitted plot rectangle, placed by `aspect_anchor` (resolvers `plot_box_ratio`, `fixed_aspect_plot_rect`).
- It combines with a `DATALIM` fixed data aspect, whose limits expand to fit the shrunk box. It is refused with a `BOX` fixed data aspect.
- Navigation and view links do not change the box.

| `LayoutCapability.view2d_box_aspect` | Meaning |
|---|---|
| `native` | Stays live on resize. |
| `adapted` | Resolved at render. |

Adapters refuse box aspect with consumed layouts or figure layers.

#### Axis scales

`View2D.x_scale` and `y_scale` (each an `AxisScale`, default linear) apply a separable, strictly monotone function per axis to DATA coordinates before the view's affine mapping. (`GSP-SCENE-029`)

| `AxisScale.kind` | Parameters |
|---|---|
| `linear` | none |
| `log` | `base` > 1; `nonpositive` is `clip` or `mask` |
| `symlog` | `base`, `linthresh`, `linscale` |

Fields that do not apply to the kind keep their defaults, so equal scales compare equal.

**Reference functions.** The functions are those of Matplotlib 3.11's `LogTransform` and `SymmetricalLogTransform`; log output is in log-`base` units. For `x <= 0`, `clip` maps to -1000 and `mask` maps to NaN, which breaks a path run like any non-finite row. An adapter may evaluate the log in another base if its affine stage absorbs the factor; the clip sentinel then scales too, to `-1000 * log10(base)` in log10 units.

**Units and navigation.**

- View ranges, tick values and visual positions stay in DATA units. Producers never pre-transform data.
- A log view needs positive range endpoints (`GSP_VIEW2D_SCALE_DOMAIN`).
- The resolved `data_to_screen_transform` is only the affine part, applied to scaled coordinates. `ResolvedPanelLayout` carries the scales.
- Pan, zoom and fixed data aspects work in scaled space, so on log axes they are multiplicative, as in Matplotlib.
- Linked dimensions must share one scale (`GSP_VIEW2D_LINK_SCALE_MISMATCH`).

**Ticks.** Version 1 refuses `auto-linear-nice-v0` ticks on a nonlinear axis. Producers send explicit ticks, `GSP-SCENE-030` automatic log ticks on a log axis, or `GSP-SCENE-034` automatic symlog ticks on a symlog axis.

Capability: `LayoutCapability.view2d_scales` with `view2d.scale.log.v1` and `view2d.scale.symlog.v1`; `view2d_scale_capabilities` lists what a scene needs. Adapters refuse a scale they cannot realize instead of drawing it linear.

#### Automatic log ticks

`TickSpecKind.AUTO_LOG_V1` (`auto-log-v1`, built with `TickSpec.auto_log()`) places automatic ticks on a log axis only. Other scales fail with `GSP_VIEW2D_UNSUPPORTED_SCALE`. (`GSP-SCENE-030`)

**Major ticks** follow Matplotlib 3.11's `LogLocator.tick_values` in non-classic mode. They sit at whole decades `base**k`, thinned by its stride rule, so they stay regularly spaced and labels never crowd.

| `target_count` | Meaning (Matplotlib `numticks`) |
|---|---|
| null | `clip(tick_space, 2, 9)`, where `tick_space = floor(axis length / (tick label font size x 3))` on x and `x 2` on y (`Axis.get_tick_space`, `log_tick_space`) |
| integer | Fixes the count. |

Major labels are the `LogFormatterSciNotation` text of Matplotlib, written in Unicode, for example `10⁻³` and `2⁵` (`log_tick_label`). The same renderer serves imported and regenerated labels.

**Minor ticks.** `TickSpec.minor_visible` (default false; in this version defined only for `auto-log-v1`) adds unlabelled minor ticks at `2..base-1` times each decade, like `LogLocator(subs='auto')`, when all of these hold:

- the major stride is one decade;
- fewer than ten decades are in view;
- `base >= 3`.

Version 1 differs from Matplotlib in two states, and producers refuse to import a figure in either:

- Where Matplotlib switches its minor locator to `AutoLocator` (at most one major or minor tick in view), version 1 draws no minor ticks.
- Matplotlib labels minor ticks when the view spans about one decade or less; version 1 labels no minor tick.

**Navigation and styling.** Ticks regenerate from the current view under navigation. Resolved values stay in DATA units (`ResolvedTicks.minor_values`). Tick and minor tick sizes come from the backend theme unless styled.

Capabilities: `AxisProviderCapability.supports_auto_log_ticks` and `supports_minor_ticks`. Adapters refuse what they cannot realize. Other tick kinds draw only the `GSP-SCENE-034` minor ticks they request, so a reference renderer removes any minor ticks its own log or symlog scale would add. the Matplotlib reference draws the resolved ticks with its own log scale.

### 2D painter order

In a panel with a `View2D` and no `View3D`, draw visuals from back to front. Apply these sort keys in order (`GSP-SCENE-031`).

1. ascending `VisualAttachment.z_order`;
2. then position in `Scene.attachments`, the order `Scene.visuals_for_panel` returns.

Each visual is drawn source-over onto the result of the ones before it, using the target's colour pipeline for blending.

- The order holds for opaque and translucent visuals alike. An opaque visual after a translucent one covers it; a translucent one after an opaque one tints it. Neither alpha nor a DATA z coordinate reorders them.
- The rule orders visuals among themselves only. Stacking against the panel background and generated guides is outside it, and overlay text keeps its own z-ordered phase.

For example, a translucent fill with `z_order=0` followed by an opaque line with `z_order=1` must show the line fully covering the fill where they overlap.

**Capability.** An adapter that guarantees this order for every visual family it accepts on such a panel advertises the extension `scene.paint_order_2d.v1` (`SCENE_PAINT_ORDER_2D_CAPABILITY`).

A producer whose output depends on the order, such as a translucent visual below an opaque one, checks the extension and refuses with `GSP_VIEW2D_PAINT_ORDER_UNSUPPORTED` rather than render a different stacking. The capability says nothing about antialiasing, multisampling or picking of overlapping translucent content.

Datoviz keeps the background and grid below every visual unless an axis guide sets `grid_z_order` (`GSP-SCENE-037`), and keeps ticks, labels and spines above. For imported 2D, gsp-datoviz selects blending on sRGB-encoded values (its older blending mode), the Agg convention.

### Panel multisampling (`GSP-SCENE-060`)

To smooth the edges of lines and fills, a panel can request several samples per pixel (`GSP-SCENE-060`). This gives pixels along an edge fractional coverage. It applies when the panel's 2D painter-order content (`GSP-SCENE-031`) or its opaque View3D content is rasterized.

| Field | Values | Default | Meaning |
|---|---|---|---|
| `Panel.msaa_samples` | 1 or 4 | 1 (an absent field means 1) | Samples per pixel. |

#### What the hint changes

Only edge coverage. The hint never changes which visuals draw, their order, their colours or the blending. Alpha-to-coverage stays off.

#### Support and fallback

| Situation | Adapter behaviour |
|---|---|
| The adapter can rasterize such a panel with 4 samples | It advertises the extension `panel.msaa.v1` (`PANEL_MSAA_CAPABILITY`). |
| The adapter cannot honour a 4-sample request | It renders the panel single-sample and reports the declared adaptation `panel_msaa_single_sample` (`PANEL_MSAA_ADAPTATION`) with the panel and the reason. It does not refuse the scene for this. |

The extension states what the runtime supports, not what a given figure gets: the device behind the view that draws the figure may allow fewer samples. Because views are created lazily, a producer that wants to know whether a figure was multisampled must read the session diagnostics after capture or `show()`, not only the extension.

#### How the adapters draw this

**gsp-datoviz**

- Advertising: it advertises the extension when `dvz_msaa_supported_scopes()` includes SOURCE or OPAQUE support with the checked descriptor ABI.
- Scopes: each panel requires its own scope. 2D panels require SOURCE paint order; View3D panels require `DVZ_MSAA_SCOPE_OPAQUE`. An older runtime that supports only the opaque scope cannot honour a 2D SOURCE request and reports the adaptation for that panel.
- Per-view check: for each view it creates (capture or `show()`), it reads `dvz_view_capabilities` and requests 4 samples only when that view reports a `max_color_sample_count` of at least 4. If the view reports fewer samples, or its capabilities cannot be read, the panel renders single-sample and the session reports `panel_msaa_single_sample` naming the view and the reason.
- Translucent 3D: translucent 3D colours, including weighted blended meshes, render single-sample with the adaptation, because the native transparent pass does not support MSAA.
- Opacity: the adapter declines scalar-colour opacity it has not resolved rather than assuming it is opaque. Analytic edge coverage of an opaque stroke does not count as authored transparency.

**Matplotlib reference.** It keeps Agg's analytic antialiasing, draws triangle fills without edge antialiasing so shared edges do not seam, and does not advertise the extension.

### Axis tick direction (`GSP-SCENE-032`)

`AxisGuideStyle.tick_direction` sets which side of the axis line the guide's major and minor tick marks extend to.

| `TickDirection` value | Tick marks extend | Notes |
|---|---|---|
| `out` (default) | Away from the plot | Matplotlib's default. |
| `in` | Into the plot | |
| `inout` | Half on each side | |

Outward tick extents take guide reserve, so tick labels and the axis label follow the tick ends. Tick lengths, widths, colours and dashes are unchanged.

Adapters advertise `AxisProviderCapability.supports_tick_direction`. An adapter without it draws its theme's direction and reports that adaptation; it does not refuse.

Datoviz runtimes that predate the native tick-direction style draw every tick inward and report `axis_tick_direction_adapted`.

### Scene background (`GSP-SCENE-033`)

`Scene.background_rgba` is painted behind every panel, guide and gap between panels, like a Matplotlib figure face. It holds four finite values in [0, 1], must be opaque, and defaults to white.

- Adapters realize the background or refuse the scene.
- Retained updates cannot change it.
- Panels have no face of their own. For a different plot-area colour, set [`View2D.plot_background_rgba`](views-layout.md#plot-background), or draw a viewless NDC triangle fill below the other visuals.

### Minor ticks and automatic symlog ticks (`GSP-SCENE-034`)

`TickSpec.minor` (a `MinorTickSpec`, default none) adds unlabelled minor ticks to an axis guide whose ticks are not `auto-log-v1`. Log axes with `auto-log-v1` ticks use `minor_visible` instead (`GSP-SCENE-030`). A spec sets one or the other, never both. Minor ticks have no labels; the [minor grid](#axis-guide-colours-widths-and-minor-grid-gsp-scene-035-gsp-scene-036) is configured separately.

#### Minor tick kinds

| `MinorTickKind` | Allowed majors | Placement |
|---|---|---|
| `AUTO_LINEAR_V1` (`auto-linear-v1`) | `auto-linear-nice-v0` or explicit majors, on a linear axis | Matplotlib 3.11's `AutoMinorLocator(n)`. The step between the first two major ticks (explicit ones as given, automatic ones as the backend generates them) is divided into `divisions` parts, 1 to 100. Null is `n='auto'`: 5 when the step mantissa is 1, 2.5, 5 or 10, else 4. Ticks lie on the lattice through the first major tick across the whole view. |
| `AUTO_SYMLOG_V1` (`auto-symlog-v1`) | `auto-symlog-v1` majors | Multiplies each major decade by 1 to 16 positive `subs`. This is not the Matplotlib default `(1,)`, which places none. |
| `EXPLICIT` | Any tick kind that has majors | 1 to 128 static DATA positions (`FixedLocator`). |

*Example.* Explicit majors at 0, 0.5 and 1.0 with `auto-linear-v1` and null `divisions`: the step 0.5 has mantissa 5, so it splits into 5 parts and minor ticks fall every 0.1, except where they coincide with a major.

#### Filtering and navigation

As in `Axis.get_minorticklocs`, a minor tick is not drawn if it lies outside the view or within 1e-5 of the scaled view span of a major tick. Under navigation, automatic minor ticks regenerate from the current view; explicit ones stay where they are. Resolvers: `resolve_minor_ticks`, `ResolvedTicks.minor_values`.

#### Automatic symlog majors

`TickSpecKind.AUTO_SYMLOG_V1` (`auto-symlog-v1`, built with `TickSpec.auto_symlog()`) is valid only on a symlog axis and with a null `target_count`. It places Matplotlib 3.11's `SymmetricalLogLocator` majors (`numticks` 15), labelled as `LogFormatterSciNotation` in Unicode: `0`, decades such as `10²` and `-10²`, and `1.5×10⁰` for the endpoints of a view inside the linear region (`symlog_tick_values`, `symlog_tick_label`).

#### Capabilities

Adapters advertise `AxisProviderCapability.supports_auto_symlog_ticks` and the `minor_tick_kinds` they place. An adapter that draws at most a fixed number of minor ticks per axis refuses an initial view that needs more (`GSP_AXIS_MINOR_TICKS_OVERFLOW`) instead of drawing a subset.

Datoviz draws at most 128 minor ticks, and none while a navigated view needs more.

### Axis guide colours, widths and minor grid (`GSP-SCENE-035`, `GSP-SCENE-036`)

For every field below, null keeps the backend theme. Lengths and widths are non-negative logical px; colours are straight RGBA in [0, 1].

| Rule | Field | Styles | Capability |
|---|---|---|---|
| `GSP-SCENE-035` | `AxisGuideStyle.minor_tick_length_px`, `minor_tick_width_px` | Minor tick mark size. | `AxisProviderCapability.supports_minor_tick_style` |
| `GSP-SCENE-035` | `AxisGuideStyle.tick_rgba`, `minor_tick_rgba` | Major and minor tick mark colour. | `supports_tick_colors` |
| `GSP-SCENE-035` | `AxisGuideStyle.grid_rgba` | Grid line colour, alpha included (like a Matplotlib grid alpha). | `supports_grid_spine_style` |
| `GSP-SCENE-035` | `AxisGuideStyle.spine_rgba`, `spine_width_px` | Axis line colour and width. | `supports_grid_spine_style` |
| `GSP-SCENE-036` | `AxisGuideStyle.tick_label_rgba`, `axis_label_rgba` | Tick label and axis label colour. | `supports_label_colors` |
| `GSP-SCENE-036` | `PanelTextGuideStyle.title_rgba` | Panel title colour. | `supports_label_colors` |
| `GSP-SCENE-036` | `AxisGuide.minor_grid_visible` | Draws grid lines at the minor ticks; needs `tick_spec.minor`. | `supports_minor_grid` |
| `GSP-SCENE-036` | `minor_grid_rgba`, `minor_grid_width_px`, `minor_grid_dash` | Style of those minor grid lines. | `supports_minor_grid` |

All capabilities belong to `AxisProviderCapability`. Adapters refuse a style they cannot realize.

The `GSP-SCENE-035` fields never touch text: tick labels and axis labels keep their own colours.

### Grid paint order (`GSP-SCENE-037`)

`AxisGuide.grid_z_order` (integer or null, default null) inserts the guide's grid lines into the `GSP-SCENE-031` painter order of its panel. The grid draws after every attachment whose `z_order` is less than or equal to the value and before every attachment with a greater `z_order`. Null keeps the grid below every visual.

*Example.* Attachments with `z_order` 0 and 2 and `grid_z_order=1` paint as: visual 0, grid, visual 2.

| Aspect | Rule |
|---|---|
| What moves | Grid lines only. Tick marks, tick labels, the axis label and the spine are not affected. |
| Minor grid | The minor grid (`GSP-SCENE-036`) uses the same value, also when drawn without the major grid. |
| Ties | An x and a y grid at the same value draw x first. Grids of twin and secondary guides draw after both, in the order their axes are added. |
| No grid | No effect when the guide draws no grid lines (neither `grid_visible` nor `minor_grid_visible`). |
| Scope | 2D panels with a `View2D` and no `View3D`; otherwise `GSP_VIEW2D_GRID_ORDER_UNSUPPORTED`. |
| Capability | `AxisProviderCapability.supports_grid_z_order`. Adapters refuse a non-null value they cannot realize. |

**Datoviz without ordered grid paint.** Such a runtime accepts a non-null `grid_z_order` only when every attachment in that panel has a greater `z_order`, because the result then equals the default. The grids keep their default position below the data, and diagnostics report `grid_order_equivalent_below`, the guide's received value and `supports_grid_z_order=False`.

A value that would put a grid above any attachment is refused with `GSP_VIEW2D_GRID_ORDER_UNSUPPORTED`. A runtime that applies the value reports `grid_order_applied`, the guide's value and its capability value.

### Legend guides

#### Legend record (`GSP-SCENE-018`)

The `guide.legend.v1` contract adds `Scene.legend_guides`, a tuple of `LegendGuide` values with unique IDs. A panel can have multiple legends.

- A legend belongs to one panel and holds at least one `LegendEntry`, displayed top to bottom in tuple order.
- Each entry has a non-empty label, a `LegendHandle` and `linked_visual_ids` naming visuals attached to the same panel. The links record which plotted visuals the entry describes; they never change how those visuals render.
- Plain labels can contain multiple nonempty lines. Multiline math text is unsupported.

#### Handles

| Handle kind | Drawn in the handle box |
|---|---|
| `line` | A horizontal stroke across the box with `rgba`, `width_px` and `cap` (caps extend past the box as stroke caps do), plus an optional centred `LegendMarker`. |
| `patch` | The box filled with `rgba` and stroked with `edge_rgba`/`edge_width_px`. |
| `marker` | Only the centred `LegendMarker`; marker strokes follow `GSP-VIS-008`. |

##### Line-sample strokes

A line sample can carry up to eight ordered solid strokes, drawn behind its line and marker. This supports samples such as uncertainty intervals with horizontal and vertical caps. Each stroke has:

- offsets in reference canvas pixels from the handle centre (+Y up);
- a positive width, RGBA and cap.

The strokes scale with the canvas and may extend beyond the sample box.

#### Placement

- By default the legend box is placed inside the panel's plot rectangle at one of ten `LegendLocation` values, inset by `border_axes_pad_px` from the plot edges that the location names.
- An optional `anchor=(x, y)` replaces the plot rectangle with a point for placement. Fractions run from the left and top of the plot.
- A legend may extend into a reserved margin if the complete frame and shadow fit in its panel.

#### Box layout

From the outside in, the box contains:

1. `border_pad_px` padding.
2. An optional centred single-line title.
3. One row per entry, separated by `label_spacing_px`. Each row holds a `handle_length_px` x `handle_height_px` handle box, a `handle_text_pad_px` gap and the left-aligned label.

`LegendFrame` gives the background, border and corner radius. An optional positive `shadow_offset_px` on a visible frame paints a copy immediately behind the frame, shifted right and down by that distance. The copy uses the same radius and border width; its fill and stroke both use 30% of the frame face RGB with alpha 0.5. Zero, the default, disables the shadow.

Sizes are canvas pixels at the reference canvas size and scale with the canvas like stroke widths. Text measurement uses the backend font, so box widths may differ between backends; exact layout equality across backends is not claimed.

##### Columns (`GSP-SCENE-027`)

| Field | Values | Default |
|---|---|---|
| `LegendLayout.columns` | int, at least 1 | 1 |
| `LegendLayout.column_spacing_px` | non-negative | — |

Entries keep their tuple order and fill the columns one after another. With `n` entries and `c` columns, the first `n % c` columns hold `n // c + 1` entries and the others `n // c`; empty columns are dropped. Columns are top-aligned, each as wide as its widest row (handle box, gap and label), and separated by `column_spacing_px`. The title stays centred over the whole box. With one column the layout is the single-column layout above.

*Example.* 7 entries in 3 columns: columns hold 3, 2 and 2 entries (entries 1–3, 4–5, 6–7).

##### Text colours

| Field | Default | Effect |
|---|---|---|
| `LegendGuide.text_rgba` | — | Inherited by labels and titles. |
| `LegendEntry.text_rgba` | `None` | Overrides one entry's label colour. |
| `LegendGuide.title_rgba` | `None` | Overrides the title colour of a titled guide. |

These overrides leave handle colours unchanged.

#### Capabilities and limits

- Backends report legend support through `GuideLayoutCapability.legend`. An adapter that cannot realize a legend fails explicitly rather than omitting it.
- Consumed layout snapshots do not carry legend geometry, so adapters refuse legends together with a consumed layout.
- Legends are non-queryable in v1.
- Rich text and hatched handles are outside v1 and must be refused by producers.

Datoviz spaces label lines at 1.2 em and centres the handle on the label block. It checks the measured rectangles of a panel's legends and refuses overlapping legends.

### Figure title guide (`GSP-SCENE-017`)

`Scene.figure_title_guides` holds at most one `FigureTitleGuide`: a single title for the whole figure, drawn in a band the producer reserves above the panels.

| Field | Meaning |
|---|---|
| ID | Must not collide with scene entities. |
| text | One non-empty line of plain text. |
| band | A `NormalizedRenderTargetRect` in top-left render-target coordinates. |
| style | `FigureTitleGuideStyle`: optional logical-pixel font size, bold flag, optional straight RGBA color; `None` selects the backend theme. |
| `alignment` | Optional, keyword-only: left, centre (default) or right within the band. |

- The text is centred vertically in the band.
- The band must not intersect any panel allocation (shared edges are allowed), so panel guides keep their own reserves below it.
- The guide is not attached to a panel and is non-queryable.
- Figure image layers reject it like other guides.
- Backends that cannot draw the line inside the band fail explicitly.

## State relationships

A session checks these dependencies between accepted records:

| Dependency | Requirement |
|---|---|
| Resources | Must exist before any visual that references them is executed. |
| Views and transforms | Must be valid for the coordinate space of the visual that uses them. |
| Query inputs | Layout, view, and resource revisions that affect a query must participate in snapshot freshness checks. |

## Mutation ordering

Create entities in this dependency order:

resource → transform/view → visual/guide → attachment → frame

Within one atomic batch, a command may depend on an entity created by an earlier command of the same batch. A reference to an entity created by a later command is invalid in core GSP 0.2.

**Updates replace whole records (`GSP-SCENE-011`).** An update is validated as a complete replacement semantic record. Patch operations are not field-by-field backend mutations: an omitted field keeps its value only when the command schema explicitly defines patch semantics.

**Public IDs stay authoritative (`GSP-SCENE-012`).** A renderer may keep or rebuild its native objects. Identity, revision, ordering, query attribution, and diagnostics are still expressed through public semantic IDs.

## Optional figure image layers

The in-process extension `scene.figure_image_layers.v1` composites full-target RGBA images below or above the data panels of a scene.

### Layer records

`Scene.figure_layers` is a tuple of owned `FigureImageLayer` values (`GSP-SCENE-013`).

| Field | Requirement |
|---|---|
| ID | Unique; does not collide with other scene entities. |
| image | Positive uint8 `(H, W, 4)`; encoded sRGB, straight alpha, row zero at the top. |
| `FigureLayerPhase` | Underlay or overlay. |
| `order` | Integer. |

**Placement.** An explicit canvas size is required. Each image fills the resolved physical target at one source pixel per framebuffer pixel.

**Drawing order.** Underlays draw before all data panels and overlays after them. Within a phase, layers draw by ascending `order`; ties keep their tuple position.

**Effect on the rest of the scene.** A scene with figure layers:

- blends sRGB-encoded colour values, the older blending convention;
- clears data-panel backgrounds;
- suppresses implicit axes and their guide reserves;
- rejects semantic guides and View3D.

### Layer updates

`FigureLayerSession.update_figure_layers` (`GSP-SCENE-014`) validates the complete replacement and a required expected scene revision before it mutates the adapter.

- IDs, tuple order, phases, ordering and target dimensions cannot change.
- On success, layer storage and data visuals are kept, the accepted values are installed as owned copies, and the scene revision advances once.
- If execution fails partway, the renderer cannot be used again, including for capture, until it is closed or a fresh scene is rendered. Native rendering never resumes after a partial upload failure.

### Supported uses

<span id="profile-scope"></span>

The first, layer-only version of the extension supports:

| Use | Status |
|---|---|
| Offscreen PNG composition | Supported |
| Retained updates on the same target | Supported |
| Hosted use and resize | Requires the separate `scene.frame_updates.v1` extension below |
| Picking in layered scenes | Unsupported |
| Remote transport or command server | Not defined by this extension |

Backend objects returned by the adapter give direct native access only. They do not permit mutating a partially failed scene, or drawing it through GSP.

## Optional coordinated figure frames

The in-process extension `scene.frame_updates.v1` lets a producer prepare a complete new frame (views, plot geometry and RGBA layers) when the host navigates or resizes, and commit it as one scene revision.

### Frame preparation

`FrameUpdateSession.on_prepare_frame` registers one exclusive, synchronous preparation handler (`GSP-SCENE-015`). The handler receives a `FrameRequest` carrying:

- scene/base revision and base layout identity;
- a unique request ID and the source generation;
- the reason for the request;
- complete candidate views, canvas and layout.

The handler returns a complete `FrameUpdate` for that exact request, or `None` to cancel.

- Stale revisions and source generations are rejected, as are mutation from inside the handler and access from another thread.
- Synchronizing and rolling back any foreign source figure is the producer's responsibility.

### Frame commit

The whole frame is validated before any backend mutation (`GSP-SCENE-016`).

- While presentation is held, accepted views, plot geometry and RGBA layers become one scene revision.
- After a partial execution failure, or a failed external resize, presentation stays held and the revision does not advance. Recovery requires a new render or close.
- Updates with the same shape keep their resources. On resize, old sampled fields are retired only after their use has completed.
- A receipt identifies accepted state, not physical presentation.

### Refresh and hosting

- `refresh_frame` requires an expected revision and source generation and accepts optional complete views, canvas size and reason.
- `FrameUpdate.from_request` derives canonical transforms for optional synchronized views/plot rectangles.
- Layer and view identities and panel allocations cannot change; semantic guides remain unsupported.
- Hosted `display(scene, frame_preparer=prepare)` routes navigation and resize through the preparation handler. A separate `layout_provider` cannot also own layout.
- Subscriptions and source callbacks are released on close or replacement.

**Metrics.** This first version uses host logical canvas units and a uniform device scale; other metrics are rejected. Reference DPI stays fixed while device scale may change.

**Not covered:** general rollback, asynchronous composition, remote commands, and the Matplotlib extraction bridge.

### Frame outcomes

The optional `scene.frame_outcomes.v1` extension pairs the preparer with an `on_outcome` observer, registered through `FrameOutcomeSession.on_prepare_frame`.

| Outcome | Carries |
|---|---|
| committed | its receipt |
| cancelled | — |
| failed | its exception |

- Each invoked preparer receives exactly one terminal `FrameOutcome`. Failures during pre-commit validation do not notify.
- Notification runs while the coordinator is busy, before presentation resumes and before retired resize resources are released.
- A committed outcome establishes acceptance, not physical presentation.
- If the observer fails, presentation stays held. An existing failure is preserved and the observer error is noted; a fatal observer cancellation propagates.
- Hosted `display(frame_outcome=...)` requires a preparer and exposes the owned `frame_subscription`, which detaches both callbacks.

See ADR-0041.

## Geometry in canvas pixels

Optional extensions express parts of an object as canvas-pixel offsets from a DATA anchor, so its shape does not change under pan and zoom.

- Offsets are measured from the DATA anchor with positive Y up.
- Adapters scale the geometry to the framebuffer.
- A consumer must reject an unsupported extension before attempting to draw its unshifted counterpart.

| Extension | Carrier | Semantics |
|---|---|---|
| `segmentvisual.pixel_offset.v1` | `SegmentVisual` | Paired start and end offsets. |
| `primitivevisual.pixel_offset.v1` | `PrimitiveVisual.offsets_px` | Unindexed 2D triangle lists; each triangle has one common anchor, flat direct color and three offsets. Represents filled and outlined marker geometry. |
| `textvisual.box.v1`, `textvisual.arrow.v1` | `TextBox`, `TextArrow` on a single text run | Decoration is painted behind the label. The adapter measures text and keeps offsets in canvas pixels relative to the anchor. |

Example: two segment endpoints at the upper limit of an error bar with offsets (-4, 0) and (4, 0) draw an eight-pixel cap.

### Font roles

A host may advertise `textvisual.font.monospace.v1` or `textvisual.font.serif.v1` for additional generic font roles. Check the advertised roles before use.

Datoviz provides default and sans. With the native font API it can use embedded Source Code Pro for monospace and, when installed, Matplotlib’s DejaVu Serif font file for serif.
