# Scene model

The scene is session-owned semantic state assembled from accepted records. It is not a required Python object graph and does not contain backend handles.

## Identity

Every addressable protocol entity uses a non-empty validated identifier. References must resolve within the relevant session state. Missing, duplicate, stale, or wrong-kind references must produce deterministic validation errors.

### Identifier contract

| Rule | Requirement
|---|---|
| `GSP-SCENE-001` | An identifier is a non-empty Unicode string with no surrounding whitespace or control characters.
| `GSP-SCENE-002` | Identity comparison is exact code-point equality; implementations must not case-fold or normalize identifiers implicitly.
| `GSP-SCENE-003` | IDs are unique among simultaneously live entities of all core kinds unless a command schema explicitly defines a separate namespace.
| `GSP-SCENE-004` | References are session-local. Cross-session references are invalid even when their text matches. |

Colon-separated names such as `visual:temperature` are a recommended producer convention, not a semantic hierarchy.

## Ownership and lifetime

`GSP-SCENE-005`: the session owns accepted semantic records. A producer may reuse its local values, but subsequent local mutation must not change accepted state without an update command.

`GSP-SCENE-006`: deleting an entity that is still referenced is rejected unless the same atomic batch removes or replaces every dependent reference first. Shutdown releases all session-owned entities.

Each mutable entity has a monotonic revision. Creating establishes revision zero; each accepted semantic update increments it exactly once. Backend-internal rebuilds do not change semantic revision.

## Panels

A panel is a scene-scoped identity node that associates views, attachments, and guides. Besides its identity it carries one optional render hint, `msaa_samples` (`GSP-SCENE-060`). It does not own producer topology, allocation geometry, clipping, styling, hierarchy, or generic metadata. Outer allocation belongs to the scene layout intent; concrete geometry belongs to the resolved layout snapshot.

### Panel record

| Field | Type | Required | Default | Meaning
|---|---|---:|---|---|
| `id` | identifier | yes | — | Identity unique within the owning scene. |
| `msaa_samples` | integer, 1 or 4 | no | 1 | Multisample render hint for 2D or opaque View3D content (`GSP-SCENE-060`). |

The record is closed. Unknown fields are invalid. In particular, producer figure identity, allocation rectangles, clipping, hierarchy, background styling, and metadata are not panel fields.

`GSP-SCENE-007`: every scene contains one required `panel_layout`. Every panel is placed exactly once; missing, duplicate, and unknown panel references fail validation. Panel geometry is never stored as an unqualified backend rectangle.

## Views

`View2D` maps two-dimensional data domains into a panel. `View3D` combines a camera and projection with a panel. A visual in data coordinates requires the appropriate view; a visual already expressed in plot NDC does not acquire data meaning implicitly.

`GSP-SCENE-008`: a panel may have at most one active primary data view across all view roles in core GSP 0.2. Multiple overlay views and simultaneous View2D/View3D records on one panel are deferred; association is never inferred from creation order.

### Fixed data aspect

`GSP-SCENE-019`: a `View2D` with `aspect_policy=EQUAL` fixes its data aspect: one y data unit spans `data_aspect` (finite, positive; default 1) times the screen length of one x data unit. The adapter first resolves the available plot rectangle (panel allocation minus guide reserves). With `aspect_adjustable=BOX` the plot rectangle shrinks in exactly one dimension to the height/width ratio `data_aspect * |dy| / |dx|` and is placed in the available rectangle by `aspect_anchor`, the fractions of the slack taken from the left and from the top (`(0.5, 0.5)` centres it); guides follow the shrunk plot. With `aspect_adjustable=DATALIM` the plot rectangle is kept and exactly one axis range is expanded about its centre, never shrinking either requested range and keeping its orientation; the shown (effective) limits are what navigation, snapshots and queries start from. `fixed_aspect_plot_rect` and `fixed_aspect_view_limits` in `gsp.protocol` are the normative resolvers. Zooming a fixed-aspect view uses one uniform factor, so navigation keeps the aspect and the box shape. `AUTO` views must keep the default aspect fields. Adapters advertise `LayoutCapability.view2d_fixed_aspect`: `native` keeps the constraint live through resize; `adapted` resolves it once at render and reports a diagnostic; adapters refuse fixed-aspect views they cannot realize, including with consumed layout snapshots and figure layers. Linear scales only; box aspect independent of the data limits is not part of this contract.

`GSP-SCENE-021`: `Scene.view2d_links` holds `View2DLink` values (unique `id`, at least two distinct `view_ids` naming `View2D`s, one `dimension` x or y). Linked views show the same range in that dimension: the scene must start with equal `x_range` (or `y_range`) across each link, a view belongs to at most one link per dimension, and figure layers cannot be linked. Fixed data aspect requires two links (X and Y) with identical membership, all members unprojected with BOX adjustment and no separate box aspect. Uniform zoom and pan preserve each member’s scaled data ratio as both ranges propagate together. When navigation changes the linked range of one view, adapters apply the same range to every other view of the link and leave their other dimension unchanged; `linked_view2d_updates` in `gsp.protocol` is the normative resolver. Links never change ticks, tick labels or guides of the linked views. Adapters advertise `LayoutCapability.view2d_links` (`native` or `unsupported`) and refuse links they cannot keep, including with consumed layout snapshots.

## Visuals

A visual is a semantic family, not a backend draw call. Accepted families are points, pixels, spheres, vectors, bounded primitives, markers, segments, paths, images, text, and triangle meshes. Each declares its coordinate space, geometry, styling inputs, and referenced resources explicitly. DATA-space three-dimensional spheres and vectors require an explicit `View3D`; vector scale and anchor are resolved to canonical endpoints before backend lowering. Primitive topology and optional public indices remain semantic records and never expose raw backend draw state. Two-dimensional DATA text requires `View2D`, while NDC text is viewless. Three-dimensional text requires DATA coordinates and `View3D`, rejects 2D visual transforms, and participates as ordered screen-facing overlay text rather than depth-occluded geometry.

### Visual attachment

| Field | Type | Required | Default | Meaning
|---|---|---:|---|---|
| `visual_id` | visual identifier | yes | — | Attached visual.
| `panel_id` | panel identifier | yes | — | Presentation/query panel.
| `view_id` | view identifier or null | conditional | null | Required for DATA-space visuals.
| `z_order` | signed integer | no | 0 | Ordering among contributions where depth semantics do not override it.
| `visible` | boolean | no | true | Semantic participation flag. |

`GSP-SCENE-009`: every rendered visual has exactly one explicit attachment in core GSP 0.2. DATA visuals name the dimensionally correct view; NDC visuals use a null `view_id`. Multi-attachment visuals are deferred. Attachment visibility, cross-visual ordering, and clipping take precedence over visual-family-local primitive ordering.

## Guides

Guides express semantic annotation intent:

- `AxisGuide` defines an axis dimension, side, label, tick intent, grid intent, and style.
- `PanelTextGuide` defines panel-level text roles such as a title.
- `ColorbarGuide` represents the display of a scalar color scale.
- `LegendGuide` lists labelled entries describing plotted visuals of one panel (`guide.legend.v1`).
- `FigureTitleGuide` is one figure-level title above all panels (`Scene.figure_title_guides`).

Guides are not pre-rendered decorations. Query geometry and exact layout require separate backend capabilities.

### Axis and colorbar label position

`AxisGuide.label_position` and `ColorbarGuide.label_position` use the shared
`GuideLabelPosition` enum. The optional JSON field accepts `"start"`, `"center"` (default
when omitted), or `"end"`. On a horizontal axis or ramp these mean left, center and right.
On a vertical one they mean bottom, center and top. Reversing the scale leaves these
physical positions unchanged. The field affects only the label, independently of guide
side, tick labels and markup. Polar and 3D guides retain their own contracts.

The `guide.label_position.v1` extension covers both guide families. Matplotlib uses stock
label locations. Datoviz requires the matching setter for each endpoint request and
advertises the extension only with both setters. Center needs neither setter. Browser
scene-call export refuses endpoints before loading the runtime. Existing restrictions
on colorbar export still apply. Retained view changes preserve the position. Changing
guide intent in a retained 2D transaction still requires a new scene.

### Vertical colorbar title direction

`ColorbarGuide.title_direction` defaults to `forward`. Forward titles read left-to-right
on horizontal bars and bottom-to-top on vertical bars. A `reverse` title reads top-to-bottom
and requires a vertical bar and the `guide.colorbar_title_direction.v1` extension.
Physical start and end stay at the bottom and top on both sides, including inverted ramps.
The direction changes the glyph-local anchor and angle together. It does not change scalar
readings. A direction change requires a new scene or a validated color-scene replacement.

Forward titles keep the 0.1 or 0.2 colorbar encoding. A reverse title uses
`gsp.colorbar@0.3` with a required `title_direction` and an explicit capability list.
The list includes the color-plan capability first when the payload has a color-plan body.
Readers must reject unsupported versions and incompatible capability lists.

### Guide common fields

| Field | Type | Required | Meaning
|---|---|---:|---|
| `id` | identifier | yes | Guide identity.
| `panel_id` | panel identifier | yes | Owning panel.
| `visible` | boolean | no | Defaults true.
| `style` | typed guide-style record | no | Logical-pixel and RGBA styling only. |

`GSP-SCENE-010`: guides participate in layout and queries only when the corresponding capability is advertised. Rendering an axis line does not imply tick-label layout or guide-query support.

`GSP-SCENE-020`: `AxisGuide.tick_marks_visible` and `AxisGuide.tick_labels_visible` (both default true) hide tick marks or tick labels of a visible axis independently; the spine, axis label and grid are unchanged. Hidden tick labels take no guide reserve, so the axis label, if any, follows the tick marks. Adapters advertise `AxisProviderCapability.supports_tick_visibility` and refuse hidden tick marks or labels they cannot realize, including with consumed layouts.

`GSP-SCENE-022`: `PanelTextGuide.alignment` (`center` by default, `left` or `right`) places a title over the plot rectangle: centred, or with its left (right) edge on the plot rectangle's left (right) edge, on the same title band. Adapters realize at most one title per alignment on a panel, advertise `GuideLayoutCapability.panel_text_title_alignment` and refuse alignments they cannot realize, including with consumed layouts. Title text may contain `\n` line breaks (not `\r`): lines stack upward from the single-line baseline position at 1.2 × the font size, each aligned like the title, and the title band grows to fit them; adapters that cannot realize multi-line titles refuse them.

`GSP-SCENE-023`: `CoordinateSpace.AXES` places a 2D `TextVisual` at fractions of the attached `View2D` plot rectangle: `(0, 0)` is its bottom-left corner and `(1, 1)` its top-right corner, independent of the view ranges, so labels stay fixed relative to the plot under navigation and resize. Text offsets, anchors and rotation apply as in data space. Version 1 accepts only 2D `TextVisual` with a `View2D` attachment and no visual transform; scene validation refuses other uses. Adapters advertise `LayoutCapability.axes_text` and refuse AXES text they cannot realize. Explicit `panel` clipping follows `GSP-SCENE-026`. Under the default `plot` scope, version 1 leaves AXES glyph overflow backend-dependent. Matplotlib clips to the plot and Datoviz clips to the panel.

`GSP-SCENE-024`: `View2D.box_aspect` (finite, positive, or `None`) fixes the plot rectangle's height/width ratio independently of the view ranges (Matplotlib `set_box_aspect`). The rectangle is the largest one with that ratio inside the guide-fitted plot rectangle, placed by `aspect_anchor` (`plot_box_ratio`, `fixed_aspect_plot_rect`). It combines with a `DATALIM` fixed data aspect (limits expand against the shrunk box) and is refused with a `BOX` fixed data aspect. Navigation and view links do not change the box. Adapters advertise `LayoutCapability.view2d_box_aspect` (`native` when it stays live on resize, `adapted` when resolved at render) and refuse it with consumed layouts or figure layers.

`GSP-SCENE-025`: `AxisGuide.tick_label_rotation_rad` (finite, default 0, x guides only) rotates the bottom x tick labels counter-clockwise. Each rotated label's axis-aligned bounding box hangs below the tick (its top edge on the tick-label line) with the edge given by `rotated_tick_label_anchor` on the tick: centred within 10° of 0° or 180° and within 5° of ±90°, otherwise the right edge for labels rising to the right (0° to 85°, 190° to 265°) and the left edge for the others. This is Matplotlib's `rotation_mode="xtick"`. With `tick_label_rotation_centered=True`, the rotated box stays horizontally centered on the tick at every angle, as with Matplotlib's default rotation mode and centered alignment. The bottom guide reserve grows to the tallest rotated box and the axis label moves below it. Adapters advertise `AxisProviderCapability.supports_tick_label_rotation` and refuse rotations they cannot realize, including with consumed layouts. Primary top x labels require the additional `supports_top_tick_label_rotation` capability (default false). They retain the same angle, with their bottom edge on the reading line above the plot. The horizontal anchor mirrors left and right and preserves center. The top reserve grows to include the rotated height before the axis label and title.

`GSP-SCENE-026`: A `VisualAttachment` with `clip_scope=panel` clips glyphs to the panel rectangle, including its guide reserves. This requires a 2D `TextVisual` on a `View2D` and adapter-resolved layout. DATA anchors follow navigation and require `LayoutCapability.panel_clip_text`. AXES anchors stay at the same plot fractions through navigation, track the plot rectangle through layout changes and require both `axes_text` and `panel_clip_axes_text`. The latter defaults to false when absent. Clipping does not change the anchor or the default `plot` scope. `gsp.scene.is_panel_clippable_text` defines structural eligibility. Adapters refuse other attachments, missing capabilities and unsupported layouts.

`GSP-SCENE-028`: `AxisGuideStyle.grid_dash`, `spine_dash` and `tick_dash` (each a `StrokeDash` or null, default null) dash the guide's grid lines, axis line (spine) and tick marks with the `GSP-VIS-022` rules. Each grid line, spine and tick mark is its own subpath, and guide dashes have butt ends. Horizontal lines (y grid lines, the x spine) start at the plot rectangle's left edge and vertical lines (x grid lines, the y spine) at its bottom edge, whatever the axis direction, as in Matplotlib; tick marks start at the spine. The pattern therefore stays fixed on screen while ticks move under navigation, and navigation never changes dash lengths. Null keeps today's solid guides; tick selection, reserves, colours and widths are unchanged. Adapters advertise `AxisProviderCapability.supports_grid_dash`, `supports_spine_dash` and `supports_tick_dash` and refuse dashes they cannot realize, including with consumed layouts. Matplotlib realizes grid and spine dashes and refuses tick dashes (its tick marks are markers).

`GSP-SCENE-029`: `View2D.x_scale` and `y_scale` (each an `AxisScale`, default linear) apply a separable, strictly monotone function per axis to DATA coordinates before the view's affine mapping (contract C-SCALE). `AxisScale.kind` is `linear`, `log` (with `base` > 1 and `nonpositive` `clip` or `mask`) or `symlog` (with `base`, `linthresh` and `linscale`); fields that do not apply to the kind keep their defaults, so equal scales compare equal. The reference functions are Matplotlib 3.11's `LogTransform` and `SymmetricalLogTransform`: log uses log-`base` units, `clip` maps `x <= 0` to -1000 and `mask` maps it to NaN, which breaks a path run like any non-finite row. Adapters may evaluate a log in another base when their affine stage absorbs the factor; the clip sentinel scales with it (`-1000 * log10(base)` in log10 units). View ranges, tick values and visual positions stay in DATA units and producers never pre-transform data. A log view needs positive range endpoints (`GSP_VIEW2D_SCALE_DOMAIN`). The resolved `data_to_screen_transform` is the affine part, applied to scaled coordinates, and `ResolvedPanelLayout` carries the scales. Pan, zoom and fixed data aspects work in scaled space, so they are multiplicative on log axes, as in Matplotlib. Linked dimensions must share one scale (`GSP_VIEW2D_LINK_SCALE_MISMATCH`). Version 1 refuses `auto-linear-nice-v0` ticks on a nonlinear axis; producers send explicit ticks or, on a log axis, `GSP-SCENE-030` automatic log ticks and, on a symlog axis, `GSP-SCENE-034` automatic symlog ticks. Adapters advertise `LayoutCapability.view2d_scales` with `view2d.scale.log.v1` and `view2d.scale.symlog.v1` (`view2d_scale_capabilities` lists what a scene needs) and refuse a scale they cannot realize instead of drawing it linear.

`GSP-SCENE-030`: `TickSpecKind.AUTO_LOG_V1` (`auto-log-v1`, built with `TickSpec.auto_log()`) places automatic ticks on a log axis, and only there (`GSP_VIEW2D_UNSUPPORTED_SCALE` on other scales). The reference is Matplotlib 3.11's `LogLocator.tick_values` in non-classic mode: major ticks at whole decades `base**k` thinned by its stride rule, so the ticks stay regularly spaced and the labels never crowd. `target_count` is Matplotlib's `numticks`: null requests `clip(tick_space, 2, 9)`, where `tick_space = floor(axis length / (tick label font size x 3))` on x and `x 2` on y (`Axis.get_tick_space`, `log_tick_space`); an integer fixes the count. Major labels are Matplotlib's `LogFormatterSciNotation` text in Unicode, `10⁻³` and `2⁵` (`log_tick_label`), one renderer for imported and regenerated labels. `TickSpec.minor_visible` (default false, defined only for `auto-log-v1` in this version) adds unlabelled minor ticks at `2..base-1` times each decade when the major stride is one decade, fewer than ten decades are in view and `base >= 3`, as `LogLocator(subs='auto')`. Version 1 draws no minor ticks where Matplotlib switches its minor locator to `AutoLocator` (at most one major or minor tick in view) and labels no minor tick (Matplotlib labels minor ticks when the view spans about one decade or less); producers that import a figure in either state refuse it. Ticks regenerate from the current view under navigation; resolved values stay in DATA units (`ResolvedTicks.minor_values`). Tick and minor tick sizes come from the backend theme unless styled. Adapters advertise `AxisProviderCapability.supports_auto_log_ticks` and `supports_minor_ticks` and refuse what they cannot realize; the Matplotlib reference draws the resolved ticks with its own log scale. Other tick kinds draw only the `GSP-SCENE-034` minor ticks they request, so a reference renderer removes the minor ticks its log or symlog scale would add.

`GSP-SCENE-031`: In a panel with a `View2D` and no `View3D`, visuals composite in painter order: ascending `VisualAttachment.z_order`, then position in `Scene.attachments` (the order `Scene.visuals_for_panel` returns), each drawn source-over onto the result of the ones before it. The order holds for opaque and translucent visuals alike: an opaque visual after a translucent one covers it, a translucent one after an opaque one tints it, and neither alpha nor a DATA z coordinate reorders them. The requirement orders visuals among themselves only: how they stack against the panel background and generated guides is outside it (Datoviz keeps background and grid below every visual unless an axis guide sets `grid_z_order` (`GSP-SCENE-037`), and ticks, labels and spines above), and overlay text keeps its own z-ordered phase. Blending uses the target's colour pipeline (gsp-datoviz selects legacy sRGB-encoded blending for imported 2D, the Agg convention). Adapters that guarantee this order for every visual family they accept on such a panel advertise the extension `scene.paint_order_2d.v1` (`SCENE_PAINT_ORDER_2D_CAPABILITY`). A producer whose output depends on it (for example a translucent visual below an opaque one) checks the extension and refuses with `GSP_VIEW2D_PAINT_ORDER_UNSUPPORTED` instead of rendering a different stacking. The capability says nothing about antialiasing, multisampling or picking of overlapping translucent content.

`GSP-SCENE-060`: `Panel.msaa_samples` (1 or 4, default 1; an absent field means 1) asks for that many samples per pixel when the panel's 2D painter-order content (`GSP-SCENE-031`) or opaque View3D content is rasterized, so fill and line edges get fractional coverage. It is a quality hint (contract C-ALPHA). It never changes which visuals draw, their order, their colours or the blending, and alpha-to-coverage stays off. Adapters that rasterize such a panel with 4 samples advertise the extension `panel.msaa.v1` (`PANEL_MSAA_CAPABILITY`). An adapter that cannot honour a 4-sample request renders the panel single-sample and reports the declared adaptation `panel_msaa_single_sample` (`PANEL_MSAA_ADAPTATION`) with the panel and the reason; it does not refuse the scene for it. For View3D, the adapter requires `DVZ_MSAA_SCOPE_OPAQUE`; SOURCE paint order is required only for 2D. Translucent 3D colours, including weighted blended meshes, render single-sample with the adaptation because the native transparent pass does not support MSAA. The adapter also declines unresolved scalar-colour opacity rather than assuming it is opaque. Analytic edge coverage of an opaque stroke does not count as authored transparency. gsp-datoviz advertises the extension when `dvz_msaa_supported_scopes()` includes SOURCE or OPAQUE support with the checked descriptor ABI. Each panel requires its own scope: an older opaque-only runtime cannot honour a 2D SOURCE request and reports the adaptation for that panel. The extension states what the runtime supports, not what a given figure gets: the device behind the view that draws the figure may allow fewer samples. gsp-datoviz therefore reads `dvz_view_capabilities` for each view it creates (capture or `show()`) and requests 4 samples only when that view reports a `max_color_sample_count` of at least 4. If the view reports fewer samples, or its capabilities cannot be read, the panel renders single-sample and the session reports `panel_msaa_single_sample` naming the view and the reason. Because views are created lazily, a producer that wants to know whether a figure was multisampled must read the session diagnostics after capture or `show()`, not only the extension. The Matplotlib reference keeps Agg's analytic antialiasing, draws triangle fills without edge antialiasing so shared edges do not seam, and does not advertise the extension.

`GSP-SCENE-032`: `AxisGuideStyle.tick_direction` (`TickDirection`, default `out`) sets which side of the axis line the guide's major and minor tick marks extend to: `out` away from the plot (Matplotlib's default), `in` into the plot, `inout` half on each side. Outward tick extents take guide reserve, so tick labels and the axis label follow the tick ends. Tick lengths, widths, colours and dashes are unchanged. Adapters advertise `AxisProviderCapability.supports_tick_direction`; an adapter without it draws its theme's direction and reports that adaptation. Datoviz runtimes before the native tick-direction style draw every tick inward and report `axis_tick_direction_adapted`.

`GSP-SCENE-033`: `Scene.background_rgba` (four finite values in [0, 1], opaque, default white) is painted behind every panel, guide and gap between panels, like a Matplotlib figure face. Panels have no face of their own: a producer that wants a different plot-area colour adds a viewless NDC triangle fill below its visuals (NDC spans the plot rectangle). Adapters realize it or refuse the scene; retained updates cannot change it.

`GSP-SCENE-034`: `TickSpec.minor` (a `MinorTickSpec`, default none) adds unlabelled minor ticks to an axis guide whose ticks are not `auto-log-v1` (which keeps `minor_visible`; a spec sets one or the other). `MinorTickKind.AUTO_LINEAR_V1` (`auto-linear-v1`, with `auto-linear-nice-v0` or explicit majors on a linear axis) is Matplotlib 3.11's `AutoMinorLocator(n)`: the step between the first two major ticks (explicit ones as given, automatic ones as the backend generates them) divided into `divisions` parts, 1 to 100, where null is `n='auto'` (5 when the step mantissa is 1, 2.5, 5 or 10, else 4), on the lattice through the first major tick across the whole view. `MinorTickKind.AUTO_SYMLOG_V1` (`auto-symlog-v1`, with `auto-symlog-v1` majors) multiplies each major decade by 1 to 16 positive `subs` (not the Matplotlib default `(1,)`, which places none). `MinorTickKind.EXPLICIT` lists 1 to 128 static DATA positions (`FixedLocator`), with any tick kind that has majors. As `Axis.get_minorticklocs`, a minor tick within 1e-5 of the scaled view span of a major tick is not drawn, nor is one outside the view; automatic minor ticks regenerate from the current view under navigation, explicit ones stay where they are (`resolve_minor_ticks`, `ResolvedTicks.minor_values`). `TickSpecKind.AUTO_SYMLOG_V1` (`auto-symlog-v1`, built with `TickSpec.auto_symlog()`, only on a symlog axis, `target_count` null) places Matplotlib 3.11's `SymmetricalLogLocator` majors (`numticks` 15) labelled as `LogFormatterSciNotation` in Unicode: `0`, decades `10²` and `-10²`, and `1.5×10⁰` for the endpoints of a view inside the linear region (`symlog_tick_values`, `symlog_tick_label`). Adapters advertise `AxisProviderCapability.supports_auto_symlog_ticks` and the `minor_tick_kinds` they place. An adapter that draws at most a fixed number of minor ticks per axis refuses an initial view that needs more (`GSP_AXIS_MINOR_TICKS_OVERFLOW`) instead of drawing a subset; Datoviz draws at most 128 and none while a navigated view needs more. Minor tick labels and minor grid lines are not part of this version.

`GSP-SCENE-035`: `AxisGuideStyle.minor_tick_length_px` and `minor_tick_width_px` (logical px, non-negative) size minor tick marks, and `tick_rgba` and `minor_tick_rgba` (straight RGBA in [0, 1]) colour major and minor tick marks. `grid_rgba` colours the guide's grid lines (alpha included, like a Matplotlib grid alpha), `spine_rgba` its axis line, and `spine_width_px` (logical px, non-negative) sets the axis line width. Null keeps the backend theme. Tick labels and axis labels keep their own colours. Adapters advertise `AxisProviderCapability.supports_minor_tick_style`, `supports_tick_colors` and `supports_grid_spine_style` and refuse a style they cannot realize.

`GSP-SCENE-036`: `AxisGuideStyle.tick_label_rgba` and `axis_label_rgba` (straight RGBA in [0, 1]) colour the guide's tick labels and its axis label, and `PanelTextGuideStyle.title_rgba` colours a panel title; null keeps the backend theme. `AxisGuide.minor_grid_visible` draws grid lines at the minor ticks and needs `tick_spec.minor`. `minor_grid_rgba`, `minor_grid_width_px` (logical px, non-negative) and `minor_grid_dash` style those lines; null keeps the backend theme. Adapters advertise `AxisProviderCapability.supports_label_colors` and `supports_minor_grid` and refuse a style they cannot realize.

`GSP-SCENE-037`: `AxisGuide.grid_z_order` (integer or null, default null) places the guide's grid lines in the `GSP-SCENE-031` painter order of its panel: after every attachment with `z_order` less than or equal to it and before every attachment with a greater `z_order`. Null keeps the grid below every visual. It moves the grid lines only; tick marks, tick labels, the axis label and the spine are outside it. An x and a y grid at the same value draw x first, and the grids of twin and secondary guides (`ARCH-AXES-2`) draw after both, in the order their axes are added. It applies to 2D panels with a `View2D` and no `View3D` (otherwise `GSP_VIEW2D_GRID_ORDER_UNSUPPORTED`), has no effect when the guide draws no grid lines (neither `grid_visible` nor `minor_grid_visible`), and the minor grid (`GSP-SCENE-036`) shares it, also when it is drawn without the major grid. Adapters advertise `AxisProviderCapability.supports_grid_z_order` and refuse a non-null value they cannot realize.

On a Datoviz runtime without ordered grid paint, a non-null cut is accepted only
when every attachment in that panel has a greater `z_order`. The grids then keep
their default position below the data, and diagnostics report
`grid_order_equivalent_below`, the received guide cut and
`supports_grid_z_order=False`. A cut that would put a grid above any attachment is
refused with `GSP_VIEW2D_GRID_ORDER_UNSUPPORTED`. A runtime that applies the cut
reports `grid_order_applied`, the guide cut and its capability value.

### Legend guides

`GSP-SCENE-018`: the `guide.legend.v1` contract adds `Scene.legend_guides`, a tuple of
`LegendGuide` values with unique IDs. A legend belongs to one panel and holds at least one
`LegendEntry`, displayed top to bottom in tuple order. Each entry has a non-empty
label, a `LegendHandle` and `linked_visual_ids` naming visuals attached to the same panel; the
links record which plotted visuals the entry describes and never change how those visuals render.
Plain labels can contain multiple nonempty lines. Datoviz spaces them at 1.2 em
and centres the handle on the block. Multiline math text is unsupported.
A panel can have multiple legends. Datoviz checks their measured rectangles
and refuses overlapping legends.

| Handle kind | Drawn in the handle box |
|---|---|
| `line` | A horizontal stroke across the box with `rgba`, `width_px` and `cap` (caps extend past the box as stroke caps do), plus an optional centred `LegendMarker`. |
| `patch` | The box filled with `rgba` and stroked with `edge_rgba`/`edge_width_px`. |
| `marker` | Only the centred `LegendMarker`; marker strokes follow `GSP-VIS-008`. |

By default the legend box is placed inside the panel's plot rectangle at one of ten
`LegendLocation` values, inset by `border_axes_pad_px` from the plot edges the location names.
An optional `anchor=(x, y)` replaces the plot rectangle with a point for placement.
Fractions run from the left and top of the plot. A legend may extend into a reserved
margin if the complete frame and shadow fit in its panel.
A line sample can carry up to eight ordered solid strokes behind its line and marker.
Each stroke uses reference canvas pixel offsets from the handle centre (+Y up), a positive
width, RGBA and cap. The strokes scale with the canvas and may extend beyond the sample box.
This supports samples such as uncertainty intervals with horizontal and vertical caps.

Labels and titles inherit `LegendGuide.text_rgba`. An entry can override its label colour
with `LegendEntry.text_rgba`. A titled guide can override its title colour with
`LegendGuide.title_rgba`. Both overrides default to `None` and leave handle colours unchanged.

Inside the box: `border_pad_px` padding, an optional centred single-line title, then one row per
entry separated by `label_spacing_px`; each row holds a `handle_length_px` x `handle_height_px`
handle box, a `handle_text_pad_px` gap and the left-aligned label. `LegendFrame` gives the
background, border and corner radius. An optional positive `shadow_offset_px` on a visible
frame paints a copy immediately behind it, shifted right and down by that distance. The copy
uses the same radius and border width. Both its fill and stroke use 30% of the frame face RGB
with alpha 0.5. Zero (the default) disables the shadow. Sizes are canvas pixels at the reference canvas size and
scale with the canvas like stroke widths. Text measurement uses the backend font, so box widths
may differ between backends; layout-strict equality is not claimed. Legends are non-queryable in
v1. Rich text and hatched handles are outside v1 and must be
refused by producers. Backends report legend support through
`GuideLayoutCapability.legend`; an adapter that cannot realize a legend fails explicitly rather
than omitting it. Consumed layout snapshots do not carry legend geometry, so adapters refuse
legends together with a consumed layout.

`GSP-SCENE-027`: `LegendLayout.columns` (int, at least 1, default 1) and
`LegendLayout.column_spacing_px` (non-negative) lay the entries out in columns. Entries keep
their tuple order and fill the columns one after another; with `n` entries and `c` columns the
first `n % c` columns hold `n // c + 1` entries, the others `n // c`, and empty columns are
dropped. Columns are top-aligned, each as wide as its widest row (handle box, gap and label), and
separated by `column_spacing_px`. The title stays centred over the whole box. With one column
the layout is the single-column layout above.

`GSP-SCENE-017`: `Scene.figure_title_guides` holds at most one `FigureTitleGuide`:
an ID, one non-empty line of plain text, a `NormalizedRenderTargetRect` band in
top-left render-target coordinates and a `FigureTitleGuideStyle` (optional
logical-pixel font size, bold flag, optional straight RGBA color; `None` selects
the backend theme). It is not attached to a panel and is non-queryable. The text
is centred vertically. The optional keyword-only `alignment` selects left,
centre (default) or right alignment within the band. The producer reserves the
band: it must not intersect any panel allocation (shared edges are allowed), so
panel guides keep their own reserves below it. The guide ID must not collide
with scene entities, and figure image layers reject it like other guides.
Backends that cannot draw the line inside the band fail explicitly.

## State relationships

Resources must exist before visuals that reference them are executed. Views and transforms used by a visual must be valid for its coordinate space. Layout, view, and resource revisions that affect a query must participate in snapshot freshness checks.

## Mutation ordering

The dependency order for creation is resource → transform/view → visual/guide → attachment → frame. Commands in one atomic batch may establish dependencies earlier in that batch. Forward references to later commands are invalid in core GSP 0.2.

`GSP-SCENE-011`: an update validates the complete replacement semantic record. Patch operations are not field-by-field backend mutations; omitted fields retain their value only when the command schema explicitly defines patch semantics.

`GSP-SCENE-012`: a renderer may retain or rebuild native objects, but identity, revision, ordering, query attribution, and diagnostics remain expressed through public semantic IDs.

## Optional figure image layers

`GSP-SCENE-013`: the in-process `scene.figure_image_layers.v1` extension adds
`Scene.figure_layers`, a tuple of owned `FigureImageLayer` values. Each value has
an ID, positive uint8 `(H, W, 4)` image, `FigureLayerPhase` and integer `order`.
Pixels use encoded sRGB and straight alpha with row zero at the top, filling the
resolved physical target at one source pixel per framebuffer pixel. An explicit
canvas size is required. IDs are unique and do not collide with other scene
entities. Underlays draw before all data panels and overlays after them; order
is ascending within a phase and stable by tuple position for ties. This profile
uses legacy sRGB blending, clears data-panel backgrounds and suppresses implicit
axes/reserves. Semantic guides and View3D are rejected.

`GSP-SCENE-014`: `FigureLayerSession.update_figure_layers` validates the complete
replacement and required expected scene revision before mutating an adapter.
IDs, tuple order, phases, ordering and target dimensions stay fixed. Success
preserves layer storage and data visuals, installs owned accepted values and
advances the scene revision once. Partial execution failure blocks further use
of that renderer, including capture, until close or a fresh scene render. It
never resumes native rendering after a partial upload failure.

The layer-only v1 profile supports offscreen PNG composition and same-target
retained updates. Hosted use and resize require the separate frame-update
extension below; layered-scene picking remains unsupported.
Returned backend objects are escape hatches, not permission to mutate
or draw a partially failed scene through GSP. This extension adds no remote
transport or command-server contract.

## Optional coordinated figure frames

`GSP-SCENE-015`: `scene.frame_updates.v1` adds an exclusive synchronous preparation
handler through `FrameUpdateSession.on_prepare_frame`. A `FrameRequest` carries
scene/base revision, base layout identity, unique request ID, source generation,
reason and complete candidate views/canvas/layout. The handler returns a complete
`FrameUpdate` for that exact request or cancels with `None`. Stale revisions and
source generations, reentrant mutation and cross-thread access are rejected.
The producer owns synchronization/rollback of any foreign source figure.

`GSP-SCENE-016`: complete frame preflight precedes backend mutation. Accepted
views, plot geometry and RGBA layers become one scene revision while drawing is
held; a partial execution failure stays held without advancing the revision.
Same-shape updates preserve resources and resize retires old sampled fields only
after completed use. A failed external resize also stays held. Recovery uses a
new render or close. Receipts identify accepted state, not physical presentation.

`refresh_frame` requires an expected revision and source generation and accepts
optional complete views, canvas size and reason. `FrameUpdate.from_request`
derives canonical transforms for optional synchronized views/plot rectangles.
Layer/view identities and panel allocations stay fixed; semantic guides remain
unsupported. Hosted `display(scene, frame_preparer=prepare)` uses this boundary
for navigation and resize. A separate `layout_provider` cannot also own layout.
Subscriptions and source callbacks are released on close/replacement.

The first profile uses host logical canvas units and uniform device scale;
unsupported metrics are rejected. Reference DPI stays fixed while device scale
may change. This is an in-process extension, not general rollback, asynchronous
composition, remote commands or the Matplotlib extraction bridge.

The optional `scene.frame_outcomes.v1` extension adds a paired `on_outcome`
observer through `FrameOutcomeSession.on_prepare_frame`. Each invoked preparer
receives one terminal `FrameOutcome`: committed with its receipt, cancelled, or
failed with its exception. Preflight failures do not notify. Notification runs
while the coordinator is busy, before presentation resumes or retired resize
resources are released. Committed outcomes establish acceptance, not physical
presentation. Observer failures hold presentation; an existing failure is
preserved with the observer error noted (fatal observer cancellation propagates).
Hosted `display(frame_outcome=...)` requires a preparer and exposes the owned
`frame_subscription` for detaching both callbacks. See ADR-0041.


## Geometry in canvas pixels

An optional set of canvas-pixel offsets keeps the shape of an object independent
of pan and zoom. All offsets are measured from a DATA anchor with positive Y up.
Adapters scale the geometry to the framebuffer. A consumer must reject an
unsupported extension before attempting to draw its unshifted counterpart.

- `segmentvisual.pixel_offset.v1` uses paired start and end offsets on a
  `SegmentVisual`. For example, two endpoints at the upper limit of an error bar
  with offsets (-4, 0) and (4, 0) draw an eight-pixel cap.
- `primitivevisual.pixel_offset.v1` uses `PrimitiveVisual.offsets_px` on unindexed
  2D triangle lists. Each triangle has one common anchor, flat direct color and
  three offsets. This represents filled and outlined marker geometry.
- `textvisual.box.v1` and `textvisual.arrow.v1` add `TextBox` and `TextArrow`
  to a single text run. Decoration is painted behind the label. The adapter
  measures text and keeps offsets in canvas pixels relative to the anchor.
  A host may advertise `textvisual.font.monospace.v1` or `textvisual.font.serif.v1`
  for additional generic font roles. Datoviz provides default and sans. With the native font API it can use
  embedded Source Code Pro for monospace and, when installed, Matplotlib’s
  DejaVu Serif font file for serif. Check the advertised roles before use.
