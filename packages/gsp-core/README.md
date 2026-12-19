# gsp-core

Published on **19 December 2026** as part of the coordinated GSP **1.0.0a1**,
VisPy2 **2.0.0a1** and Datoviz **0.4.0rc4** release.

Describe a scientific figure independently of how it will be drawn. GSP stores the data, geometry, views and guides in a scene. A rendering session draws that scene in a window or exports it to a file.

This is the first Python alpha of [GSP](https://github.com/vispy/gsp). The package version is 1.0.0a1 and the protocol version is 0.2.

## Install

```console
python -m pip install "gsp-core==1.0.0a1"
```

Import the package as `gsp`. You can create and inspect scenes without a rendering backend. To draw them, install [gsp-datoviz](https://pypi.org/project/gsp-datoviz/) for Vulkan or [gsp-matplotlib](https://pypi.org/project/gsp-matplotlib/) for Matplotlib. Both adapters use the same core version.

If you want to make plots directly, start with [VisPy2](https://github.com/vispy/vispy2). If you are writing a producer or backend, see the [protocol specification](https://github.com/vispy/gsp/tree/v1.0.0a1/docs/specification).

## Detached stock marker batches

`StockMarkerBatchV1` in `gsp.protocol` owns DATA offsets, original source ordinals,
nominal pixel lengths and straight RGBA8 paint for one source artist revision. Its
six positional arguments are `id`, `positions`, `source_indices`, `nominal_sizes_px`,
`style`, `source_count`. Both `face_rgba8` and `edge_rgba8` are required keywords;
use `None` for an absent channel. Arrays have exact native float64, uint32 and
uint8 dtypes and become immutable byte-backed C-order snapshots. Source count
includes omitted rows and never determines an allocation size.

`StockMarkerStyleV1` binds one exact `StockMarkerProfile` to its geometry:

| Profile | Geometry before stroke | Face | Centered edge |
| --- | --- | --- | --- |
| `DISC` | Circle of nominal diameter d | Required | Optional |
| `OPEN_PLUS` | Union of two open axis strokes, length d, butt caps | Absent | Required |
| `TRIANGLE_ROUND` | Closed triangle with round joins | Required | Optional |
| `TRIANGLE_MITER` | Closed triangle with miter joins, limit 4 half-widths | Required | Optional |

The triangle's y-up unit vertices are `(0,.5), (-.5,-.5), (.5,-.5), (0,.5)`.
Only triangles rotate: quarter turns `0,1,2,3` mean up, left, down, right around
`StockMarkerOrigin.SOURCE_OFFSET`. Sizes multiply this path before the stroke.

For a stock disc, the face keeps radius d/2. With a positive full edge width w,
paint the face first, then the ring between radii abs(d−w)/2 and (d+w)/2.
At w=d the edge covers the center. For w>d the inner contour reopens.
At w>2d a gap separates the face from the ring. An absent edge contributes
no paint. Legacy inset markers and triangle joins retain their own geometry.

Full edge width is independent of nominal size and may exceed it; tiny positive
sizes and all-transparent paint remain present. Zero width requires an absent
edge. Antialiasing is always literal `True`. Paint follows attachment z-order and
stable attachment index, then source row order, then face before edge. `order`
is retained metadata and does not change that order.

The complete strict `gsp.stock_marker_batch.v1` dictionary codec always includes
both nullable channels and all defaults. Revision alone uses a canonical ASCII
unsigned decimal string. No legacy transport registers this new visual implicitly.

Stock batches attach to exact primary linear Cartesian `View2D` records with
DATA coordinates, matching panel/view, PLOT clipping and CHORD interpolation.
Transforms, scalar color bindings, projections and domain overrides are refused.
`stock_marker_required_capabilities(scene)` and
`negotiate_stock_marker_capabilities(scene, available)` check explicit profile and
2D paint-order capabilities, including hidden batches. They grant no provider,
query or legend support. A panel may contain a legend for other visuals.
A legend entry cannot link to a stock marker batch.

Use `prepare_stock_marker_replacement(scene, visual)` for complete revisions.
Every replacement, even identical content, requires a strictly greater uint63
revision. It preserves the visual slot and attachments, validates both old and
new state and returns a new scene without changing the old one. Source ordinals
belong to that revision, with no identity inferred across replacement tables.
The publisher must compare the original committed generation again before
publishing. Generic partial updates refuse changed stock batches; unrelated view
range updates can retain unchanged batches.

## Opt-in plot tracks and measured candidates

`PlotTrackLayoutV1` is a separate `Scene.panel_layout` authority. It stores a
scene-scoped ID and uint63 revision, a full-target normalized region, ordered rows
and columns, and cells with explicit stable source and panel IDs. Tracks use
`TrackKind.FIXED_PT`, `FIXED_LOGICAL_PX` or `WEIGHT`. Points use `value * dpi / 72`
in that order; logical pixels are never scaled by DPI. Remaining space is split
by weight. With no weights, unused width stays on the right and unused height
on top. Spans include every interior track; occupied slots cannot overlap.

All new records are frozen, slotted, recursively validated values. They accept
exact tuples and named records, plain integer fields and finite binary64 real
inputs. Normalized regions are copied defensively. Only layout intent has a
standalone dictionary codec: `plot_track_layout_to_dict` and
`plot_track_layout_from_dict`. It carries the tag `layout.panel.plot_tracks.v1`
and a canonical decimal string revision. Legacy scene transports remain separate.

`track_request_for_scene` in `gsp.scene` captures the current scene and view
identities, ordered range endpoints, target, optional title, supplied scene
revision, generation and per-view revisions. The initial scene profile has one
exact primary linear AUTO `View2D` per panel, default aspect parameters, and no
projection, twin domains, links, 3D, image layers, legend or colorbar guides.
Stock axis/text guides and one figure title may remain. Title bands exclude
plots and measured panels; they never shrink or rescale the source region.

`resolve_track_plots(request)` quantizes each shared logical boundary once using
`floor(edge + .5)`. `TrackTargetV1` maps the full logical target to an explicit
integral physical viewport. Physical edges use exact integer P038 arithmetic;
there is no extra device scale. The solver rejects collapsed tracks or gaps.
Boxes use top-left, y-down half-open edges.

`resolve_track_frame(request, measurements)` accepts one complete measurement
round numbered 1 through 8. External reserves already include all padding,
guides, outward paint and safety; each side rounds outward once. The result
contains ordered logical/physical plot and panel boxes, a separate title band,
and per-view row-major data-to-logical matrices. Forward, inverse and midpoint
checks must stay within a quarter logical pixel and a quarter physical pixel.
A bounded ULP certificate covers the complete data and inverse pixel intervals,
including separate arithmetic rounding and coefficient error, at the actual
anisotropic viewport scale. The solver conservatively refuses transforms whose
whole-interval precision cannot be certified, even when endpoint samples agree.
`validate_track_frame` recomputes every derived field and compares the entire
request. A resolved frame is an arithmetic candidate, with no renderer, query or
publication qualification.

`require_plot_track_support` requires exact explicit capability evidence for
`layout.plot_tracks.v1`. Ordinary explicit layouts are unchanged. Existing
explicit-only resolution, retained mutation and frame refresh refuse tracks.
`replace_plot_track_layout` accepts a complete same-ID intent only with an exact
expected revision and a strictly newer revision, preserving panel/source mapping
and unrelated scene content. It does not publish a scene or frame.

The offscreen adapters accept a bounded subset with four stock spines, a
single centered plain label per plot, hidden ticks and one figure title.
The native subset requires unit ranges, an untranslated target at device
scale one, one to seven logical pixel spine widths and at most four plots.
Only a qualifying provider may advertise the extension. Core defaults omit
it. Both adapters compare successive actual draw measurements, verify the
consumed transform and stage a whole replacement before publication.
A stale or failed candidate leaves the old frame available. These sessions
do not enable queries, live navigation or partial updates for plot tracks.
