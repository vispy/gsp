# gsp-core

Backend-independent GSP semantic records, capabilities, diagnostics, discovery, and sessions.

`gsp-core` is the protocol-only foundation of GSP. It imports as `gsp`, depends on no rendering
backend, and discovers optional providers lazily through entry-point metadata.

The package is an unpublished 0.2 alpha candidate. See the
[GSP repository](https://github.com/vispy/gsp) for the canonical specification, conformance
fixtures, qualification evidence, and release status.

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
query or legend support.

Use `prepare_stock_marker_replacement(scene, visual)` for complete revisions.
Every replacement, even identical content, requires a strictly greater uint63
revision. It preserves the visual slot and attachments, validates both old and
new state and returns a new scene without changing the old one. Source ordinals
belong to that revision, with no identity inferred across replacement tables.
The publisher must compare the original committed generation again before
publishing. Generic partial updates refuse changed stock batches; unrelated view
range updates can retain unchanged batches.
