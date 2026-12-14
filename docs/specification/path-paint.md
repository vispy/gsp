# Explicit one-paint rectangle paths

`GSP-VIS-025` adds explicit source paint ownership to a bounded rectangle profile.
It is not inferred from repeated vertices, style, color or geometry. Provider
support remains disabled until independent rendering and query qualification.

`PathVisual` preserves every positional argument through `coordinate_mapping` and
appends three keyword-only fields:

```python
coverage: PathCoverage = PathCoverage.LEGACY
paint_operations: tuple[PathPaintOperation, ...] = ()
paint_revision: int = 0
```

`PathCoverage` has exact enum members `LEGACY="legacy"` and
`SINGLE_PAINT_RECTANGLE="single-paint-rectangle"`. Strings do not implicitly opt in.
The frozen slotted `PathPaintOperation(first_run, run_count, source_id)` uses plain
Python integers, excluding bool. `first_run` is in `[0,65535]`, `run_count` is
exactly one, and `source_id` is in `[0,2^63-1]`. Legacy coverage requires an empty
exact tuple and zero plain-integer revision; all former path behavior remains.

## Paint ownership and geometry

An opted-in visual requires the exact `PathVisual` class and a plain string visual ID;
subclasses remain available only under legacy coverage. Scene ingress and capability
scans reject opted-in subclasses instead of overlooking them.

An opted-in visual has 1–65,536 operations in an exact tuple. Operation ordinal i
owns half-open run range `[i,i+1)`, its style and four authored edges. Source IDs
are unique within the visual. Duplicates, gaps, reordering, overlaps, absent
ownership and every multi-run operation are refused. Two identical strokes with
different source IDs remain two independent paints, even with identical RGBA.
A multi-run union needs a separate future capability.

Require `path_lengths` to be an exact tuple of N plain integers all equal to five.
Positions are an exact finite float32/64 NumPy array `(5*N,2)`. Each fifth point
exactly repeats the first. Four distinct corners form alternating horizontal and
vertical steps; each step changes exactly one axis. Either winding and starting
edge is legal. No tolerance, implicit closure, extra vertex, diagonal, skew,
crossing or zero-area run is accepted. Visible degenerate bars are not dropped.
A producer may omit a genuinely empty paint before constructing the profile; core
validation never silently removes an operation, including zero-alpha operations.

Style is direct straight uint8 RGBA `(N,4)` and a scalar real full logical width or
float32/64 width array `(N,)`, all finite in `(0,4096]`. Boolean, complex, NumPy duration/date scalars and nonnumeric widths are refused.
Accepted NumPy scalar numeric kinds are signed integer, unsigned integer and float. Scalar widths and the miter limit normalize to
float. Zero alpha preserves source identity but paints and hits nothing. Zero-width
strokes must be omitted before profile construction. Style is fixed to BUTT cap,
MITER join and real miter limit 4.0, with no dash, scalar color encoding, extra
transform or mixed coordinate mapping. Require DATA coordinates. Input arrays are
validated before copying into existing immutable byte-backed storage.

Each attachment requires an exact primary Cartesian `View2D`, both scales LINEAR,
no projection or domain overrides, CHORD interpolation and PLOT clipping. Descending
ranges and signed rectangles retain their direction and source order. Paint order
is z-order, then attachment order, then operation order. A face is a preceding
independent visual; interleaved faces and outlines require separate attachments at
the correct positions. Never move a batch across a face.

## Strict standalone encoding

`path_rectangle_to_dict/from_dict` support only opted-in visuals under
`gsp.path_single_paint_rectangle.v1`, with exact fields:

```json
{"schema":"gsp.path_single_paint_rectangle.v1","id":"bars","coverage":"single-paint-rectangle","paint_revision":"0","paint_operations":[{"first_run":0,"run_count":1,"source_id":"18"}],"positions_dtype":"float64","positions":[[0,0],[2,0],[2,1],[0,1],[0,0]],"path_lengths":[5],"colors":[[0,0,255,128]],"widths_dtype":"scalar","widths":3.0}
```

Fixed style and space are implicit. Position dtype is float32/64; width storage is
scalar, float32 or float64. Scalar versus array storage and dtypes are preserved.
IDs and revision use canonical unsigned ASCII decimal strings with no redundant
zeroes, bounded by `2^63-1`. Other counts and color bytes require plain integers.
All arrays use exact JSON lists of required lengths and finite real values.
Unknown keys at every level, coercive strings/bools and oversized data are refused.
Metadata, ranges, shapes and raw typed numeric geometry are validated before
coordinate coercion. Exact integer closure cannot be repaired by binary64 rounding.
Binary64 target geometry and optional float32-rounded geometry/positive width viability
are checked again before array allocation. Float32 geometry collapse
cannot silently upgrade or degrade a source. The structural schema is
`specs/schemas/path-single-paint-rectangle.schema.json`; geometric validity,
matching lengths, source identity and uint63 bounds also require semantic checks.

No ordinary scene is upgraded. Legacy paths gain no standalone packet fields or
semantic digest changes: the fingerprint skips these three fields specifically
for legacy PathVisual and retains the existing absent mixed-mapping omission.
Opt-in fingerprints include all paint fields, dtypes, width storage and attachment
identity. A missing reader, schema or required capability must be refused before
emitting any legacy-only packet.

## Capabilities, queries and replacement

`path_rectangle_required_capabilities(scene, query=False)` requires
`pathvisual.single_paint.rectangle.v1` and `scene.paint_order_2d.v1` whenever the
profile occurs, including one rectangle. Requested queries additionally require
`query.pathvisual.single_paint.rectangle.v1`. `negotiate_path_rectangle_capabilities`
returns missing names. Both return empty tuples when absent and allocate no
renderer resources. Render success alone grants no query claim or fallback.

`prepare_path_rectangle_replacement(scene, visual)` requires a preexisting opted-in
path with the same visual ID and strictly greater `paint_revision`, replacing the
whole record and revalidating all bindings. Explicit operation removal/insertion
is allowed; surviving source IDs preserve relative order. No matching by color,
geometry or dense index may invent identity. Generic retained path mutations are
refused for changed rectangular paints. Unchanged paths can participate in
range-only transactions. Partial color/width/geometry updates and downgrade are
not supported. Renderer integration stages all visuals and query tables before
commit and preserves the prior frame on failure or exhausted native capacity.

One run becomes one CLOSEPOLY PathPatch or one native rectangle call using its
first four pairs after common view rebasing and float32 revalidation. Widths remain
logical; native path rectangles apply device scaling internally, unlike the surface
quad custom framebuffer width attribute. Positive widths lost in conversion must
be refused; the opt-in `width_values()` path refuses float32 underflow instead of
returning a vanished stroke. Native/WASM capacity and collapsed axes are checked
before allocation. A qualified query returns visual/attachment identity, committed
paint/view/layout revisions, source ID and local edge 0–3 in authored order, with
earliest index winning ties. Dense segment ordinal is `4*first_run + local_edge`.
No invisible paint or stale frame may yield a fabricated hit.

Core round-trip, ownership, range, geometry, digest, replacement and CPU oracle
checks do not qualify a runtime. Rendered alpha coverage, joins, replay, queries,
DPI updates and WASM remain owner integration gates before advertisement.

## Query payload

A qualified frontmost rectangle hit carries one `PathRectangleHit` in the
`value` fields of both `QueryResult` and its sole `QueryHit`. The two records
agree on visual ID, family `path`, dense item ID and the original DATA position
under the pointer. The caller supplies both committed snapshot IDs. The provider
checks them again before returning the selected edge.

`attachment_index` addresses the original scene attachment before sorting.
`source_id` identifies the authored paint within its visual.
`paint_revision` identifies the committed replacement. All three are plain
integers in the range from 0 through 2⁶³−1. `run_index` ranges from 0 through
65535 and `local_edge` ranges from 0 through 3. The last edge closes the ring.

`PathRectangleHit.to_dict()` and `PathRectangleHit.from_dict()` use schema
`gsp.path_rectangle_hit.v1`. The three wide integers use unsigned decimal
strings without leading zeros. The two bounded indices use JSON integers.
The value codec covers operation identity only. A provider must also check
the request, committed resources and selection before reporting a hit.
