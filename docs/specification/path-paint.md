<span id="explicit-one-paint-rectangle-paths"></span>

# Rectangle paths with one paint per rectangle

Say you draw a bar chart where each bar outline is a closed five-point path. When someone clicks an edge, you want to know which bar they clicked, even if two bars have the same color. `GSP-VIS-025` lets a `PathVisual` declare that each rectangle is its own paint with its own source ID. You must declare this ownership yourself. It is never guessed from repeated vertices, style, color or geometry.

> **Backend support.** GSP can validate the rectangle records. Neither the Matplotlib nor the Datoviz adapter in 1.0.0a1 advertises this rendering feature. See [the rendering checks](#qualification-status).

<span id="record-fields"></span>

## Opting in on `PathVisual`

`PathVisual` keeps every positional argument through `coordinate_mapping` and adds three keyword-only fields:

```python
coverage: PathCoverage = PathCoverage.LEGACY
paint_operations: tuple[PathPaintOperation, ...] = ()
paint_revision: int = 0
```

| Name | Rule |
|---|---|
| `PathCoverage` | Exact enum members `LEGACY="legacy"` and `SINGLE_PAINT_RECTANGLE="single-paint-rectangle"`. Passing a string does not opt in. |
| `PathPaintOperation(first_run, run_count, source_id)` | Immutable, slotted record. All fields are plain Python integers; bool is not accepted. |
| `first_run` | In `[0,65535]` |
| `run_count` | Exactly one |
| `source_id` | In `[0,2^63-1]` and unique within the visual |

Under the default `LEGACY` coverage, `paint_operations` must be an empty exact tuple and `paint_revision` must be the plain integer zero. All existing path behavior stays the same.

<span id="paint-ownership-and-geometry"></span>

## Paint ownership, geometry and style

### Which visuals can opt in

To use `SINGLE_PAINT_RECTANGLE`, the visual must be an instance of exactly `PathVisual` and have a plain string visual ID. Subclasses can only use `LEGACY` coverage. If an opted-in subclass appears, scene ingress and capability scans reject it rather than skipping it.

### One operation per rectangle

An opted-in visual has 1–65,536 operations in an exact tuple. The operation at ordinal i owns the half-open run range `[i,i+1)`, plus that run's style and its four authored edges. The following are refused: duplicates, gaps, reordering, overlaps, runs with no owner, and any operation spanning more than one run.

Two identical strokes with different source IDs are still two independent paints, even when their RGBA matches. Combining several runs into one paint would need a separate future capability.

### Geometry

- `path_lengths` is an exact tuple of N plain integers, every one equal to five.
- Positions are an exact, finite float32/64 NumPy array of shape `(5*N,2)`. Every fifth point repeats the first point exactly.
- The four distinct corners alternate horizontal and vertical steps, and each step changes exactly one axis. Any winding direction and any starting edge is allowed.
- None of these is accepted: tolerance, implicit closure, an extra vertex, diagonals, skew, crossings, or a zero-area run.
- Degenerate bars that are still visible are kept. A producer may leave out a truly empty paint before building the profile. Core validation never removes an operation on its own, and that includes zero-alpha operations.

### Style

| Property | Rule |
|---|---|
| Color | Direct, straight (non-premultiplied) uint8 RGBA `(N,4)` |
| Width | A scalar real full logical width, or a float32/64 width array `(N,)`. Every value must be finite and in `(0,4096]`. Scalar widths are converted to float. |
| Accepted width scalar kinds | Python `int` or `float`, or NumPy signed integer, unsigned integer or float. Booleans are invalid. |
| Refused widths | Boolean, complex, NumPy duration/date scalars and nonnumeric values. Zero-width strokes must be removed before the profile is built. |
| Zero alpha | Keeps its source identity, but draws nothing and cannot be hit |
| Cap, join, miter | BUTT cap, MITER join, real miter limit 4.0 (converted to float) |
| Not allowed | Dashes, scalar color encoding, extra transforms, mixed coordinate mapping |
| Coordinates | DATA required |

Input arrays are validated before they are copied into the existing immutable byte-backed storage.

### Views and paint order

Each attachment needs an exact primary Cartesian `View2D` with both scales LINEAR, no projection or domain overrides, CHORD interpolation and PLOT clipping. Descending ranges and signed rectangles keep their direction and source order.

Paint order is z-order first, then attachment order, then operation order. A filled face is a separate visual that is painted before the outline. To interleave faces and outlines, put them in separate attachments at the right positions. A batch must never be moved across a face.

<span id="strict-standalone-encoding"></span>

## Serializing one visual

`path_rectangle_to_dict/from_dict` handle only opted-in visuals. They use schema `gsp.path_single_paint_rectangle.v1` with exactly these fields:

```json
{"schema":"gsp.path_single_paint_rectangle.v1","id":"bars","coverage":"single-paint-rectangle","paint_revision":"0","paint_operations":[{"first_run":0,"run_count":1,"source_id":"18"}],"positions_dtype":"float64","positions":[[0,0],[2,0],[2,1],[0,1],[0,0]],"path_lengths":[5],"colors":[[0,0,255,128]],"widths_dtype":"scalar","widths":3.0}
```

| Item | Encoding |
|---|---|
| Fixed style and coordinate space | Not written; implied by the schema |
| `positions_dtype` | float32 or float64 |
| `widths_dtype` | scalar, float32 or float64. Scalar versus array storage and the dtypes are kept on round-trip. |
| IDs and `paint_revision` | Canonical unsigned ASCII decimal strings with no redundant zeroes, at most `2^63-1` |
| Other counts and color bytes | Plain integers |
| Arrays | Exact JSON lists of the required lengths, holding finite real values |
| Refused | Unknown keys at any level, strings or bools that would need coercion, oversized data |

Decoding checks values in a set order so that rounding cannot hide an invalid source:

1. Metadata, ranges, shapes and the raw typed numeric geometry are checked before coordinates are converted. Binary64 rounding cannot fix a closure that is wrong in exact integers.
2. Before arrays are allocated, the binary64 target geometry is checked again. Where float32 applies, the float32-rounded geometry and the survival of positive widths are also checked. If geometry collapses in float32, the source is never silently upgraded or degraded.

The structural schema is [`specs/schemas/path-single-paint-rectangle.schema.json`](https://github.com/vispy/gsp/blob/main/specs/schemas/path-single-paint-rectangle.schema.json). Geometric validity, matching lengths, source identity and uint63 bounds need semantic checks in addition to the schema.

### Effect on existing scenes and fingerprints

No ordinary scene is upgraded. Paths with `LEGACY` coverage get no new standalone packet fields, and their semantic digest stays the same. The fingerprint skips the three new fields only for `LEGACY` PathVisual, and it still omits an absent mixed mapping as before.

Fingerprints of opted-in visuals include all paint fields, dtypes, width storage and attachment identity. For a path that opts in, the encoder must reject the request if the reader, schema or required capability is missing. It must never silently discard the paint fields and emit a legacy packet.

<span id="capabilities-queries-and-replacement"></span>

## Capabilities and replacement

| Situation | Required capabilities |
|---|---|
| The profile appears in the scene, even as one rectangle | `pathvisual.single_paint.rectangle.v1` and `scene.paint_order_2d.v1` |
| Queries are also requested | Also `query.pathvisual.single_paint.rectangle.v1` |

`path_rectangle_required_capabilities(scene, query=False)` returns these names. `negotiate_path_rectangle_capabilities` returns the ones that are missing. When the profile is absent, both return empty tuples. Neither allocates renderer resources. Rendering successfully does not grant query support or a fallback.

### Replacing a visual

`prepare_path_rectangle_replacement(scene, visual)` replaces the whole record. It requires an opted-in path that already exists with the same visual ID, and the new `paint_revision` must be strictly greater. All bindings are checked again. You may remove or insert operations explicitly, and surviving source IDs keep their relative order. Identity is never inferred by matching color, geometry or dense index.

- Generic retained path mutations are refused for changed rectangular paints.
- Paths that have not changed can take part in transactions that only change ranges.
- Partial color, width or geometry updates are not supported, and neither is going back to `LEGACY`.
- The renderer stages all visuals and query tables before committing. If anything fails or native capacity runs out, it keeps the previous frame.

## Rendering and native conversion

After the common view rebasing and a float32 recheck, each run becomes one CLOSEPOLY PathPatch or one native rectangle call that uses its first four pairs. Widths stay logical. Native path rectangles apply device scaling internally, unlike the surface quad custom framebuffer width attribute.

A positive width that is lost during conversion must be refused. For opted-in visuals, `width_values()` refuses float32 underflow instead of returning a stroke that has disappeared. Native/WASM capacity and collapsed axes are checked before any allocation.

## Query payload

Once queries are verified, a hit on the frontmost rectangle returns the visual and attachment identity, the committed paint, view and layout revisions, the source ID, and a local edge 0–3 in authored order. On a tie, the earliest index wins. The dense segment ordinal is `4*first_run + local_edge`. An invisible paint or a stale frame must never produce a made-up hit.

The hit is one `PathRectangleHit` stored in the `value` fields of both `QueryResult` and its only `QueryHit`. Both records agree on the visual ID, family `path`, the dense item ID and the original DATA position under the pointer. The caller supplies both committed snapshot IDs. The provider checks them again before returning the selected edge.

| Field | Meaning | Range | JSON encoding |
|---|---|---|---|
| `attachment_index` | The original scene attachment, before sorting | Plain integer, 0 through 2⁶³−1 | Unsigned decimal string with no leading zeros |
| `source_id` | The authored paint within its visual | Plain integer, 0 through 2⁶³−1 | Unsigned decimal string with no leading zeros |
| `paint_revision` | The committed replacement | Plain integer, 0 through 2⁶³−1 | Unsigned decimal string with no leading zeros |
| `run_index` | The rectangle's run | 0 through 65535 | JSON integer |
| `local_edge` | The edge within the run; the last edge closes the ring | 0 through 3 | JSON integer |

`PathRectangleHit.to_dict()` and `PathRectangleHit.from_dict()` use schema `gsp.path_rectangle_hit.v1`. This codec only covers operation identity. Before reporting a hit, a provider must also check the request, the committed resources and the selection.

<span id="qualification-status"></span>

## What still blocks support

Core checks for round-trip, ownership, ranges, geometry, digests, replacement and the CPU reference oracle are not enough to certify a runtime. A provider cannot claim support until these are verified in an integrated runtime: rendered alpha coverage, joins, replay, queries, DPI updates and WASM.
