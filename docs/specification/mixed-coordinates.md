# Mixed coordinates on retained paths and spans

`GSP-VIS-023`: `PathVisual` and the bounded rectangular-span `PrimitiveVisual`
profile append optional `coordinate_mapping: CoordinateMapping2D | None = None`.
The frozen mapping names `x` and `y` using `CoordinateChannel.DATA` (`data`) or
`CoordinateChannel.PLOT_FRACTION` (`plot-fraction`). Exactly one channel must be
DATA. `None` retains existing `coordinate_space` behavior; legacy codecs omit the
absent field, and the semantic fingerprint preserves its old value for `None`.
The strict detached JSON record is `gsp.coordinate_mapping_2d.v1`, specified in
`specs/schemas/coordinate-mapping-2d.schema.json` and `to_dict/from_dict`.

## Bounded family contract

Mixed visuals require finite N×2 source positions, `CoordinateSpace.DATA`, and no
extra visual transform. They attach to a primary Cartesian `View2D`, with no twin
domain, CHORD interpolation and plot clipping. Arbitrary projected/3D views, marker
paths, segment visuals, AxLine and general meshes are outside this capability.
Only the DATA dimension is checked against its scale domain and participates in
autoscale. Fractions outside [0,1] are legal and must be plot-clipped. Fraction
coordinates bypass the source axis scale, including nonlinear log and symlog axes.

The first primitive profile is exactly six unindexed `TRIANGLE_LIST` vertices with
uniform direct color. Its two distinct nondegenerate faces must cover the four
corners of one axis-aligned rectangle and share a diagonal. Duplicate faces,
shared outer edges, cracks, arbitrary polygons, indexing and scalar color encoding
are refused. Either diagonal, either winding, reversed source extents and either
face order are legal. Validation must preserve supplied vertex/face order and item
identity. Independent edges stay independent path visuals in source paint order.

## Resolution and capability gates

`mixed_coordinate_capabilities(visual, view, query=False)` returns required ids:

| Family | Capability, where `scale` is `linear`, `log` or `symlog` |
|---|---|
| Path | `pathvisual.mixed_coordinates.<scale>.v1` |
| Rectangular span | `primitivevisual.span.mixed_coordinates.<scale>.v1` |
| Coordinate query | `query.mixed_coordinates.v1` |

The suffix names the effective **DATA** scale, not the underlying fraction scale.
An adapter must check every participating family, scale and requested query before
allocation. Old providers and missing native symbols fail closed. No existing
provider gains support through the records or CPU resolver alone.

`mixed_to_plot_pixels(mapping, positions, view, resolved_plot_rect)` projects into
an already resolved top-left-origin plot rectangle. DATA first passes through its
own scale and effective directional view limits; fractions use the plot rectangle
directly. `mixed_from_plot_pixels` inverts the same mapping at the actual queried
point. Both use float64, apply the existing DATALIM aspect-limit policy, preserve
input arrays and reject complex, boolean, nonnumeric or nonfinite inputs/results. The caller supplies the actual resolved
plot rectangle, including aspect constraints, guide reserves and viewport snapping;
panel allocation or target dimensions are not substitutes.

Mapping changes require scene replacement. `prepare_retained_2d_update` refuses
mapping changes through its structural-field rule; compatible position/color/style
updates retain the mapping. Semantic fingerprints include active mappings and
therefore distinguish both orientations. A backend must update native geometry,
bounds, dash lengths, source origins and query tables as one committed frame after
pan, zoom, reset, inversion, linked navigation, DPI/resize or layout changes. Any
failure retains the prior coherent frame. Shared controllers retain their policy.

## Query metadata

`QueryHit` and `QueryResult` append optional `coordinate_mapping`. A mixed hit
requires an owned immutable finite `visual_coordinate=(x,y)` in the named source channels and
`data_coordinate=None`. The separate ordinary panel DATA readout remains available.
The mixed pair describes the queried point, including off-center stroke hits; the
CPU inverse cannot establish that a real visual was hit or that clipping passed.
Hit sequences are copied into immutable tuples before normalization. Top-level and
first-hit visual identity, item identity, family and coordinate metadata must agree,
and normalization copies
mapping alongside the coordinate pair in both directions. Existing extension
payload kind/value fields remain available for native metadata. Unmapped legacy
results retain their prior meaning. A result's layout/view snapshot identity applies
to its hits; adapters must reject stale or untraceable committed mappings and may
not relabel old coordinates with a new snapshot.

## Validation and remaining qualification

Core tests cover strict round trips, either orientation, both span diagonals and
source order, nonlinear fraction bypass, directional DATA scales, out-of-range
fractions, two pixel allocations, large origins, query metadata and retained-update
refusal. Authored Matplotlib 3.11.2 controls compare actual stock line/span artists
with portable projections and inverse readings at two DPIs and two plot layouts.
These CPU checks do not qualify native rendering, alpha seams, clipping, picking,
standalone replay or WASM. Those remain exact-runtime provider acceptance gates,
with one-framebuffer-pixel endpoint tolerance and unchanged ordinary controls.
