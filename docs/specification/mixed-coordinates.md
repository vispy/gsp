# Mixed coordinates on paths and spans { #mixed-coordinates-on-retained-paths-and-spans }

Imagine a voltage recording. You want to highlight the two seconds when a stimulus was on, from second 4 to second 6. The band should move with time as you pan, and fill the plot from bottom to top at any vertical zoom.

In Matplotlib you would use `axvspan`. In GSP, give the band **x positions in seconds** and **y positions as fractions of the plot height**. The bottom is 0 and the top is 1.

Try panning, then change the vertical zoom. Watch the band and the signal separately.

<div class="mixed-demo" data-mixed-demo>
  <div class="mixed-title"><strong>Highlight seconds 4–6</strong><button type="button" data-reset>Reset</button></div>
  <svg viewBox="0 0 640 258" role="img" aria-label="Signal with a vertical band from second four to second six, covering the full plot height">
    <defs><clipPath id="mixed-crop"><rect x="20" y="12" width="600" height="200"/></clipPath></defs>
    <rect x="20" y="12" width="600" height="200" rx="3" fill="currentColor" opacity=".045"/>
    <g clip-path="url(#mixed-crop)">
      <path d="M20 62H620 M20 112H620 M20 162H620" stroke="currentColor" opacity=".2"/>
      <rect data-band x="260" y="12" width="120" height="200" fill="#8976ff" opacity=".32"/>
      <path data-edges d="M260 12V212M380 12V212" stroke="#9584ff" stroke-width="2"/>
      <path data-signal fill="none" stroke="currentColor" stroke-width="2.6"/>
    </g>
    <g data-ticks fill="currentColor" font-size="21"></g>
  </svg>
  <div class="mixed-controls">
    <label>Pan in time<input data-pan type="range" min="-3" max="3" value="0" step="0.1"></label>
    <label>Vertical zoom<input data-zoom type="range" min="0.5" max="3" value="1" step="0.1"></label>
  </div>
  <output data-readout aria-live="polite"></output>
</div>

This diagram illustrates the calculation. Check [backend support](#resolution-and-capability-gates) before drawing a mixed visual.

## Convert the corners to pixels

Start with a 600 × 200 plot showing ten seconds. Each second occupies 60 pixels. The two opposite corners of the band are (4, 0) and (6, 1) in mixed coordinates.

```python
from gsp.protocol import (
    CoordinateChannel, CoordinateMapping2D, LogicalPixelRect,
    View2D, mixed_to_plot_pixels,
)

mapping = CoordinateMapping2D(
    x=CoordinateChannel.DATA,
    y=CoordinateChannel.PLOT_FRACTION,
)
view = View2D("trace", "panel", x_range=(0.0, 10.0))
plot = LogicalPixelRect(0, 0, 600, 200)
corners = [[4.0, 0.0], [6.0, 1.0]]
print(mixed_to_plot_pixels(mapping, corners, view, plot))
```

The result is `[[240, 200], [360, 0]]`. Pixel coordinates start at the **top left**, so a height fraction of 0 gives y = 200. Pan the time axis to show seconds 1–11 and the band moves 60 pixels left. Its height stays at 200 pixels.

## Choose a channel for each axis

| Channel | Enum value | Serialized name | Meaning |
|---|---|---|---|
| Data | `CoordinateChannel.DATA` | `data` | Value goes through the axis scale and view limits, like ordinary data. |
| Plot fraction | `CoordinateChannel.PLOT_FRACTION` | `plot-fraction` | Value is a fraction of the resolved plot rectangle along that axis. |

Exactly one of the two axes must use DATA. A mapping with both axes in DATA, or both in plot fractions, is invalid. So the two allowed mappings are:

| `x` | `y` | Typical use |
|---|---|---|
| DATA | PLOT_FRACTION | Vertical band or line covering the plot height (like `axvspan`) |
| PLOT_FRACTION | DATA | Horizontal band or line covering the plot width |

## Supported shapes and views { #bounded-family-contract }

| Requirement | Detail |
|---|---|
| Positions | Finite N×2 source positions |
| Coordinate space | `CoordinateSpace.DATA` |
| Extra transform | None |
| View | A primary Cartesian `View2D` |
| Twin axes | The visual cannot use a twin domain |
| Interpolation | CHORD (straight segments) |
| Clipping | Plot clipping |

Projected and 3D views, marker paths, segment visuals, AxLine and general meshes cannot use this mapping.

### How each axis behaves

- **The DATA axis** is the only one checked against its scale domain, and the only one that contributes to autoscaling. A band covering y from 0 to 1 in fractions does not stretch the y limits.
- **The fraction axis** bypasses the axis scale entirely, including nonlinear log and symlog scales. A fraction of 0.5 is always the middle of the plot rectangle, even on a log axis.
- **Fractions outside [0, 1] are allowed.** Such parts lie outside the plot rectangle and must be removed by plot clipping.

### Drawing a rectangular span

For a rectangular span, use a `PrimitiveVisual` with two triangles that form one axis-aligned rectangle.

| Rule | Detail |
|---|---|
| Vertices | Exactly six, unindexed, as a `TRIANGLE_LIST` |
| Color | One uniform direct color |
| Faces | Two distinct, nondegenerate triangles that together cover the four corners of one axis-aligned rectangle and share a diagonal |
| Refused | Duplicate faces, shared outer edges, cracks, arbitrary polygons, indexing, scalar color encoding |
| Allowed | Either diagonal, either winding, reversed source extents (for example x from 6 to 4), either face order |
| Ordering | Validation must keep the supplied vertex and face order and item identity |

If you need the rectangle's outline, draw each edge as its own path visual. Those edges stay independent and are painted in source order.

## Check backend support { #resolution-and-capability-gates }

The two adapters in GSP 1.0.0a1 report all seven capabilities below with Matplotlib 3.11.2 and Datoviz 0.4.0rc4. On another installation, check the session capabilities before drawing.

Call `mixed_coordinate_capabilities(visual, view, query=False)` to find the required capabilities.

| Family | Capability id, where `scale` is `linear`, `log` or `symlog` |
|---|---|
| Path | `pathvisual.mixed_coordinates.<scale>.v1` |
| Rectangular span | `primitivevisual.span.mixed_coordinates.<scale>.v1` |
| Coordinate query | `query.mixed_coordinates.v1` |

The `<scale>` part names the effective scale of the **DATA** axis, not the scale of the axis used for fractions. For example, a vertical band on a plot with a linear x axis and a log y axis needs `primitivevisual.span.mixed_coordinates.linear.v1`.

Before allocating resources, the adapter must check every requested shape, scale and query. If the backend lacks a required capability or native function, the adapter must refuse the request. This includes older backends. The Python example above only projects points on the CPU. It does not establish that a backend can render or pick the band.

### Projection and inverse mapping

| Function | Purpose |
|---|---|
| `mixed_to_plot_pixels(mapping, positions, view, resolved_plot_rect)` | Projects positions into an already resolved plot rectangle whose origin is at the top left |
| `mixed_from_plot_pixels` | Inverse: converts the actual queried pixel point back to mixed coordinates |

How the conversion works:

- The DATA value first goes through its own axis scale and the effective view limits for that direction (so inverted axes work).
- The fraction value is placed directly within the plot rectangle.
- Both functions compute in float64, apply the existing DATALIM aspect-limit policy, and do not modify the input arrays.
- Complex, boolean, nonnumeric or nonfinite inputs or results are rejected.

The caller must pass the **actual resolved plot rectangle**, after aspect constraints, guide (axis/legend) reserves and viewport snapping. The panel allocation or the target dimensions are not acceptable substitutes, because fractions would then be measured against the wrong box.

### Updating a scene and redrawing

- **Changing a mapping requires replacing the scene.** `prepare_retained_2d_update` treats the mapping as a structural field and refuses changes to it.
- **Other compatible updates keep the mapping.** Changing positions, color or style leaves the mapping as it was.
- **Redraws must be all-or-nothing.** After pan, zoom, reset, axis inversion, linked navigation, DPI or size changes, or layout changes, a backend must update native geometry, bounds, dash lengths, source origins and query tables together, as one committed frame. If any step fails, the previous consistent frame is kept.
- Shared navigation controllers keep their own policy.

## Reading a hit { #query-metadata }

When the user points at a mixed visual, the query result reports where the pointer is in the visual's own channels. For the vertical band, that is an x data value and a y plot fraction.

| Item | Rule |
|---|---|
| Mapping | `QueryHit` and `QueryResult` have an optional `coordinate_mapping` field, added at the end |
| `visual_coordinate` | Required for a mixed hit: `visual_coordinate=(x,y)`, owned, immutable and finite, expressed in the channels named by the mapping |
| `data_coordinate` | Must be `data_coordinate=None` for a mixed hit |
| Panel readout | The panel can still report both coordinates in data units |
| Meaning of the pair | Describes the point actually queried, including hits on a stroke away from its center line |
| Extension payload | The existing kind/value fields remain available for native metadata |
| Results without a mapping | Keep exactly their previous meaning |

The CPU inverse only converts coordinates. It cannot show that a real visual was hit, or that the point passed clipping; that must come from the provider.

### Matching a result to its first hit

- Hit sequences are copied into immutable tuples before normalization.
- The top-level result and the first hit must agree on visual identity, item identity, family and coordinate metadata.
- Normalization copies the mapping together with the coordinate pair, in both directions.

### Stale results

A result's layout/view snapshot identity applies to all its hits. Adapters must reject committed mappings that are stale or cannot be traced, and must not relabel old coordinates with a newer snapshot.

## Saving and loading a mapping

| Item | Specification |
|---|---|
| Rule | `GSP-VIS-023` |
| Where it appears | `PathVisual`, and rectangles drawn with `PrimitiveVisual` |
| Field | `coordinate_mapping: CoordinateMapping2D | None = None`, added as the last field |
| Mapping type | `CoordinateMapping2D`, an immutable record with fields `x` and `y`  |
| Default | `None`: the visual keeps its existing `coordinate_space` behavior, unchanged |
| JSON record id | `gsp.coordinate_mapping_2d.v1`  |
| JSON schema | [`specs/schemas/coordinate-mapping-2d.schema.json`](https://github.com/vispy/gsp/blob/main/specs/schemas/coordinate-mapping-2d.schema.json) |
| Conversion | `to_dict/from_dict` |
| Older encodings | When the field is `None`, the existing codecs leave it out of the output, so older files are unchanged.  |
| Semantic fingerprint | For `None`, the fingerprint is the same value as before the field existed. Active mappings are included in the fingerprint, so the two orientations produce different fingerprints. |

The dictionary must contain exactly three keys. For the example above, `mapping.to_dict()` returns:

```json
{"schema": "gsp.coordinate_mapping_2d.v1", "x": "data", "y": "plot-fraction"}
```

`CoordinateMapping2D.from_dict()` rejects extra keys and unknown schema names.

## What the tests cover { #validation-and-remaining-qualification }

CPU tests check both mapping directions, JSON round trips, either rectangle diagonal and vertex order. They cover reversed axes, nonlinear scales, fractions outside the plot, two pixel sizes and large coordinate origins. They also check query metadata and rejection of mapping changes during retained updates.

Tests compare line and span positions and inverse readings with Matplotlib 3.11.2 at two DPI settings and two plot layouts.

Each backend still needs rendering tests for clipping, picking and visible seams between translucent triangles. Standalone replay and WebAssembly need their own checks. Endpoints must match within one framebuffer pixel, and ordinary plots must give unchanged results.

## Related chapters

- [Resolved layout](views-layout.md#resolved-layout): how panel and `plot_rect_px` rectangles are resolved.
- [Coordinate transforms and projected views](xform.md): projected views and `VisualAttachment.interpolation`; mixed visuals stay on Cartesian views with CHORD.
