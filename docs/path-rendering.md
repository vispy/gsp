# Opt-in path rendering

For very dense `PathVisual` data, a local session can ask the backend to draw a
simplified line instead of a full stroke. This is a per-session preference: it does
not change the wire protocol or what `PathVisual` means. For each path, the session
reports what was requested and what was actually drawn.

```python
session = gsp.open_session("datoviz", path_rendering=gsp.PathRenderingOptions("envelope"))
session.render(scene)
for report in session.path_rendering_reports(scene_id=scene.id):
    print(report.visual_id, report.requested_mode, report.effective_mode, report.reason)
```

## Policy

`mode` is `stroked` (the default), `auto` or `envelope`, and is applied to each path
separately. A path gets a non-default mode only if it is both:

- **dense**: at least `min_samples` vertices (100,000) and at least
  `min_samples_per_pixel` vertices per pixel of width (100). These thresholds are
  rough heuristics, not timing predictions. Width is measured in framebuffer pixels:
  it is the panel allocation (at least the plot width), or the plot width of a
  consumed layout. It is fixed at publication and ignores later window resizes.
- **eligible**: DATA coordinates on a 2D view with no figure layers; an affine
  transform with no x/y coupling; finite positions with constant z; x monotone (in
  either direction) across all subpaths; a single opaque color and a single width;
  and no dash pattern. Dashed paths (GSP-VIS-022) are always stroked, with reason
  `ineligible_dashed`.

Every other path is stroked. Because `envelope` and `auto` draw the line differently,
caps, joins and anti-aliasing are not guaranteed to match a normal stroke.

Datoviz needs its path line-mode API for `auto` and `envelope`; without it, the
session is rejected with `BackendCapabilityError`. Matplotlib rejects both modes.

## Reports

`PathRenderingSession.path_rendering_reports(scene_id=None)` returns one report per
path in the given scene (the latest scene by default). `effective_mode` stays `None`
until the current values have been drawn. `reason` is one of:

| Reason | Meaning |
| --- | --- |
| `ineligible_*` | Outside the supported subset |
| `below_density_threshold` | Eligible but sparse |
| `policy_stroked` | Eligible and dense; the session did not opt in |
| `runtime_line_modes_unavailable` | As above, on a runtime without line modes |
| `not_emitted` | Requested but not yet drawn |
| `selected` | The backend drew the request (or its `auto` choice) |
| `native_request_rejected` | The backend refused the request; the path is stroked |
| `native_request_failed` | The backend flagged the request as failed when drawing |
| `native_*` | Backend fallback, for example `native_uncalibrated` for `auto` |

Eligibility is computed when a scene is rendered or its values are updated; view
changes and report calls never rescan source arrays. A retained update resets the
path to stroked, uploads the new values, then requests a fresh decision. If preflight
fails, the accepted scene is left unchanged; if a native mutation fails, the session
is closed.

An envelope does not keep segment identity, so querying a pixel it covers returns
`UNSUPPORTED`. Stroked paths still support exact item queries.
