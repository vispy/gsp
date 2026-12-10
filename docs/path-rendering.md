# Opt-in path rendering

A local session may prefer a reduced line representation for very dense `PathVisual`
data. This is a session preference with structured reports; it does not change the
wire protocol or the meaning of `PathVisual`.

```python
session = gsp.open_session("datoviz", path_rendering=gsp.PathRenderingOptions("envelope"))
session.render(scene)
for report in session.path_rendering_reports(scene_id=scene.id):
    print(report.visual_id, report.requested_mode, report.effective_mode, report.reason)
```

## Policy

`mode` is `stroked` (default), `auto` or `envelope`. It is evaluated for each path.
A non-default mode is requested only when the path is both:

- **dense**: at least `min_samples` vertices (100,000) and `min_samples_per_pixel`
  vertices per pixel of width (100). These are advisory heuristics, not timing
  predictions. Width is the panel allocation in framebuffer pixels, which is at least
  the plot width, or the plot width of a consumed layout. It is fixed at publication
  and does not follow later window resizes.
- **eligible**: DATA coordinates on a 2D view without figure layers; no x/y coupling
  in the affine transform; finite positions with constant z; x monotone (either
  direction) across all subpaths; one opaque color and one width; no dash pattern
  (dashed paths, GSP-VIS-022, are always stroked: reason `ineligible_dashed`).

All other paths stay stroked. `envelope` and `auto` change how a line is drawn, so
stroke details such as caps, joins and anti-aliasing are not guaranteed to match.

Datoviz requires its path line-mode API for `auto` and `envelope`, and otherwise
rejects the session with `BackendCapabilityError`. Matplotlib rejects both modes.

## Reports

`PathRenderingSession.path_rendering_reports(scene_id=None)` returns one report per
path of the named (default: latest) scene. `effective_mode` is `None` until the
current values have been drawn. `reason` is one of:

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

Eligibility is computed when a scene is rendered or its values are updated. View
changes and report calls do not rescan source arrays. Retained updates reset a path
to stroked before uploading new values, then request the new decision. Preflight
failures leave the accepted scene unchanged; native mutation failures close the session.

An envelope keeps no segment identity. A query on a pixel it covers returns
`UNSUPPORTED`. Stroked paths keep exact item queries.
