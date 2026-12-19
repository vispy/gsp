<span id="opt-in-path-rendering"></span>

# Opt-in path rendering for dense lines

Plotting a time series with millions of samples in a single `PathVisual`? A local session can ask the backend to draw a simplified line instead of a full stroke. This is a per-session preference. It does not change the wire protocol or what `PathVisual` means. For each path, the session reports what was requested and what was actually drawn.

```python
session = gsp.open_session("datoviz", path_rendering=gsp.PathRenderingOptions("envelope"))
session.render(scene)
for report in session.path_rendering_reports(scene_id=scene.id):
    print(report.visual_id, report.requested_mode, report.effective_mode, report.reason)
```

<span id="policy"></span>

## Choosing a mode

`mode` applies to each path separately:

| `mode` | Effect |
| --- | --- |
| `stroked` | Default. Every path gets a normal stroke. |
| `auto` | The backend chooses how to draw each qualifying path. |
| `envelope` | Each qualifying path is drawn as an envelope. |

A path qualifies for a non-default mode only if it is both **dense** and **eligible**. All other paths are stroked. Because `envelope` and `auto` draw the line differently, caps, joins and anti-aliasing may not match a normal stroke.

### Density thresholds

A path is dense when it meets both thresholds:

| Option | Default | Meaning |
| --- | --- | --- |
| `min_samples` | 100,000 | Minimum number of vertices |
| `min_samples_per_pixel` | 100 | Minimum vertices per pixel of width |

These thresholds are rough heuristics, not timing predictions. Width is measured in framebuffer pixels. It is the panel allocation (at least the plot width), or the plot width of a consumed layout. Width is fixed at publication, so later window resizes do not change it.

### Eligibility

A path is eligible only if all of these hold:

- DATA coordinates on a 2D view with no figure layers
- an affine transform with no x/y coupling
- finite positions with constant z
- x monotone (in either direction) across all subpaths
- a single opaque color and a single width
- no dash pattern. Dashed paths (GSP-VIS-022) are always stroked, with reason `ineligible_dashed`.

## Backend support

| Backend | `auto` and `envelope` |
| --- | --- |
| Datoviz | Requires the Datoviz path line-mode API. Without it, the session is rejected with `BackendCapabilityError`. |
| Matplotlib | Both modes are rejected. |

<span id="reports"></span>

## Reading reports

`PathRenderingSession.path_rendering_reports(scene_id=None)` returns one report per path in the given scene, or in the latest scene by default. `effective_mode` stays `None` until the current values have been drawn. `reason` explains the outcome:

| Reason | Meaning |
| --- | --- |
| `ineligible_*` | Outside the supported subset |
| `below_density_threshold` | Eligible but sparse |
| `policy_stroked` | Eligible and dense; the session did not opt in |
| `runtime_line_modes_unavailable` | An eligible dense path requested the default stroke on a runtime without line modes. Explicitly requesting `auto` or `envelope` on such a runtime fails when opening the session. |
| `not_emitted` | Requested but not yet drawn |
| `selected` | The backend drew the request (or its `auto` choice) |
| `native_request_rejected` | The backend refused the request; the path is stroked |
| `native_request_failed` | The backend flagged the request as failed when drawing |
| `native_*` | Backend fallback, for example `native_uncalibrated` for `auto` |

## Updates and failures

Eligibility is computed only when a scene is rendered or its values are updated. View changes and report calls never rescan the source arrays.

When you update the values of a scene that is already rendered, the path goes back to stroked, the new values are uploaded, and then a fresh decision is requested.

If the checks run before a change is applied fail, the previously accepted scene stays as it was. If applying the change on the backend side fails, the session is closed.

## Picking

An envelope does not keep segment identity, so querying a pixel it covers returns `UNSUPPORTED`. Stroked paths still support exact item queries.
