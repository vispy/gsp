# Scaled point identity picking (Datoviz)

Your scatter plot uses [diameter zoom scale](diameter-zoom-scale.md), so points grow as you zoom in. The user then clicks at pixel (120, 80). Which point did they hit? The native picking profile `query.points.zoom_scale.identity.v1` answers this, but only for a narrow set of scenes, and it returns only the identity of the point.

<span id="eligible-scenes"></span>

## Supported scenes

You need a Datoviz session, and the scene must meet every requirement below.

| Requirement | Value |
| --- | --- |
| Visual | Exactly one ordinary PointVisual with opaque direct colors and strictly positive diameters |
| View | One linear 2D DATA view/panel with automatic aspect |
| Layout | Native layout and unit device scale |
| Scene | The same scene restrictions as zoom scale. No guides, figure layers or other visual occluders |

Builtin markers, zero-size points, transparent or scalar colors, and other combinations are explicitly unsupported.

<span id="query-request"></span>

## Making a query

| Field | Required value |
| --- | --- |
| Scope | DATA |
| Coordinates | PANEL logical pixels |
| Hit policy | FRONTMOST |
| Payload | `requested_payload=(QueryPayload.IDENTITY,)` |
| Extension payloads | None |

On a hit, the result identifies the visual and the source item. On a miss, it returns no item. This profile does not return coordinates, colors or values, and it does not pick guides. The adapter checks that the request still matches the displayed frame. It limits how long it polls for a result.

## Hit radius and uploads

The hit radius is the larger of:

- half the scaled diameter, and
- the session's minimum radius, which defaults to four logical pixels.

Set `marker_pick_radius_px=0` to make the hit area match the drawn radius, even for small points. Picking uses the same diameter multiplier as drawing, including after zoom and reset.

The first pick uploads the point geometry. After that, panning, zooming or resetting the same view reuses the uploaded rows, and the shader applies the current size and hit radius. If the point data changes, a new upload may be needed.

<span id="qualification-status"></span>

## Test coverage

Local Vulkan tests cover:

- 2, 6 and 10 pixel diameters with zoom and reset, using the default minimum radius;
- 10 pixel points with a zero minimum radius.

Three cases are untested: the boundary of antialiased edges, WebGPU picking and non-unit device scale.

<span id="eligibility-validation"></span>

## How eligibility is checked

After each successful upload, the adapter checks opacity and positive diameters once for that version of the points. The renderer keeps the immutable visual object, the native handle and the result of that check.

On each query, the renderer compares these against the active draw. Picking is refused if:

- the scene record has changed, or the corresponding GPU resource is missing or has been replaced;
- the renderer is closed.

Python does not rescan the opacity or size arrays on every query. When you render again, the new uploaded draw is checked.
