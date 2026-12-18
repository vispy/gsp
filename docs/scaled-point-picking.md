# Scaled point identity picking (Datoviz)

`query.points.zoom_scale.identity.v1` identifies a narrow native picking profile.
Use a Datoviz session with one ordinary PointVisual
with opaque direct colors and strictly positive diameters, one linear 2D DATA
view/panel with automatic aspect, native layout and unit device scale. The existing zoom-scale scene
restrictions still apply. No guides, figure layers or other visual occluders may
be present. Builtin markers, zero-size points, transparent/scalar colors and
other combinations remain explicitly unsupported.

Request DATA scope, PANEL logical pixel coordinates, FRONTMOST hit policy,
`requested_payload=(QueryPayload.IDENTITY,)` and no extension payloads. A hit
identifies the visual and source item. A miss returns no item. Coordinates,
colors, values and guide picking are not part of this profile. Native request
validation, freshness checks and bounded polling remain in force.

The hit radius is the greater of half the scaled diameter and the session’s
minimum radius. The default minimum is four logical pixels. Set
`marker_pick_radius_px=0` to follow the drawn radius even for small points.
The native query uses the same diameter multiplier as the drawing through
zoom and reset.

The first pick uploads the point geometry. Panning, zooming and resetting the
same view reuse those rows while the shader applies the current size and hit
radius. Changes to the point data can require a new upload.

Local Vulkan tests cover 2, 6 and 10 pixel diameters, zoom and reset with the
default minimum, plus 10 pixel points with a zero minimum. The boundary of
antialiased edges, WebGPU picking and nonunit device scale remain unqualified.

Opacity and positive-diameter eligibility are validated once after successful native
point upload. The renderer retains the immutable visual object, native handle and
validation result. Each query checks these identities against the active draw;
an unuploaded/replaced semantic record or native handle, or closed renderer,
refuses picking. No opacity/size array is scanned by repeated Python eligibility
checks. Fresh rendering certifies the new uploaded draw.
