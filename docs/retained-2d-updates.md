<span id="retained-ordinary-2d-value-updates"></span>

# Update a 2D scene in place

You have a scatter plot on screen, the user has zoomed in, and two points need to move. How do you change them without reopening the window or snapping the view back?

`Retained2DSession` changes the values in an ordinary 2D scene that is already displayed, keeping the window and native visual handles. Not every session supports it, so check for the capability first. Datoviz supports updates to points, images, paths, primitives and markers when Datoviz itself positions the guides.

## Move two points without losing the current view

```python
from dataclasses import replace

import numpy as np
import vispy2 as vp
from gsp import RETAINED_2D_CAPABILITY

fig, ax = vp.subplots()
ax.scatter([0.2, 0.8], [0.2, 0.8], size=12)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
scene = fig.to_scene()

with vp.open_session("datoviz") as session:
    if RETAINED_2D_CAPABILITY not in session.capabilities.extensions:
        raise RuntimeError("This session cannot update a 2D scene in place")
    session.render(scene)
    revision = session.scene_revision(scene.id)
    (points,) = scene.visuals
    new_xy = np.array([[0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
    moved = replace(points, positions=new_xy)
    current = session.view2d_snapshot(scene_id=scene.id)
    updated = replace(scene, visuals=(moved,), views2d=current)
    print(session.update_scene_2d(updated, expected_revision=revision, scene_id=scene.id))
```

The example:

1. Checks that the session advertises the capability.
2. Renders the scene and records the revision the session accepted.
3. Builds a new points visual with moved positions.
4. Copies the current native view into the new scene so the user's zoom and pan are kept (see [View ranges](#view-ranges)).
5. Submits the complete scene along with the revision it expects.

<span id="session-operations"></span>

## Session API reference

The extension is optional and local. It does not change the wire protocol and does not need a [frame preparer](frame-updates.md).

| Item | Behavior |
| --- | --- |
| Capability ID | `scene.update.retained_2d.v1`, listed in `session.capabilities.extensions` |
| `view2d_snapshot(scene_id=...)` | Returns immutable `View2D` values holding the current native view limits. Does not call source callbacks, upload data or expose native handles. |
| `update_scene_2d(scene, expected_revision=..., scene_id=...)` | Validates the complete scene as one transaction before applying anything. Reuses unchanged visuals and payloads, uploads changed values and applies explicit view ranges. |
| `scene_revision(scene_id)` | Counts accepted updates submitted by your code. User input in the native window does not advance it. |

Call all of these on the GUI thread that owns the session. A snapshot and an update made in the same turn of that thread cannot race asynchronous host processing.

## What can change?

| Visual | Can change | Stays fixed |
| --- | --- | --- |
| Points | Values | Point count and storage kinds |
| Images | Values | Dimensions and storage kinds |
| Paths | Positions, per-subpath colors and widths | Vertex counts, partitions, caps, joins, miter style, coordinate space, transforms and width storage |
| 2D primitives | Positions and colors | Vertex count, topology, indices, coordinate space, transforms and color storage shape |
| Markers | Positions, direct fill colors and pixel sizes | Count, shape, stroke, coordinate space, transforms and size storage kind |

In every scene, panel placement, guides and titles, attachments, topology and other resources stay fixed.

Path, primitive and marker updates are added by this extension only. For [coordinated frame updates](frame-updates.md), you can still replace only points and images.

<span id="failures"></span>

## When updates are rejected

The session rejects these before changing anything:

- unsupported transactions
- stale revisions
- layouts the adapter must use exactly as supplied by another renderer
- figure layers
- 3D scenes

An invalid update leaves the previously accepted state in place. If a native mutation itself fails, the session closes instead of exposing partial state, as it does for retained point uploads.

## View ranges

An explicit view change cancels any active gesture and becomes the new home view. The adapter does not guess whether a range in your scene is meant to override the user's navigation. So for an update that changes only data, you must copy the current native ranges into the scene, as the example does with `view2d_snapshot`.

Read the ranges and submit the update together on the GUI thread. If you yield to the event loop in between, read the ranges again or you could undo a new pan.

## Other limits

- Scene arrays follow the existing immutable protocol ownership rules.
- Comparison and validation happen only when you submit an update, never per pointer event.
- The extension does not imply zero-copy payload updates or driver-level traffic auditing.
