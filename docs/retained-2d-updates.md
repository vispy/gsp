<span id="retained-ordinary-2d-value-updates"></span>

# Update a 2D scene in place

`Retained2DSession` lets you change the values in an ordinary 2D scene that is
already displayed. It keeps the window and native visual handles. Datoviz
implements it for points, images, paths, primitives and markers with native guide layout.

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

## Session operations

This optional local extension is advertised as `scene.update.retained_2d.v1` in
`session.capabilities.extensions`. It does not change the wire protocol or need
a [frame preparer](frame-updates.md).

- `view2d_snapshot(scene_id=...)` returns immutable `View2D` values holding the
  current native view limits. It does not call source callbacks, upload data or
  expose native handles.
- `update_scene_2d(scene, expected_revision=..., scene_id=...)` checks a complete
  value transaction before applying it. It reuses unchanged visuals and payloads,
  uploads changed values and applies explicit view ranges.
- `scene_revision(scene_id)` counts accepted authored commits. Native input does
  not advance it.

All operations run on the owning GUI thread. Snapshots and an update made in the
same owner-thread turn do not race asynchronous host processing.

## What can change?

| Visual | Can change | Stays fixed |
| --- | --- | --- |
| Points | Values | Point count and storage kinds |
| Images | Values | Dimensions and storage kinds |
| Paths | Positions, per-subpath colors and widths | Vertex counts, partitions, caps, joins, miter style, coordinate space, transforms and width storage |
| 2D primitives | Positions and colors | Vertex count, topology, indices, coordinate space, transforms and color storage shape |
| Markers | Positions, direct fill colors and pixel sizes | Count, shape, stroke, coordinate space, transforms and size storage kind |

In every scene, panel placement, guides and titles, attachments, topology and
other resources stay fixed.

Path, primitive and marker support is an addition to this ordinary retained
scene extension. Coordinated frame producers keep their original point/image
replacement contract.

## Failures

Unsupported transactions, stale revisions, consumed layouts, figure layers and
3D scenes are rejected before anything is mutated. An invalid update leaves the
previous accepted state in place. If a native mutation fails, the session closes
rather than exposing partial state, as with retained point uploads.

## View ranges

An explicit view change cancels any active gesture and becomes the new home
view. For a data-only update, the caller must carry the current native ranges
into the update. The adapter does not guess whether an authored range is meant
to override native navigation.

## Other limits

Scene arrays follow the existing immutable protocol ownership rules. Comparison
and validation happen only at explicit authored transactions, never per pointer
event. This extension does not imply zero-copy payload updates or driver-level
traffic auditing.
