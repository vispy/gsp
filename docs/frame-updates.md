# Session lifecycle

## Coordinated figure frames

A frame preparer redraws the figure layers of a scene whenever its frame
changes. Check that the session supports `scene.frame_updates.v1` before you
register one.

GSP calls the preparer synchronously on the owning GUI thread, before it accepts
new views or requests a draw. The preparer receives the resolved physical
dimensions and a proposed layout, and returns the complete layer set for that
request:

```python
from gsp import FrameUpdate

def prepare(request):
    # Producer-owned CPU rendering; preserve the scene's layer IDs and order.
    layers = render_decorations(request)
    return FrameUpdate.from_request(request, layers)
```

`render_decorations` is the producer's own code. It must return immutable
`FigureImageLayer` values that match the requested physical framebuffer
dimensions. The callback may also pass complete synchronized `views2d` or new
plot rectangles to `FrameUpdate.from_request`, but panel allocations and view
and layer identities stay fixed.

Return `None` to cancel. If the callback cancels or raises, it must restore any
side effects on the foreign source figure itself: GSP cannot roll back arbitrary
source artists.

Offscreen: render the scene once, register with
`session.on_prepare_frame(prepare, scene_id=scene.id)`, then call
`session.refresh_frame(expected_revision=revision, source_generation=generation,
views2d=views, canvas_size=size)`. The returned receipt identifies the accepted
state.

Hosted: call `session.display(scene, frame_preparer=prepare)` and run the
session as usual. Only one owner may control frame layout, so a second
`layout_provider` cannot be used alongside the preparer.

Updates that keep the same shape reuse layer resources and data visuals. A
resize replaces image storage and retires old native fields only after their use
has completed. Native resize currently costs a conservative completion readback;
ordinary navigation does not. If the backend fails partway, drawing stops until
the scene is rendered again or closed.

The first profile requires host logical canvas units, a uniform device scale and
a fixed reference DPI; device DPI changes are expressed through device scale.
Layer-aware picking, asynchronous composition and the Matplotlib-to-VisPy2
extractor are not part of this API. See the [scene contract](specification/scene.md#optional-coordinated-figure-frames).

In native hosted windows, the frame extent follows the resize metrics the host
observes; `refresh_frame` does not replace a window-manager resize. If the
retained style or canvas basis becomes incompatible, render again. Ordinary
fractional rounding of the framebuffer is accepted.


## Frame data updates

A frame preparer can also replace data when the session supports
`scene.frame_data_updates.v1`. This builds on coordinated frames, so the scene
needs figure layers. Pass replacement `PointVisual` or `ImageVisual` values
along with the complete layer set:

```python
def prepare(request):
    layers = render_decorations(request)
    visuals = changed_visuals(request)  # producer-owned; only what changed
    return FrameUpdate.from_request(request, layers, visuals=visuals)
```

GSP accepts data and decorations together. Data replacements are allowed only on
`FrameReason.SOURCE` frames whose `source_generation` is greater than the last
accepted one. Navigation and resize frames carry no replacements.

- Points keep their count, dimension, coordinate space, transform, scalar
  binding and the kind of color and size storage.
- Images must be RGBA8 and keep their shape, coordinate space, interpolation,
  origin and color binding. Pixels and extent may change.

Each replacement must be a new object targeting an existing visual with a
visible attachment. Any structural change needs a new render.

If a request fails validation, the accepted frame stays in place. If the adapter
fails while applying a frame, or the outcome observer fails, the scene is held.
Every operation on a held scene raises `FrameHeldError` (a `RuntimeError`). To
recover, render the scene again or close the session.

Both first-party sessions offer `frame_update_stats(scene_id=...)` for scenes
with a frame coordinator. It reports committed frames, view updates, point
visuals and items, image visuals and texels, and layer uploads and replacements.
These count logical operations submitted since the scene's last render, not
bytes or GPU time.


## Hosted events and capture

Two optional extensions serve callers that run their own event loop:

- `host.events.v1` (`HostedSession`): `show(scene_id=...)` exposes an already
  rendered scene without rebuilding its data. `process_events()` runs one
  bounded iteration and returns whether any window is still open; it raises
  `FrameHeldError` if a scene is held. A figure-layer scene needs a registered
  frame preparer before `show`.
- `output.capture.png.v1` (`CaptureSession`): `capture(scene_id=...)` returns PNG
  bytes read back from the accepted frame. This does not prove that a window has
  presented that frame. Encoding uses fast lossless compression to keep capture
  latency low, so the encoded byte size is not a stable contract.

Call these from the thread that created the session. If a scene ID is rendered
again and the old or new scene has figure layers, the previous renderer and its
window are retired. Don't keep the object returned by an earlier `render`,
`display` or `show`; ask for the current one.

The Matplotlib adapter can `show` only a presentation that has a GUI window
manager. An offscreen `render` of a figure-layer scene has none, so use `display`
for windows. `gsp-core` defines these contracts without any GUI dependency.


## Paired frame outcomes

Consumers that support `scene.frame_outcomes.v1` accept an outcome observer:
`on_prepare_frame(prepare, on_outcome=observe, scene_id=...)`. For each preparer
call, the observer receives one outcome: committed, cancelled or failed. It runs
before presentation resumes, while session mutation is still guarded.

Producers can then publish foreign source state on the matching committed
receipt instead of inferring success from revision numbers. A committed outcome
does not guarantee physical presentation. Close the returned subscription to
release both callbacks.

When hosting, `display(frame_preparer=prepare, frame_outcome=observe)` returns
that token as `result.frame_subscription`. If initialization fails, the token is
detached automatically. The caller still owns the session and window.
