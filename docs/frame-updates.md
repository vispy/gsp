# Session lifecycle

## Coordinated figure frames

For a scene with figure layers, check `scene.frame_updates.v1` before registering
a preparer. The callback runs synchronously on the owning GUI thread before GSP
accepts new views or requests a draw. It receives resolved physical dimensions
and a proposed layout; return the complete layer set for that request:

```python
from gsp import FrameUpdate

def prepare(request):
    # Producer-owned CPU rendering; preserve the scene's layer IDs and order.
    layers = render_decorations(request)
    return FrameUpdate.from_request(request, layers)
```

`render_decorations` above is supplied by the producer. It must return immutable
`FigureImageLayer` values matching the requested physical framebuffer dimensions.
The callback may pass complete synchronized `views2d` or new plot rectangles to
`FrameUpdate.from_request`; panel allocations and view/layer identities stay fixed.
Returning `None` cancels. Restore foreign source-figure side effects when
cancelling or raising; GSP cannot roll back arbitrary source artists.

For offscreen use, render once, register with
`session.on_prepare_frame(prepare, scene_id=scene.id)`, then call
`session.refresh_frame(expected_revision=revision, source_generation=generation,
views2d=views, canvas_size=size)`. The returned receipt identifies accepted state.
For hosted use, call `session.display(scene, frame_preparer=prepare)` and run the
session as usual. A second `layout_provider` cannot also own frame layout.

Same-shape updates retain layer resources and data visuals. Resize replaces image
storage and retires old native fields only after completed use. Native resize
currently pays for a conservative completion readback; ordinary navigation does
not. Partial backend failure holds drawing until a fresh render or close. The
first profile requires host logical canvas units, uniform device scale and a
fixed reference DPI; device DPI changes use device scale. Layer-aware picking,
asynchronous composition and the Matplotlib-to-VisPy2 extractor remain outside
this API. See the [scene contract](specification/scene.md#optional-coordinated-figure-frames).

For native hosted windows, the frame extent follows the host's observed resize
metrics; `refresh_frame` does not replace a window-manager resize operation.
An incompatible retained style/canvas basis requires a new render. Ordinary
fractional framebuffer rounding is accepted.


## Frame data updates

Check `scene.frame_data_updates.v1` before returning data from a frame preparer.
It extends coordinated frames, so the scene needs figure layers. Pass replacement
`PointVisual` or `ImageVisual` values with the complete layer set:

```python
def prepare(request):
    layers = render_decorations(request)
    visuals = changed_visuals(request)  # producer-owned; only what changed
    return FrameUpdate.from_request(request, layers, visuals=visuals)
```

Data and decorations are accepted together. Replacements are allowed only on
`FrameReason.SOURCE` frames, with a `source_generation` greater than the last
accepted one. Navigation and resize frames carry none.
Points keep count, dimension, coordinate space, transform, scalar binding and the
kind of color and size storage. Images are RGBA8 and keep shape, coordinate space,
interpolation, origin and color binding; pixels and extent may change. Each
replacement must be a new object for an existing visual with a visible attachment.
Anything structural needs a new render.

A request rejected during validation leaves the accepted frame in place. A failure
while the adapter applies a frame, or in the outcome observer, holds the scene.
Operations on a held scene raise `FrameHeldError`, a `RuntimeError`; recover by
rendering the scene again or closing the session.

Both first-party sessions also offer `frame_update_stats(scene_id=...)` for scenes
with a frame coordinator: committed frames, view updates, point visuals and items,
image visuals and texels, and layer uploads and replacements. These count logical
operations submitted since the scene's last render, not bytes or time spent on a GPU.


## Hosted events and capture

Two further optional extensions cover callers that drive their own event loop:

- `host.events.v1` (`HostedSession`): `show(scene_id=...)` exposes an already
  rendered scene without rebuilding its data, and `process_events()` runs one
  bounded iteration and returns whether any window is still open. It raises
  `FrameHeldError` if a scene is held. A figure-layer scene needs a registered frame
  preparer before `show`.
- `output.capture.png.v1` (`CaptureSession`): `capture(scene_id=...)` returns PNG
  bytes read back from the accepted frame. It does not show that a window has
  presented that frame. PNG encoding uses fast lossless compression to keep
  capture latency low; encoded byte size is not a stable contract.

Call these from the thread that created the session. Rendering a scene ID again,
when the old or new scene has figure layers, retires the previous renderer and its
window. Do not keep the object returned by an earlier `render`, `display` or `show`;
ask for the current one. The Matplotlib adapter can `show` only a presentation with
a GUI window manager: an offscreen `render` of a figure-layer scene has none, so use
`display` for windows. `gsp-core` defines these contracts without any GUI dependency.


## Paired frame outcomes

Consumers supporting `scene.frame_outcomes.v1` accept
`on_prepare_frame(prepare, on_outcome=observe, scene_id=...)`. The observer receives
one committed, cancelled or failed outcome for each preparer invocation. It runs
before presentation resumes, while session mutation remains guarded. Producers
can publish foreign source state on the matching committed receipt without
inferring success from revision numbers. A committed outcome does not guarantee
physical presentation. Close the returned subscription to release both callbacks.
Hosted `display(frame_preparer=prepare, frame_outcome=observe)` returns that token
as `result.frame_subscription`; failed initialization detaches it automatically.
The caller still owns the session and window.
