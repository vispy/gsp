# Session lifecycle

How do you keep producer-drawn axes, ticks and labels in step with a GSP scene when the user resizes the window or new data arrives? Register a *frame preparer*: GSP calls it whenever the frame changes, and your code returns freshly drawn figure layers, and optionally replacement data, which GSP accepts together.

Everything on this page is an optional session extension. Check that the session supports each capability before you use it:

| Capability | Section | Session interface |
|---|---|---|
| `scene.frame_updates.v1` | [Coordinated figure frames](#coordinated-figure-frames) | — |
| `scene.frame_data_updates.v1` | [Frame data updates](#frame-data-updates) | — |
| `host.events.v1` | [Hosted events and capture](#hosted-events-and-capture) | `HostedSession` |
| `output.capture.png.v1` | [Hosted events and capture](#hosted-events-and-capture) | `CaptureSession` |
| `scene.frame_outcomes.v1` | [Paired frame outcomes](#paired-frame-outcomes) | — |

## Coordinated figure frames

Requires `scene.frame_updates.v1`. A frame preparer redraws the figure layers of a scene whenever its frame changes.

GSP calls the preparer synchronously on the owning GUI thread, before it accepts new views or requests a draw. The preparer receives the resolved physical dimensions and a proposed layout, and returns the complete layer set for that request:

```python
from gsp import FrameUpdate

def prepare(request):
    # Producer-owned CPU rendering; preserve the scene's layer IDs and order.
    layers = render_decorations(request)
    return FrameUpdate.from_request(request, layers)
```

| Topic | Rule |
|---|---|
| `render_decorations` | Your own code. It must return immutable `FigureImageLayer` values that match the requested physical framebuffer dimensions. |
| Optional arguments | You may also pass complete synchronized `views2d` or new plot rectangles to `FrameUpdate.from_request`. |
| Fixed for the scene | Panel allocations, and view and layer identities. |
| Cancelling | Return `None` from `prepare(request)` instead of a `FrameUpdate`. |
| Cancel or exception | The callback must undo any side effects on the foreign source figure itself; GSP cannot roll back arbitrary source artists. |

### Offscreen and hosted registration

| Mode | How to register |
|---|---|
| Offscreen | Render the scene once, register with `session.on_prepare_frame(prepare, scene_id=scene.id)`, then call `session.refresh_frame(expected_revision=revision, source_generation=generation, views2d=views, canvas_size=size)`. The returned receipt identifies the accepted state. |
| Hosted | Call `session.display(scene, frame_preparer=prepare)` and run the session as usual. Only one owner may control frame layout, so you cannot also supply a second `layout_provider`. |

In native hosted windows, the frame size follows the resize metrics the host observes; `refresh_frame` does not substitute for a window-manager resize. Ordinary fractional rounding of the framebuffer is accepted.

### Resource reuse and limits

**Performance.** Updates that keep the same shape reuse layer resources and data visuals. A resize replaces image storage, and old native fields are released only once the GPU has finished using them. A native resize currently costs a conservative readback to confirm that completion; ordinary navigation does not.

**Backend failure.** If the backend fails partway through, drawing stops until the scene is rendered again or closed.

**Supported configuration.** This version of the API requires:

- host logical canvas units;
- a uniform device scale;
- a fixed reference DPI. Device DPI changes are expressed through the device scale.

If the style or canvas basis that GSP kept from the last render becomes incompatible, render again.

**Not included.** Layer-aware picking, asynchronous composition and the Matplotlib-to-VisPy2 extractor are not part of this API.

See the [scene contract](specification/scene.md#optional-coordinated-figure-frames).

## Frame data updates

Requires `scene.frame_data_updates.v1`. This builds on coordinated frames, so the scene needs figure layers. Pass replacement `PointVisual` or `ImageVisual` values along with the complete layer set:

```python
def prepare(request):
    layers = render_decorations(request)
    visuals = changed_visuals(request)  # producer-owned; only what changed
    return FrameUpdate.from_request(request, layers, visuals=visuals)
```

GSP accepts data and decorations together, as one frame.

**When replacements are allowed.** Only on `FrameReason.SOURCE` frames whose `source_generation` is greater than the last accepted one. Navigation and resize frames carry no replacements.

**What each replacement must be.** A new object targeting an existing visual with a visible attachment. Any structural change needs a new render.

| Visual | Must stay the same | May change |
|---|---|---|
| Points | Count, dimension, coordinate space, transform, scalar binding, and the kind of color and size storage | — |
| Images (RGBA8 only) | Shape, coordinate space, interpolation, origin, color binding | Pixels, extent |

### When a frame fails<span id="failures-and-held-scenes"></span>

| Failure | Result |
|---|---|
| Request fails validation | The previously accepted frame stays in place. |
| Adapter fails while applying a frame, or the outcome observer fails | The scene is *held*: blocked until recovered. |

Every operation on a held scene raises `FrameHeldError` (a `RuntimeError`). To recover, render the scene again or close the session.

### Update statistics

Both first-party sessions offer `frame_update_stats(scene_id=...)` for scenes with a frame coordinator. It reports:

- committed frames and view updates;
- point visuals and items;
- image visuals and texels;
- layer uploads and replacements.

These count logical operations submitted since the scene's last render, not bytes or GPU time.

## Hosted events and capture

These two extensions serve callers that run their own event loop.

| Capability | Method | Behavior |
|---|---|---|
| `host.events.v1` (`HostedSession`) | `show(scene_id=...)` | Exposes an already rendered scene without rebuilding its data. A figure-layer scene needs a registered frame preparer first. |
| `host.events.v1` (`HostedSession`) | `process_events()` | Runs one limited pass of event processing and returns whether any window is still open. Raises `FrameHeldError` if a scene is held. |
| `output.capture.png.v1` (`CaptureSession`) | `capture(scene_id=...)` | Returns PNG bytes read back from the accepted frame. This does not prove that a window has presented that frame. Encoding uses fast lossless compression to keep capture latency low, so the encoded byte size is not a stable contract. |

**Threading and object lifetime.** Call these from the thread that created the session. If a scene ID is rendered again and the old or new scene has figure layers, the previous renderer and its window are retired. Don't keep the object returned by an earlier `render`, `display` or `show`; ask for the current one.

**Matplotlib adapter.** It can `show` only a presentation that has a GUI window manager. An offscreen `render` of a figure-layer scene has none, so use `display` for windows. `gsp-core` defines these contracts without any GUI dependency.

## Paired frame outcomes

Consumers that support `scene.frame_outcomes.v1` accept an outcome observer:

`on_prepare_frame(prepare, on_outcome=observe, scene_id=...)`

For each preparer call, the observer receives exactly one outcome: committed, cancelled or failed. It runs before presentation resumes, while session changes are still blocked.

If you also update a source figure in another library, wait for the committed outcome before you publish its new state. A revision number alone cannot confirm which update succeeded. A committed outcome does not guarantee physical presentation. Close the returned subscription to release both callbacks.

When hosting, `display(frame_preparer=prepare, frame_outcome=observe)` returns that subscription token as `result.frame_subscription`. If initialization fails, the token is released automatically. The caller still owns the session and window.
