# Retained ordinary 2D value updates

`Retained2DSession` is an optional local session extension, advertised as
`scene.update.retained_2d.v1`. It does not change the wire protocol or require a
source frame producer. Datoviz implements it for ordinary point/image/path/primitive/marker 2D scenes
using native-owned guide layout. Concrete adapter internals remain within the adapter.

- `view2d_snapshot(scene_id=...)` returns immutable `View2D` values with current
  native limits, without source callbacks, data uploads or exposed native handles.
- `update_scene_2d(scene, expected_revision=..., scene_id=...)` preflights a complete
  value transaction, reuses unchanged visuals/payloads, uploads changed values and
  applies explicit view ranges without replacing scene/window/native visual handles.
- `scene_revision(scene_id)` counts accepted authored commits. Native input does
  not advance that revision. All operations run on the owning GUI thread; snapshots
  and an update in one owner-thread turn do not race asynchronous host processing.

This bounded profile permits point/image/path/primitive/marker value changes and view ranges. It retains
point counts, path vertex counts/partitions, primitive vertex counts, image dimensions and storage kinds.
Path positions, per-subpath colors and widths may change; cap/join/miter style,
coordinate space and transform bindings stay fixed. Width scalar/array storage
also stays fixed. 2D `PrimitiveVisual` positions and colors may change; topology,
indices, coordinate space, transform binding and color storage shape (per-vertex or
broadcast) stay fixed. `MarkerVisual` positions, direct fill colors and pixel sizes may
change; marker count, shapes, angles, stroke color/width, coordinate space, transform
binding and size storage kind stay fixed, and scalar-encoded fills are rejected. Coordinated frame producers retain their original point/image
replacement contract; this additive path/primitive/marker support belongs to the ordinary retained
scene extension. Panel placement, guides/titles,
attachments, topology and other resources remain fixed. Unsupported transactions,
stale revisions, consumed layouts, figure layers and 3D are rejected before mutation.
Invalid updates preserve the previous accepted state. Native mutation failures close
the session, as with retained point uploads, rather than exposing partial state.
Explicit view changes cancel active gestures and establish the new home view.

The caller carries current native ranges into data-only updates. The adapter does
not infer whether an authored range is intended to override native navigation.
Scene-array ownership follows existing immutable protocol rules. Comparisons and
validation occur only at explicit authored transactions, never per pointer event.
This extension does not imply zero-copy payload updates or driver-level traffic auditing.
