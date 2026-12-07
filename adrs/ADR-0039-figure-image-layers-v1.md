# ADR-0039: Full-target figure image layers and retained values

Status: accepted

Date: 2026-12-07

## Decision

Add owned `FigureImageLayer` records to `Scene.figure_layers`, outside visual
attachments and DATA/NDC transforms. The local optional extension
`scene.figure_image_layers.v1` supports offscreen 2D composition and same-target
retained updates through `FigureLayerSession`:

```python
session.update_figure_layers(layers, expected_revision=revision, scene_id=None) -> int
session.scene_revision(scene_id=None) -> int
```

Layers cover the full physical target with encoded-sRGB, straight RGBA8 pixels,
row zero at the top. Underlays precede every data panel; overlays follow every
data panel. Within a phase, integer order sorts ascending with stable scene tuple
order for ties. Data panels have transparent backgrounds and no implicit guide
reserves. Layer IDs do not collide with scene entities. Explicit canvas sizing is
required; the image must match the resolved physical target, including DPI.

The v1 profile rejects semantic guides and View3D. A complete replacement keeps
the same IDs, tuple order, phase/order and physical dimensions. Preflight checks
the expected revision and all layers before any upload. Success retains data
visuals and layer storage, installs the immutable scene, increments the scene
revision once and returns it. This receipt does not establish presentation.

The native adapter uses scene-owned sampled fields and VIEW-coordinate images
on full-target panels. Rendering is suspended during uploads when a view exists.
Partial failure keeps it suspended and blocks capture and further session use of
that scene. Matplotlib retains FigureImage artists without requesting a draw
during the update; partial failure also blocks session use. Recovery in this
profile requires a fresh render of the accepted scene or close, not retrying the
partially mutated renderer. Session close releases all accepted render resources.
Direct mutation/drawing of returned backend objects is outside the session contract.

## Scope and compatibility

Existing scenes default to no layers and keep their behavior. The extension is
in-process only; it does not change debug/network command schemas. Static PNG
capture/export is the qualified output. Cropping or changing DPI during export
is rejected, rather than silently resampling decorations. Layered scene queries
return structured unsupported results, since overlays can hide data hits.

Layered scenes reject interactive display/run until coordinated frame updates
exist. This prevents navigation or host resize from presenting stale decoration
pixels. A new target size uses a new render today. Resized storage replacement,
precommit navigation, source generations/layout identities and shared-axes frame
transactions belong to the subsequent contract; they are not advertised by v1.

The bounded bridge proposal remains the overall direction. This first adapter
slice implements the independently testable layer primitive. VisPy2 needs no
concrete adapter dependency. No Datoviz source is changed.

## Evidence

Core tests check owned pixels, validation, stable topology and stale revision
rejection. Cross-backend controls check orientation, half-alpha blending, overlay
occlusion, retained resources, multiple panels, stable phase order and fractional
scale. Native facade tests inject partial upload failure and allocation failure,
verify render suspension, capability rejection and teardown. Real native tests
are opt-in in `test_figure_layers.py`; installed-wheel native qualification runs
them separately from GPU-free CI. Physical presentation and timings are not
inferred from offscreen capture.
