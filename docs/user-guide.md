# User guide

The Graphics Server Protocol (GSP) lets you describe a plot once in Python and render it with more than one backend. The documented pairing is Datoviz for an interactive GPU window and Matplotlib for a publication figure. GSP defines what the data, marks, axes and camera mean in both.

This guide covers the main ideas you need first: inspecting a scene, managing a session, choosing a backend and checking capabilities. For normative detail, see the specification pages linked throughout.

## Protocol contract and implementation

Keep two layers apart while reading GSP documentation:

- **The protocol contract** defines the meaning of scenes, sessions and capabilities. See the [scene contract](specification/scene.md), the [protocol](specification/protocol.md) and [capabilities](specification/capabilities.md).
- **Backend implementations** report what they support. As the [backend profiles](specification/backend-profiles.md) put it, profiles "report implementation support; they do not redefine protocol semantics."

If a backend does not support a feature, the backend is limited. The protocol meaning stays the same.

## Scenes: inspect before you render

A **scene** is an immutable snapshot of what to draw. It owns no window and no native renderer. In the documented workflow, producers such as VisPy2 create `Scene` snapshots, and a figure or scene never owns a native backend object.

The overall flow is:

1. **VisPy2**: author a figure.
2. **GSP scene**: inspect the data.
3. **Backend session**: render with Datoviz or Matplotlib.

The exact fields of a scene are defined in the [scene specification](specification/scene.md).

## Sessions: owned by the caller

A **session** owns backend resources. It reports the capabilities it supports and handles rendering or interaction. According to the [backend guide](protocol-and-backends.md), caller-owned backend sessions select a renderer, validate capabilities, render, display and answer queries.

"Caller-owned" means your code controls the lifecycle:

- You open a session when you are ready to render. This happens after the scene has been built and, if you want, inspected.
- You use it to render, display or query.
- You close it when you are done. **Closing the session releases its resources.**

Because the scene never holds the session, one immutable scene can be passed to different sessions, such as an interactive Datoviz session and a Matplotlib export. The session lifecycle rules are covered in the [protocol specification](specification/protocol.md).

## Choosing a backend

The documentation describes two backends:

- **Datoviz**: an interactive GPU window. The documented example uses VisPy2, `gsp-datoviz` and a compatible Datoviz runtime.
- **Matplotlib**: through `gsp-matplotlib`. The [backend profiles](specification/backend-profiles.md) describe it as "the reference and publication backend for accepted 2D semantics, scalar color behavior, guides, layout, and many query paths."

Note a caveat for 3D work. Matplotlib's 3D mesh path is an *adapted reference raster implementation*. Exact equivalence with GPU clipping, depth or interaction has not been established. For example, the profile states that `(N,3)` positions of `PointVisual`, `MarkerVisual`, `SegmentVisual` and `PathVisual` on a `View3D` are projected on the CPU in float64 through the view's camera and projection. Read the [backend profiles](specification/backend-profiles.md) before relying on 3D output from either backend.

To set up your environment, follow the [installation and backend guide](protocol-and-backends.md).

## Checking capabilities

Some features are optional profiles. A session reports which ones it supports, and you should check before using one. The [backend guide](protocol-and-backends.md) gives two examples:

- **`scene.figure_image_layers.v1`** adds full-target RGBA decorations below and above data through `Scene.figure_layers`. Its `FigureLayerSession.update_figure_layers(layers, expected_revision=revision)` reuses layer and data resources at the same target size. On its own, this first profile supports only offscreen PNG output.
- **`scene.frame_updates.v1`** adds the synchronous frame boundary needed for hosted navigation and resize. For a scene with figure layers, check this capability as well.

The [scene contract](specification/scene.md#optional-figure-image-layers) defines alpha, ordering and failure behavior for figure layers. The full list of capability identifiers and their meaning is in the [capabilities specification](specification/capabilities.md).

A simple rule: **ask the session, not the backend name.** Support is reported per session, so check it there.

## Next steps

- [GSP protocol and backends](protocol-and-backends.md): environment setup, optional profiles and coordinated figure frames.
- [Scene specification](specification/scene.md): what a scene contains and how optional layers behave.
- [Protocol specification](specification/protocol.md): sessions, rendering and queries.
- [Capabilities](specification/capabilities.md): how support is reported and checked.
- [Backend profiles](specification/backend-profiles.md): what Datoviz and Matplotlib currently implement.
