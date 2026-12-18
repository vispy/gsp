# User guide

GSP (Graphics Server Protocol) lets you describe a plot once in Python and render
it with more than one backend: **Datoviz** for an interactive GPU window,
**Matplotlib** for a publication figure. GSP defines what the data, marks, axes
and camera mean in both.

## Who should read what

| You are… | Read | Skip |
|---|---|---|
| **Plotting data** (e.g. through VisPy2) | [Scenes](#scenes-inspect-before-you-render), [Sessions](#sessions-owned-by-the-caller), [Choosing a backend](#choosing-a-backend) | Specification pages, unless something surprises you |
| **Writing a producer or backend** | [Protocol contract and implementation](#protocol-contract-and-implementation), [Checking capabilities](#checking-capabilities), [Developer guide](developer-guide.md), then the [specification](specification/index.md) | — |

New to the vocabulary? [Concepts](concepts.md) explains scenes, sessions,
capabilities and queries in a few minutes.

For a runnable start-to-finish example, see
[Inspect a scene, then render it](index.md#inspect-a-scene-then-render-it).

## Scenes: inspect before you render

A **scene** is an immutable snapshot of what to draw.

- It owns no window and no native renderer.
- Producers such as VisPy2 create `Scene` snapshots. A figure or scene never
  owns a native backend object.
- You can inspect a scene (its data, marks, axes and camera) **before** you open
  any backend.

Typical flow:

1. Build a figure (for example with VisPy2) → get a `Scene`.
2. Inspect it. No renderer is opened yet.
3. Pass it to a session to render or export.

## Sessions: owned by the caller

A **session** belongs to you, the caller, not to the scene. A session:

- owns backend resources,
- reports which capabilities it supports,
- runs rendering or interaction.

Close the session when you are done. Closing it releases its resources. The
scene is unchanged and can be rendered again by another session.

## Choosing a backend

| Goal | Backend | Needs |
|---|---|---|
| Interactive GPU window, native GPU image | Datoviz | `gsp-datoviz` and a compatible Datoviz runtime |
| Publication figure / export | Matplotlib | `gsp-matplotlib` |

The same scene snapshot can go to either backend, or to both in turn.

Matplotlib's 3D mesh path is an *adapted reference raster implementation*. Exact equivalence with GPU clipping, depth or interaction has not been established.

## Checking capabilities

*Mainly for implementers and advanced users.*

Each session reports the capabilities its backend supports. Check them before
you rely on a feature. A missing capability is a backend limit, not a change in
meaning (see [Protocol contract and implementation](#protocol-contract-and-implementation)).
Full rules: [capabilities](specification/capabilities.md) and
[backend profiles](specification/backend-profiles.md).

## Protocol contract and implementation

GSP has two layers:

- **Protocol contract**: what scenes, sessions and capabilities mean.
  See [scene](specification/scene.md), [protocol](specification/protocol.md)
  and [capabilities](specification/capabilities.md).
- **Backend implementations**: what each backend supports. As the
  [backend profiles](specification/backend-profiles.md) put it, profiles
  "report implementation support; they do not redefine protocol semantics."

## Next steps

- **Try it:** [Inspect a scene, then render it](index.md#inspect-a-scene-then-render-it)
- **Compare backends:** [Backend guide](protocol-and-backends.md)
- **Exact rules:** [Specification](specification/index.md)
