# User guide

Explore a plot in a Datoviz window and export a figure through Matplotlib using the same scene. Start by choosing the output you need, then check what the installed backend supports.

New to the vocabulary? [Concepts](concepts.md) explains scenes, sessions,
capabilities and queries in a few minutes. For a runnable start-to-finish example, see
[Inspect a scene, then render it](index.md#inspect-a-scene-then-render-it).

## Who should read what

| You are… | Read | Skip |
|---|---|---|
| **Plotting data** (e.g. through VisPy2) | [Scenes](#scenes-inspect-before-you-render), [Sessions](#sessions-owned-by-the-caller), [Choosing a backend](#choosing-a-backend) | Specification pages, unless something surprises you |
| **Writing a producer or backend** | [Protocol contract and implementation](#protocol-contract-and-implementation), [Checking capabilities](#checking-capabilities), [Developer guide](developer-guide.md), then the [specification](specification/index.md) | — |

## Scenes and sessions

<span id="scenes-inspect-before-you-render"></span>
<span id="sessions-owned-by-the-caller"></span>

GSP separates *what to draw* (the scene) from *the thing that draws it* (the session). This lets you inspect a plot before any backend is opened, and render the same plot as many times as you like.

| | Scene | Session |
|---|---|---|
| What it is | An immutable snapshot of what to draw | A connection to one backend |
| Who creates or owns it | Producers such as VisPy2 create `Scene` snapshots | You, the caller — not the scene |
| Holds | Data, marks, axes and camera | Backend resources |
| Window or native renderer | Never | Yes; it runs rendering or interaction |
| Reports capabilities | No | Yes, which capabilities its backend supports |
| After the session closes | Unchanged; another session can render it again | Its resources are released |

A figure or scene never owns a native backend object, so you can inspect a scene (its data, marks, axes and camera) **before** you open any backend.

The typical flow:

1. Build a figure (for example with VisPy2) → get a `Scene`.
2. Inspect it. No renderer is opened yet.
3. Open a session for the backend you want, check its capabilities, then pass
   the scene to it to render or export.
4. Close the session when you are done. The scene is unchanged.

## Choosing a backend

The same scene snapshot can go to either backend, or to both in turn.

| Goal | Backend | Needs |
|---|---|---|
| Interactive GPU window, native GPU image | Datoviz | `gsp-datoviz` and a compatible Datoviz runtime |
| Publication figure / export | Matplotlib | `gsp-matplotlib` |

This table shows what each backend is meant for, not what it is guaranteed to support:

- **Check the session you open.** The current alpha Python package does not yet ship a complete Matplotlib or Datoviz server that executes every command category end to end (see the [developer guide](developer-guide.md#the-protocol-lifecycle)).
- **3D meshes in Matplotlib** use a software renderer. Clipping, depth and interaction can differ from the GPU result.

## Checking capabilities

*Mainly for implementers and advanced users.*

Each session reports the capabilities its backend supports in a
`CapabilitySnapshot`. Check that snapshot before you rely on a feature; do not
infer support from the backend's name. If a capability is missing, you cannot rely on it in this session. The backend may not have assessed it (see [Protocol contract and implementation](#protocol-contract-and-implementation)).

Full rules: [capabilities](specification/capabilities.md) and
[backend profiles](specification/backend-profiles.md).

## Protocol contract and implementation

GSP has two layers:

| Layer | Defines | Reference |
|---|---|---|
| **Protocol contract** | What scenes, sessions and capabilities mean | [scene](specification/scene.md), [protocol](specification/protocol.md), [capabilities](specification/capabilities.md) |
| **Backend implementations** | What each backend supports | [backend profiles](specification/backend-profiles.md) |

As the backend profiles put it, profiles
"report implementation support; they do not redefine protocol semantics."

## Next steps

- **Try it:** [Inspect a scene, then render it](index.md#inspect-a-scene-then-render-it)
- **Compare backends:** [Backend guide](protocol-and-backends.md)
- **Exact rules:** [Specification](specification/index.md)
