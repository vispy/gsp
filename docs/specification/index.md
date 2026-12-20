# Specification overview

Suppose you want a scatter plot: point coordinates, a view, and a mapping from data values to colors. Can a GPU window and an exported figure both draw it from one description? In GSP, they can. A producer describes the scene once. Each renderer reports which parts it can draw, which parts it must adapt, and which parts it cannot support. The two outputs may draw different pixels from the same description.

This page helps you find the chapters you need and read them correctly. It adds no requirements. The requirements live in the linked chapters.

## Versions

The protocol and the Python packages have separate version numbers.

| Item | Value |
|---|---|
| Protocol version | **0.2** |
| Python package release | Numbered separately. For example, `gsp-core` 1.0.0a1 advertises protocol 0.2. |
| Deciding whether a feature is available | Use the negotiated [protocol version](protocol.md) and [capabilities](capabilities.md), not the package number. |

<span id="where-to-start"></span>

## Start from your role

Each role needs a different set of chapters. The [reference by task](../reference.md) gives a numbered reading list for each role.

| Your goal | Read first | Note |
|---|---|---|
| Build a plotting library | [scene model](scene.md), [resources](resources.md), [visual families](visuals.md) | |
| Implement a renderer | [session lifecycle](protocol.md), [capabilities](capabilities.md), [diagnostics and identifiers](registries.md) | Compare the [backend profiles](backend-profiles.md). |
| Implement interaction | [view and layout](views-layout.md), [query](queries.md) rules | A query must use the correct snapshot of a changing scene. |
| Carry the protocol | [transports and extensions](transports-extensions.md), then the [session lifecycle](protocol.md) | |

Accepted requirements are recorded in the requirement registry at [`specs/requirements/requirements.json`](https://github.com/vispy/gsp/blob/main/specs/requirements/requirements.json). Each entry keeps its older source path, which shows where the requirement came from.

!!! warning "Specification detail gaps"
    If a chapter omits a field or rule, treat that as an open documentation gap. It is not evidence that the behavior was removed. A breaking removal requires an explicit disposition in the requirement registry.

## Implementer path

This section suggests an order for reading and building. It is not normative: it defines no conformance levels and adds no obligations. The labeled requirements in each chapter remain authoritative.

### Build a first working session

Start with a session that can be initialized, accept command batches, and shut down. Validate every record against the [protocol lifecycle](protocol.md). Then let the session draw one resource-backed visual and advertise only what it actually supports.

| Step | What the session does | Requirements |
|---|---|---|
| 1 | Negotiates a version and returns a session identifier and a `CapabilitySnapshot`. | `GSP-LIFE-001` to `GSP-LIFE-004` |
| 2 | Enforces the session state machine. Accepts ordered batches whose sequence numbers strictly increase. Validates a whole batch before making any change. | `GSP-LIFE-005` to `GSP-LIFE-007` |
| 3 | Creates one buffer and one visual family, and submits a frame bound to a scene revision. | `GSP-LIFE-008` |
| 4 | Returns `accepted`, `rejected`, or `failed` results with diagnostics, and shuts down deterministically. | `GSP-LIFE-009`, `GSP-LIFE-010` |

A feature outside this first session must appear in the capability snapshot as unsupported or adapted. It must not be silently ignored.

### Expand in this order

Each step relies on the identities and snapshots defined by the steps before it.

1. **Identity.** Use identifiers, panels, views and state relationships from the [scene model](scene.md), and the stable codes in the [registries](registries.md).
1. **Resources.** Add buffers, textures, data locality and virtual sources from [resources and data](resources.md), with their revisions.
1. **Lifecycle.** Add complete revision tracking, frame submission and the failure taxonomy from the [protocol lifecycle](protocol.md).
1. **Capabilities.** For each feature, advertise one support state (strict for exact behavior, adapted for an approximation, partial for a subset, or absent) and emit adaptation diagnostics as described in [capabilities and diagnostics](capabilities.md).
1. **Queries.** Add panel queries and readback from [queries and readback](queries.md). Query capabilities are advertised separately from rendering capabilities, and every result is bound to its frame snapshot.
1. **Backend profiles.** Compare your implementation with the [backend profiles](backend-profiles.md). These profiles record implementation evidence only. They do not redefine protocol obligations.

The Python packages are one binding of these records. Whatever the current Python implementation happens to execute does not define what the protocol requires.

<span id="how-to-read-it"></span>

## Separate layers of support

Accepting something in the protocol and implementing it in a backend are independent:

- A protocol rule defines valid meaning and data.
- A producer may or may not expose a convenience API for it.
- A backend may advertise strict, adapted, partial, or no support.
- A query capability is separate from the corresponding rendering capability.

## Specification map

### Core model

Every implementer needs these chapters.

| Chapter | Defines |
|---|---|
| [Protocol lifecycle](protocol.md) | Sessions, initialization, commands, batches, execution, and shutdown |
| [Scene model](scene.md) | Identifiers, panels, views, visuals, guides, and state relationships |
| [Resources and data](resources.md) | Buffers, textures, data locality, and virtual sources |
| [Visual semantics](visuals.md) | Shared visual rules and each accepted visual family |
| [Views, transforms, and layout](views-layout.md) | Coordinate spaces, View2D, View3D, navigation, and resolved layout |

### Feature chapters

Read these when your work involves the feature.

| Chapter | Defines |
|---|---|
| [Coordinate transforms](xform.md) | Coordinate mappings and projected views |
| [Twin and secondary axes](axes2.md) | Domain sharing, axis placement and secondary scales |
| [3D axes](axes3d.md) | Data boxes and camera-dependent guides |
| [Polar guides](polar-guides.md) | Radial and angular axes |
| [Text markup](text-markup.md) | Mathematical expressions and rendering constraints |
| [Explicit rectangle paints](path-paint.md) | One authored closed rectangle run per ordered paint operation |
| [Atomic surface quads](surface-quads.md) | Opaque planar 3D quads, original boundary rings, and revisions that replace a whole unit at once |
| [Mixed coordinates](mixed-coordinates.md) | Retained paths/spans with independent DATA and plot-fraction channels |
| [UTC calendar axes](calendar.md) | How the CPU converts UTC dates into ticks, how epochs work and which features a renderer must support |

### Capabilities, transport, evidence and registries

| Chapter | Defines |
|---|---|
| [Capabilities and diagnostics](capabilities.md) | Negotiation, adaptation, support states, and failures |
| [Queries and readback](queries.md) | Panel queries, result states, payloads, and snapshot coherence |
| [Transports and extensions](transports-extensions.md) | Encoding independence, local transport, manifests, and data sources |
| [Backend profiles](backend-profiles.md) | Current Matplotlib and Datoviz implementation posture |
| [Normative registries](registries.md) | Command kinds, visual families, capabilities, diagnostics, and payload IDs |

## Conformance language

| Keyword | Meaning |
|---|---|
| **must**, **must not** | A requirement. |
| **should** | A recommended default. Deviating from it requires documented rationale. |
| **may** | A permission. |

Descriptive text never weakens a labeled `GSP-<DOMAIN>-NNN` requirement.

A conforming implementation identifies:

1. the exact GSP protocol version;
1. the transport profile;
1. a capability snapshot;
1. the requirement set claimed for each feature scope;
1. any adaptations and limits;
1. conformance evidence mapped to stable requirement IDs.

Protocol conformance, producer conformance, renderer conformance, query conformance, and transport conformance are independent claims.

## Authority and status

These chapters describe the target GSP 0.2 contract. A chapter does not show that the current alpha packages provide a feature. To check what one implementation provides, use its advertised capabilities and the [backend profiles](backend-profiles.md). Backend tables describe implementation evidence and never redefine the protocol.

While the protocol major version is zero, a minor revision can break compatibility. This is allowed only when the change is recorded together in the requirement registry, specification, tests, and migration notes.
