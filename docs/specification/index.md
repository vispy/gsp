# Specification overview

A producer describes a scene once. A renderer reports which parts it can draw, what it must adapt and what it cannot support. For example, a scatter plot has point coordinates, a view and a mapping from data values to colors. A GPU window and an exported figure can use that description even when they draw different pixels.

This page is a guide to the specification. It tells you where to start for your role, suggests a build order, maps every chapter, and explains how to read requirement language. The requirements themselves live in the linked chapters.

**Protocol version 0.2.** The Python packages use a separate release number. For example, `gsp-core` 1.0.0a1 advertises protocol 0.2. Use the negotiated [protocol version](protocol.md) and [capabilities](capabilities.md) when deciding whether a feature is available.

## Where to start

- **Build a plotting library.** Start with the [scene model](scene.md), [resources](resources.md) and [visual families](visuals.md).
- **Implement a renderer.** Read the [session lifecycle](protocol.md), [capabilities](capabilities.md) and [diagnostics and identifiers](registries.md). Compare the [backend profiles](backend-profiles.md).
- **Implement interaction.** Follow the [view and layout](views-layout.md) and [query](queries.md) rules. A query must use the correct snapshot of a changing scene.

The requirement registry at `specs/requirements/requirements.json` records accepted requirements. Older source paths identify their provenance.

!!! warning "Specification detail gaps"
    If a chapter omits a field or rule, treat that as an open documentation gap. It is not evidence that the behavior was removed. A breaking removal requires an explicit disposition in the requirement registry.

## Implementer path

This section is a suggested reading and build order. It is not normative. It does not define conformance levels, and it adds no obligations. The labeled requirements in each chapter remain authoritative.

**First slice.** Start with a session that can be initialized, accept command batches, and shut down. Validate every record against the [protocol lifecycle](protocol.md). Then let the session draw one resource-backed visual and advertise only what it supports.

1. Negotiate a version and return a session identifier and a `CapabilitySnapshot` (`GSP-LIFE-001` to `GSP-LIFE-004`).
1. Enforce the session state machine. Accept ordered batches with strictly increasing sequences. Validate a whole batch before any mutation (`GSP-LIFE-005` to `GSP-LIFE-007`).
1. Return `accepted`, `rejected`, or `failed` results with diagnostics, and shut down deterministically (`GSP-LIFE-009`, `GSP-LIFE-010`).
1. Create one buffer and one visual family, and submit a frame bound to a scene revision (`GSP-LIFE-008`).

Any feature outside this slice must be reported in the capability snapshot as unsupported or adapted. It must not be silently ignored.

**Progression.** Expand the slice in this order. Each step builds on the identities and snapshots defined by the previous ones.

1. **Identity.** Use identifiers, panels, views and state relationships from the [scene model](scene.md), and the stable codes in the [registries](registries.md).
1. **Resources.** Add buffers, textures, data locality and virtual sources from [resources and data](resources.md), with their revisions.
1. **Lifecycle.** Add complete revision tracking, frame submission and the failure taxonomy from the [protocol lifecycle](protocol.md).
1. **Capabilities.** Advertise strict, adapted, partial or absent support for each feature, and emit adaptation diagnostics as described in [capabilities and diagnostics](capabilities.md).
1. **Queries.** Add panel queries and readback from [queries and readback](queries.md). Query capabilities are advertised separately from rendering capabilities, and every result is bound to its frame snapshot.
1. **Backend profiles.** Compare your posture with the [backend profiles](backend-profiles.md). These profiles record implementation evidence only. They do not redefine protocol obligations.

The Python packages are one binding of these records. What the current Python implementation happens to execute does not define what the protocol requires.

## How to read it

The words **must**, **must not**, **should**, and **may** describe requirements. Protocol acceptance and backend implementation are independent:

- A protocol rule defines valid meaning and data.
- A producer may or may not expose a convenience API for it.
- A backend may advertise strict, adapted, partial, or no support.
- A query capability is separate from the corresponding rendering capability.

## Specification map

The rows from Protocol lifecycle to Views, transforms, and layout cover the core model. The rows from Coordinate transforms to Detached UTC calendar axes cover specific features; read them when your work involves that feature. The last five rows cover capabilities, queries, transports, backend evidence and the normative registries.

| Chapter | Defines
|---|---|
| [Protocol lifecycle](protocol.md) | Sessions, initialization, commands, batches, execution, and shutdown
| [Scene model](scene.md) | Identifiers, panels, views, visuals, guides, and state relationships
| [Resources and data](resources.md) | Buffers, textures, data locality, and virtual sources
| [Visual semantics](visuals.md) | Shared visual rules and each accepted visual family
| [Views, transforms, and layout](views-layout.md) | Coordinate spaces, View2D, View3D, navigation, and resolved layout
| [Coordinate transforms](xform.md) | Coordinate mappings and projected views |
| [Twin and secondary axes](axes2.md) | Domain sharing, axis placement and secondary scales |
| [3D axes](axes3d.md) | Data boxes and camera-dependent guides |
| [Polar guides](polar-guides.md) | Radial and angular axes |
| [Text markup](text-markup.md) | Mathematical expressions and rendering constraints |
| [Explicit rectangle paints](path-paint.md) | One authored closed rectangle run per ordered paint operation |
| [Atomic surface quads](surface-quads.md) | Opaque planar 3D quads, original boundary rings and whole-unit revisions |
| [Mixed coordinates](mixed-coordinates.md) | Retained paths/spans with independent DATA and plot-fraction channels |
| [Detached UTC calendar axes](calendar.md) | Detached calendar authority, bounded CPU resolution, epoch coordinates and granular capabilities |
| [Capabilities and diagnostics](capabilities.md) | Negotiation, adaptation, support states, and failures
| [Queries and readback](queries.md) | Panel queries, result states, payloads, and snapshot coherence
| [Transports and extensions](transports-extensions.md) | Encoding independence, local transport, manifests, and data sources
| [Backend profiles](backend-profiles.md) | Current Matplotlib and Datoviz implementation posture
| [Normative registries](registries.md) | Command kinds, visual families, capabilities, diagnostics, and payload IDs |

## Conformance language

`must` and `must not` are requirements. `should` identifies a recommended default whose deviation requires documented rationale. `may` grants permission. Descriptive text does not weaken a labeled `GSP-<DOMAIN>-NNN` requirement.

A conforming implementation identifies:

1. the exact GSP protocol version;
1. the transport profile;
1. a capability snapshot;
1. the requirement set claimed for each feature scope;
1. any adaptations and limits;
1. conformance evidence mapped to stable requirement IDs.

Protocol conformance, producer conformance, renderer conformance, query conformance, and transport conformance are independent claims.

## Authority and status

These chapters describe the target GSP 0.2 organization. Backend tables describe implementation evidence and never redefine the protocol. While the protocol major version is zero, a minor revision can break compatibility when the change is recorded in the requirement registry, specification, tests, and migration notes together.
