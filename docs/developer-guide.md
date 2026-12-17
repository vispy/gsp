# Developer guide

This guide is for two kinds of developers. **Producer implementers** build plotting libraries or applications that describe scenes. **Backend implementers** build renderers that draw those scenes. It shows where to start in the [specification](specification/index.md) and covers the ideas you need before you read the detailed chapters.

This guide summarises the specification. It does not replace it. If the two seem to disagree, the specification chapters and the requirement registry at `specs/requirements/requirements.json` are authoritative.

## The core idea

A producer describes a scene once. A renderer reports which parts it can draw, which parts it must adapt and which parts it cannot support. The specification overview gives this example: a scatter plot has point coordinates, a view and a mapping from data values to colors. A GPU window and an exported figure can both use that description, even when they draw different pixels.

## Protocol contract and implementation are separate

Keep two things apart:

- **The protocol contract.** This is the transport-independent GSP 0.2 lifecycle, records and rules in the specification. The words **must**, **must not**, **should** and **may** mark requirements.
- **An implementation.** This is a particular binding or backend. The [protocol lifecycle](specification/protocol.md) chapter says that Python classes are one binding of the protocol records, and that their module layout is not protocol semantics.

The version numbers are also separate. The current protocol version is **0.2**. The Python packages have their own release numbers. For example, `gsp-core` 1.0.0a1 advertises protocol 0.2. Don't use a package version to guess which protocol features are available.

### Independent conformance claims

The specification says that protocol acceptance and backend implementation are independent. If a rule is in the protocol, that does not mean every backend supports it. If a backend can draw something, that does not make the behavior part of the protocol. When you state conformance, say which kind of claim you are making: protocol-level meaning and data, or what a particular backend supports. To see how backends differ, compare the [backend profiles](specification/backend-profiles.md).

A missing field or rule in a chapter is an open documentation gap. It is not evidence that the behavior was removed. A breaking removal needs an explicit disposition in the requirement registry.

## Roles and lifecycle

The [protocol lifecycle](specification/protocol.md) defines two roles:

- A **producer** submits operations.
- A **GSP server** owns session state and executes accepted operations.

Backend implementers should read the lifecycle chapter first. Then read [capabilities](specification/capabilities.md) and [diagnostics and identifiers](specification/registries.md).

## Version negotiation

A protocol version is the pair `(major, minor)`. GSP 0.2 has major `0` and minor `2`. The lifecycle chapter sets these rules:

| Rule | Requirement |
|---|---|
| `GSP-LIFE-001` | Initialization must negotiate one version supported by both peers before any state-changing command executes. |
| `GSP-LIFE-002` | A peer must reject an unknown major version. During major `0`, a minor-version change may be breaking and must be identified explicitly in release and migration records. |
| `GSP-LIFE-003` | Capabilities refine a negotiated version; they never silently change the meaning of an accepted field. |

What this means in practice:

- No state-changing command may run before negotiation finishes.
- A minor version change during 0.x might be breaking. Check the release and migration records.

## Capability negotiation

Each session exposes a `CapabilitySnapshot`. It covers:

- protocol versions
- transports
- resource formats
- visual families
- transform placements
- query modes
- output formats
- extensions
- feature-specific limits

Its identity group includes `snapshot_id`, `server_name` and the negotiated protocol version. See [capabilities](specification/capabilities.md) for the full field list.

Planning happens before execution. A producer must not infer support from any of these:

- the backend's name
- imported symbols
- screenshots
- unrelated capabilities

To decide whether a feature is available, use the negotiated [protocol version](specification/protocol.md) and the capability snapshot.

## Diagnostics

The [capabilities and diagnostics](specification/capabilities.md) chapter and the [diagnostics and identifiers](specification/registries.md) chapter define how a renderer reports what it adapted or could not support, and how those reports are identified. Read them before you emit or interpret diagnostics. Don't rely on backend-specific messages.

## Where to go next

**Producer implementers** building a plotting library:

- [scene model](specification/scene.md)
- [resources](specification/resources.md)
- [visual families](specification/visuals.md)

**Backend implementers** building a renderer:

- [session lifecycle](specification/protocol.md)
- [capabilities](specification/capabilities.md)
- [diagnostics and identifiers](specification/registries.md)
- [backend profiles](specification/backend-profiles.md)

**Interaction developers:**

- [view and layout](specification/views-layout.md)
- [queries](specification/queries.md)

Note that a query must use the correct snapshot of a changing scene.

**Release and API information:**

- [Release readiness](release-readiness.md) covers release status.
- [Reference](reference.md) covers reference material.

Neither replaces the negotiated version and capabilities when you decide whether a feature is available at runtime.
