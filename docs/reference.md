# Reference

This page helps implementers find the right chapter. It does not define an API or add rules. Each link goes to a normative chapter, and that chapter states the exact requirements. The full chapter list is in the [specification map](specification/index.md#specification-map).

The protocol version is **0.2**. Package release numbers are separate. For example, `gsp-core` 1.0.0a1 advertises protocol 0.2. To decide whether a feature is available in a session, use the negotiated [protocol version](specification/protocol.md) and the advertised [capabilities](specification/capabilities.md). Don't use a package version for this.

<span id="chapters-by-task"></span>
<span id="chapter-summary"></span>

## Start from your task

<span id="build-a-plotting-library"></span>
<span id="coordinates-axes-and-guides"></span>
<span id="specialized-geometry"></span>
<span id="text"></span>

### Producers (plotting libraries)

You describe a scene once, and renderers decide how they can draw it.

1. Read the [scene model](specification/scene.md) to learn which records you author and how their states relate.
2. Read [resources and data](specification/resources.md) to learn how visuals reference buffers, textures and virtual sources.
3. Read [visual semantics](specification/visuals.md) for the shared rules and for each visual family you emit.
4. Read [views, transforms and layout](specification/views-layout.md) for coordinate spaces and navigation.
5. Read the specialized chapters only for the features you use: [coordinate transforms](specification/xform.md), [twin and secondary axes](specification/axes2.md), [3D axes](specification/axes3d.md), [polar guides](specification/polar-guides.md), [text markup](specification/text-markup.md), [explicit rectangle paints](specification/path-paint.md), [atomic surface quads](specification/surface-quads.md), [mixed coordinates](specification/mixed-coordinates.md) and [detached UTC calendar axes](specification/calendar.md).

A protocol rule defines valid meaning and data. Your library may or may not offer a convenience API for that rule.

<span id="implement-a-renderer"></span>
<span id="implement-interaction"></span>

### Backend authors (renderers)

You consume scenes, draw them and report how faithfully you support them.

1. Read the [protocol lifecycle](specification/protocol.md) for sessions, commands, batches, execution and shutdown.
2. Read [capabilities and diagnostics](specification/capabilities.md) to learn how to advertise strict, adapted, partial or no support and how to report failures.
3. Read the [normative registries](specification/registries.md) for command kinds, visual families, capability and diagnostic identifiers.
4. Implement the [visual semantics](specification/visuals.md) and [views, transforms and layout](specification/views-layout.md) for the features you advertise.
5. If you support readback, read [queries and readback](specification/queries.md).
6. Compare your posture with the existing [backend profiles](specification/backend-profiles.md).

### Transport implementers

You carry the protocol between producer and renderer.

1. Read [transports and extensions](specification/transports-extensions.md) for encoding independence, the local transport, manifests and data sources.
2. Read the [protocol lifecycle](specification/protocol.md) for the session, command and batch structure that you carry.
3. Read [resources and data](specification/resources.md) for data locality and virtual sources.
4. Use the [normative registries](specification/registries.md) for command kinds and payload IDs.

<span id="four-kinds-of-information"></span>

## Keep five concerns separate

These concerns live in different chapters and answer different questions.

| Concern | Question it answers | Chapter |
|---|---|---|
| Records | What is in the scene: identifiers, panels, views, visuals, guides and their state relationships? | [Scene model](specification/scene.md) |
| Lifecycle | When and in what order do sessions, commands and batches take effect? | [Protocol lifecycle](specification/protocol.md) |
| Resources | Where does the data live: buffers, textures, locality and virtual sources? | [Resources and data](specification/resources.md) |
| Capabilities | What does this renderer support, adapt or reject, and how is that negotiated? | [Capabilities and diagnostics](specification/capabilities.md) |
| Queries | What can be read back from a panel, and from which snapshot? | [Queries and readback](specification/queries.md) |

A query capability is separate from the matching rendering capability. A backend can draw a feature without supporting queries on it. A query must use the correct snapshot of a changing scene.

<span id="1-protocol-contract"></span>
<span id="2-registries"></span>
<span id="3-backend-profiles"></span>
<span id="4-implementation-evidence"></span>

## Contract, registry and evidence

- **Contract.** The chapters define the protocol. The words **must**, **must not**, **should** and **may** state requirements. See [conformance language](specification/index.md#conformance-language).
- **Requirement registry.** `specs/requirements/requirements.json` records accepted requirements. If a field or rule is missing from a chapter, treat it as an open documentation gap, not as a removal. A breaking removal needs an explicit disposition in the registry.
- **Evidence.** [Backend profiles](specification/backend-profiles.md) and package advertisements show what one implementation claims. They never redefine the protocol.

Protocol, producer, renderer, query and transport conformance are independent claims.
