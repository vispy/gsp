# Reference

Choose a task below to find the chapter that defines the records you send and the capabilities a renderer needs. For the full list of chapters, see the [specification map](specification/index.md#specification-map).

## Versions and feature availability

| Item | Rule |
|---|---|
| Protocol version | **0.2** |
| Package release numbers | Separate from the protocol version. For example, `gsp-core` 1.0.0a1 advertises protocol 0.2. |
| Whether a feature is available in a session | Decided by the negotiated [protocol version](specification/protocol.md) and the advertised [capabilities](specification/capabilities.md). Never decided by a package version. |

<span id="chapters-by-task"></span>
<span id="chapter-summary"></span>

## Start from your task

Find your role and read its chapters in order.

<span id="build-a-plotting-library"></span>

### Producers (plotting libraries)

You describe a scene once, and each renderer decides how it can draw that scene.

| Step | Chapter | What you learn |
|---|---|---|
| 1 | [Scene model](specification/scene.md) | Which records you author and how their states relate. |
| 2 | [Resources and data](specification/resources.md) | How visuals reference buffers, textures and virtual sources. |
| 3 | [Visual semantics](specification/visuals.md) | The shared rules, and the rules for each visual family you emit. |
| 4 | [Views, transforms and layout](specification/views-layout.md) | Coordinate spaces and navigation. |

After that, read a specialized chapter only if you use its feature. For the secondary y-axis example, that means [twin and secondary axes](specification/axes2.md).

<span id="coordinates-axes-and-guides"></span>
<span id="specialized-geometry"></span>
<span id="text"></span>

| Feature area | Chapters |
|---|---|
| Coordinates | [Coordinate transforms](specification/xform.md), [mixed coordinates](specification/mixed-coordinates.md) |
| Axes and guides | [Twin and secondary axes](specification/axes2.md), [3D axes](specification/axes3d.md), [polar guides](specification/polar-guides.md), [detached UTC calendar axes](specification/calendar.md) |
| Drawing | [Text markup](specification/text-markup.md), [explicit rectangle paints](specification/path-paint.md), [atomic surface quads](specification/surface-quads.md) |

A protocol rule defines what meaning and data are valid. Your library may or may not offer a convenience API for that rule.

<span id="implement-a-renderer"></span>

### Backend authors (renderers)

You consume scenes, draw them and report how faithfully you support them.

| Step | Chapter | What you learn |
|---|---|---|
| 1 | [Protocol lifecycle](specification/protocol.md) | Sessions, commands, batches, execution and shutdown. |
| 2 | [Capabilities and diagnostics](specification/capabilities.md) | How to advertise strict, adapted, partial or no support, and how to report failures. |
| 3 | [Normative registries](specification/registries.md) | Identifiers for command kinds, visual families, capabilities and diagnostics. |
| 4 | [Visual semantics](specification/visuals.md) and [views, transforms and layout](specification/views-layout.md) | What to implement for each feature you advertise. |
| 5 | [Queries and readback](specification/queries.md) | Use this for pointer queries, picking or readback. |
| 6 | [Backend profiles](specification/backend-profiles.md) | How your level of support compares with existing backends. |

<span id="implement-interaction"></span>

### Interaction implementers

You handle navigation and read results back from panels.

| Step | Chapter | What you learn |
|---|---|---|
| 1 | [Views, transforms and layout](specification/views-layout.md) | Coordinate spaces, navigation and resolved layout. |
| 2 | [Queries and readback](specification/queries.md) | Result states, payloads and snapshot coherence. |
| 3 | [Capabilities and diagnostics](specification/capabilities.md) | Query support is advertised separately from rendering support. |

### Transport implementers

You carry the protocol between producer and renderer.

| Step | Chapter | What you learn |
|---|---|---|
| 1 | [Transports and extensions](specification/transports-extensions.md) | Encoding independence, the local transport, manifests and data sources. |
| 2 | [Protocol lifecycle](specification/protocol.md) | The session, command and batch structure you carry. |
| 3 | [Resources and data](specification/resources.md) | Data locality and virtual sources. |
| 4 | [Normative registries](specification/registries.md) | Command kinds and payload IDs. |

<span id="four-kinds-of-information"></span>

## Keep five concerns separate

Each concern answers a different question and has its own chapter.

| Concern | Question it answers | Chapter |
|---|---|---|
| Records | What is in the scene: identifiers, panels, views, visuals, guides and their state relationships? | [Scene model](specification/scene.md) |
| Lifecycle | When and in what order do sessions, commands and batches take effect? | [Protocol lifecycle](specification/protocol.md) |
| Resources | Where does the data live: buffers, textures, locality and virtual sources? | [Resources and data](specification/resources.md) |
| Capabilities | What does this renderer support, adapt or reject, and how is that negotiated? | [Capabilities and diagnostics](specification/capabilities.md) |
| Queries | What can be read back from a panel, and from which snapshot? | [Queries and readback](specification/queries.md) |

A query capability is separate from the matching rendering capability, so a backend can draw a feature without supporting queries on it. A query must use the correct snapshot of a changing scene.

<span id="1-protocol-contract"></span>
<span id="2-registries"></span>
<span id="3-backend-profiles"></span>
<span id="4-implementation-evidence"></span>

## Contract, registry and evidence

Three sources carry different authority:

| Source | What it establishes | How to treat it |
|---|---|---|
| Contract (the chapters) | The protocol itself. The words **must**, **must not**, **should** and **may** state requirements; see [conformance language](specification/index.md#conformance-language). | A feature described in a chapter is part of the target contract. |
| Requirement registry, [`specs/requirements/requirements.json`](https://github.com/vispy/gsp/blob/main/specs/requirements/requirements.json) | The accepted requirements. | If a field or rule is missing from a chapter, treat it as an open documentation gap, not as a removal. A breaking removal needs an explicit disposition in the registry. |
| Evidence: [backend profiles](specification/backend-profiles.md) and package advertisements | What one implementation claims. | Evidence never redefines the protocol. A feature is available in the current alpha packages only if an implementation advertises it. |

Protocol, producer, renderer, query and transport conformance are independent claims.
