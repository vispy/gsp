# Concepts

The Graphics Server Protocol (GSP) follows one idea: **one scene, two renderers.** You describe a plot once. Datoviz shows it in an interactive GPU window, and Matplotlib renders it as a publication figure. This works because GSP defines what the data, marks, axes and camera *mean*, not how to draw them.

This page explains the core ideas. The [specification](specification/index.md) is normative: if the two disagree, follow the specification.

- **Users** (authoring plots, for example via VisPy2): read the scene, semantics and views sections.
- **Developers** (driving sessions from code): also read the capabilities and queries sections.
- **Implementers** (writing producers or backends): read everything, then follow the specification rule by rule.

## Protocol contract versus implementation

GSP material talks about two separate layers:

- The **protocol contract** is what the specification requires: identifier rules, required record fields, and validation behaviour. Rules carry stable IDs such as `GSP-SCENE-001`.
- An **implementation** is a particular producer or backend, such as VisPy2 authoring a figure, or a Datoviz or Matplotlib session rendering it. Implementations differ in what they support. The protocol gives them a way to report this ([capabilities](#capabilities-plan-before-you-execute)), so you do not have to guess.

For example, the specification says the scene "is not a required Python object graph". A Python library may still expose the scene as objects, but that is an implementation choice and not part of the contract.

## Scene and session

GSP separates *what to draw* from *who draws it*.

A **scene** describes what to draw. The project overview calls it an immutable snapshot that owns no window or native renderer. In the [scene model](specification/scene.md), the scene is semantic state built from accepted records, and it never holds backend handles.

A **session** owns backend resources. It reports the capabilities it supports and carries out rendering or interaction. Closing a session releases its resources.

Accepted scene state is held by a session. [Scene model](specification/scene.md) calls it "session-owned semantic state", and references must resolve within the relevant session state. This does not conflict with the overview's statement that you can inspect a scene before opening a backend session. One statement is about what the scene contains, the other about where accepted state is held. The specification has the exact rules.

## Semantic meaning across renderers

Because the scene records meaning rather than renderer calls, Datoviz and Matplotlib read the same description. Identity is one example of how the specification makes this exact:

- Each addressable entity has a non-empty identifier with no surrounding whitespace or control characters (`GSP-SCENE-001`).
- Two identifiers match only if their code points are exactly equal. Implementations must not case-fold or normalize them implicitly (`GSP-SCENE-002`).
- IDs must be unique among live entities of all core kinds, except where a command schema explicitly says otherwise (`GSP-SCENE-003`).

A reference that is missing, duplicated, stale, or points to the wrong kind of entity must produce a deterministic validation error. A backend must not quietly work around it.

## Views, resources and visuals

A scene is built from several kinds of entity. Each kind has its own chapter:

- [Resources](specification/resources.md) cover the data that visuals draw from, along with resource formats.
- [Visuals](specification/visuals.md) cover the marks that are drawn, grouped into visual families.
- [Views and layout](specification/views-layout.md) cover how drawing is arranged into panels and view space.

These kinds share the same identifier and reference rules described above.

In the Python binding (`gsp.protocol.resources`), resources are frozen records that are validated when they are created:

- `BufferResource` describes contiguous typed data with an `id`, `dtype`, `shape`, `byte_length` and at least one `usage` (`attribute`, `index`, `uniform`, `texture` or `readback`). Its mutability (`immutable`, `dynamic` or `stream`) defaults to immutable. Its locality (`client-memory`, `server-memory` or `external`) defaults to client memory. External resources must name an `external_source`. Non-contiguous buffers are rejected. If `data` is attached, its size must equal `byte_length`.
- `Texture2D` holds an immutable RGBA8 image: a C-contiguous `uint8` NumPy array of shape `(H, W, 4)` with positive dimensions.
- `AttributeSource` points a visual at attribute data inside a buffer. It uses `resource_id`, `dtype` and `shape`, a non-negative `offset_bytes` and an optional positive `stride_bytes`.

These classes are one binding of the records, so their module layout is not part of the contract. For exact field definitions, read the linked chapters.

## Capabilities: plan before you execute

Each session exposes a `CapabilitySnapshot` ([capabilities](specification/capabilities.md)). It covers:

- protocol versions, transports and resource formats
- visual families, transform placements and query modes
- output formats, extensions and feature-specific limits

Its identity fields include `snapshot_id`, `server_name` and the negotiated protocol version.

Read the snapshot *before* you execute anything. A producer must not infer support from a backend's name, its imported symbols, screenshots, or unrelated capabilities. Being "Matplotlib" or "Datoviz" guarantees no feature. Check the snapshot of the session you actually opened.

## Queries: asking what is at a point

A capability snapshot says what a session *can* do. A [query](specification/queries.md) asks what *is* there: which semantic or rendered contribution exists at a coordinate in a panel. A `QueryRequest` states:

- `id`: the request identity (required)
- `panel_id`: the panel being queried (required)
- `coordinate`: a finite pair (required)
- `coordinate_space`: for example, panel logical pixels
- the scope, hit policy and desired payloads

The scope can be data visuals, guides, or all rendered contributions. A backend may support some scopes and not others, so check the session's `CapabilitySnapshot` for its query modes instead of assuming.

## Where to go next

- [Specification overview](specification/index.md)
- [Scene model](specification/scene.md)
- [Resources](specification/resources.md), [Visuals](specification/visuals.md), [Views and layout](specification/views-layout.md)
- [Capabilities and diagnostics](specification/capabilities.md)
- [Queries and readback](specification/queries.md)
- [Protocol and backends](protocol-and-backends.md)
