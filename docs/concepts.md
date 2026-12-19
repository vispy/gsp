# Concepts

A **scene** describes the data, marks, axes and camera in a plot. A **backend** draws the scene. The Graphics Server Protocol (GSP) lets a producer such as VisPy2 send that description to different backends, so you can explore a plot in Datoviz and export it through Matplotlib.

The [specification](specification/index.md) is normative. If this page and the specification disagree, follow the specification.

| Reader | What to read |
|---|---|
| **Users** (authoring plots, for example via VisPy2) | The scene, semantics and views sections |
| **Developers** (driving sessions from code) | The sections above, plus capabilities and queries |
| **Implementers** (writing producers or backends) | Everything, then the specification rule by rule |

<span id="protocol-contract-versus-implementation"></span>

## What the protocol requires, and what implementations choose

GSP material talks about two separate layers:

- The **protocol contract** is what the specification requires: identifier rules, required record fields, and validation behaviour. Each rule has a stable ID, such as `GSP-SCENE-001`.
- An **implementation** is a particular producer or backend. Examples are VisPy2 authoring a figure, or a Datoviz or Matplotlib session rendering it. Implementations differ in what they support. They report this through [capabilities](#capabilities-plan-before-you-execute), so you do not have to guess.

For example, the specification says the scene "is not a required Python object graph". A Python library may still expose the scene as objects. That is the library's choice, and it is not part of the contract.

<span id="scene-and-session"></span>

## Scenes describe, sessions draw

GSP separates *what to draw* from *who draws it*.

| | Scene | Session |
|---|---|---|
| Role | Describes what to draw | Owns backend resources and carries out rendering or interaction |
| Contents | Semantic state built from accepted records ([scene model](specification/scene.md)) | Reports the capabilities it supports |
| Backend handles | Never holds them. The project overview calls the scene an immutable snapshot that owns no window or native renderer. | Holds them. Closing a session releases its resources. |

Two statements can look contradictory, but they answer different questions:

- *What does a scene contain?* Semantic state only, so you can inspect it before opening a backend session.
- *Where is accepted state held?* In a session. The [scene model](specification/scene.md) calls it "session-owned semantic state", and references must resolve within the relevant session state.

The specification has the exact rules.

<span id="semantic-meaning-across-renderers"></span>

## Same meaning in every renderer: identity rules

The scene records meaning rather than renderer calls, so Datoviz and Matplotlib read the same description. Identifiers show how precisely the specification pins this meaning down:

| Rule | Requirement |
|---|---|
| `GSP-SCENE-001` | Each addressable entity has a non-empty identifier with no surrounding whitespace or control characters. |
| `GSP-SCENE-002` | Two identifiers match only if their code points are exactly equal. Implementations must not case-fold or normalize them implicitly. |
| `GSP-SCENE-003` | IDs must be unique among live entities of all core kinds, except where a command schema explicitly says otherwise. |

A reference that is missing, duplicated, stale, or points to the wrong kind of entity must produce a deterministic validation error. A backend must not quietly work around it.

<span id="views-resources-and-visuals"></span>

## What a scene contains: resources, visuals and views

A scene is built from several kinds of entity, each covered in its own chapter. All of them follow the identifier and reference rules above.

| Entity | Covers | Chapter |
|---|---|---|
| Resources | The data that visuals draw from, and resource formats | [Resources](specification/resources.md) |
| Visuals | The marks that are drawn, grouped into visual families | [Visuals](specification/visuals.md) |
| Views and layout | How drawing is arranged into panels and view space | [Views and layout](specification/views-layout.md) |

### Resources in the Python binding

In the Python binding (`gsp.protocol.resources`), resources are immutable records, and they are validated when you create them:

| Class | Describes | Fields and constraints |
|---|---|---|
| `BufferResource` | Contiguous typed data | `id`, `dtype`, `shape`, `byte_length`, and at least one `usage`: `attribute`, `index`, `uniform`, `texture` or `readback`. Mutability is `immutable`, `dynamic` or `stream` (default: immutable). Locality is `client-memory`, `server-memory` or `external` (default: client memory). External resources must name an `external_source`. Non-contiguous buffers are rejected. If `data` is attached, its size must equal `byte_length`. |
| `Texture2D` | An immutable RGBA8 image | A C-contiguous `uint8` NumPy array of shape `(H, W, 4)` with positive dimensions. |
| `AttributeSource` | Where a visual finds attribute data inside a buffer | `resource_id`, `dtype` and `shape`, a non-negative `offset_bytes`, and an optional positive `stride_bytes`. |

These classes are one binding of the records, so their module layout is not part of the contract. For exact field definitions, read the linked chapters.

<span id="capabilities-plan-before-you-execute"></span>

## Check what a session supports before you run anything

Each session exposes a `CapabilitySnapshot` ([capabilities](specification/capabilities.md)):

| Part | Contents |
|---|---|
| Identity | `snapshot_id`, `server_name` and the negotiated protocol version |
| Protocol and data | Protocol versions, transports and resource formats |
| Drawing and interaction | Visual families, transform placements and query modes |
| Output and limits | Output formats, extensions and feature-specific limits |

Read the snapshot *before* you run anything. A producer must not infer support from a backend's name, its imported symbols, screenshots, or unrelated capabilities. Being "Matplotlib" or "Datoviz" guarantees no feature. Check the snapshot of the session you actually opened.

<span id="queries-asking-what-is-at-a-point"></span>

## Ask what is at a point with queries

A capability snapshot says what a session *can* do. A [query](specification/queries.md) asks what *is* there: which semantic or rendered contribution exists at a coordinate in a panel. A `QueryRequest` states:

| Field | Meaning | Required |
|---|---|---|
| `id` | The request identity | Yes |
| `panel_id` | The panel being queried | Yes |
| `coordinate` | A finite pair | Yes |
| `coordinate_space` | For example, panel logical pixels | |
| Scope, hit policy, desired payloads | What to search and what to return | |

The scope can be data visuals, guides, or all rendered contributions. A backend may support some scopes and not others. Check the query modes in the session's `CapabilitySnapshot` instead of assuming.

## Where to go next

- [Specification overview](specification/index.md)
- [Scene model](specification/scene.md)
- [Resources](specification/resources.md), [Visuals](specification/visuals.md), [Views and layout](specification/views-layout.md)
- [Capabilities and diagnostics](specification/capabilities.md)
- [Queries and readback](specification/queries.md)
- [Protocol and backends](protocol-and-backends.md)
