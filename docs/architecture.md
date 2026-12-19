# Architecture

A VisPy2 script can display a scatter plot in a Datoviz window and export the same plot through Matplotlib. Follow the scene from the Python call to each renderer. For definitions, see [concepts](concepts.md). For exact rules, see the [specification](specification/index.md).

## The pipeline at a glance

<div class="gsp-architecture-line" role="img" aria-label="A producer authors a scene. The caller opens a session that uses an adapter and renderer."><div><strong>Producer</strong><span>VisPy2</span></div><b aria-hidden="true">→</b><div><strong>Scene</strong><span>Semantic snapshot</span></div><b aria-hidden="true">→</b><div><strong>Session</strong><span>Caller-owned</span></div><b aria-hidden="true">→</b><div><strong>Adapter</strong><span>Backend package</span></div><b aria-hidden="true">→</b><div><strong>Renderer</strong><span>Datoviz / Matplotlib</span></div></div>

Read it from left to right. The meaning is fixed first, resources are acquired next, and native drawing happens last.

## Stage by stage

| Stage | What it does | Where its responsibility ends |
|---|---|---|
| **Producer** (a plotting library such as VisPy2) | Turns user intent into scene records. Plans against the capabilities of the session it actually opened. | Never relies on a backend name. |
| **Scene** | Says *what* to draw: resources, views, visuals, guides, panels and layout. It is an immutable snapshot that you can inspect before any session exists. See the [scene model](specification/scene.md). | Owns no window, native renderer or backend handle. It is not a required Python object graph. |
| **Session** | Opened by the caller with `gsp.open_session(...)`. Holds backend resources and accepted semantic state, and reports its capabilities. | The caller owns its lifetime. Closing it, for example at the end of a `with` block, releases everything it owns. |
| **Adapter** (a backend package) | Translates scene records into drawing commands. Reports any change it makes, such as substituting an available font. | Refuses what it cannot realize. Never silently draws something else. |
| **Renderer** | Datoviz draws interactively on the GPU. Matplotlib provides reference rendering and publication files. | GSP is the contract, and the renderer is the engine. |

## What a scene means versus what a session holds <span id="semantic-contract-versus-resources-and-lifecycle"></span>

These are two separate concerns. Keep them apart when you read or extend GSP.

| Semantic contract (scene) | Resources and lifecycle (session) |
|---|---|
| Identifiers and references (`GSP-SCENE-001` to `004`) | Backend handles, GPU memory, windows, files |
| Visual families, views, guides, layout intent | Native objects that may be retained or rebuilt |
| The same meaning for every renderer | Released on close or shutdown |

Ownership connects the two. Once the session accepts records, these rules apply:

- **The session owns accepted records** (`GSP-SCENE-005`). If the producer later changes its local copy, the accepted records stay the same until it sends an update command.
- **Revisions count semantic changes only.** Each accepted semantic update increments an entity's revision exactly once. Internal rebuilds do not.
- **Updates replace whole records.** An update validates a complete replacement record (`GSP-SCENE-011`).
- **Public IDs stay authoritative.** Whatever the adapter does natively, identity, ordering, query attribution and diagnostics are still expressed through public semantic IDs (`GSP-SCENE-012`).

## Capability planning

Each session exposes a `CapabilitySnapshot`. It lists protocol versions, transports, resource formats, visual families, query modes, output formats, extensions and limits. You can plan with it in two ways:

- Read it before you execute anything.
- Pass the features you need to `open_session(require={...})`, so the session fails early if it cannot provide them.

Many scene features are opt-in, such as fixed aspect, log scales, legends and MSAA. Adapters advertise these features. When asked for one, an adapter either honours it or openly refuses or adapts it. See [capabilities and diagnostics](specification/capabilities.md).

## Queries and snapshot freshness

A capability snapshot says what a session *can* do. A query asks what *is* at a coordinate in a panel. A query answer is only valid for a specific state. Any layout, view or resource revision that affects a query is included in snapshot freshness checks. Earlier results may be stale after navigation, a resize or an update. Query modes and scopes are capabilities too. See [queries and readback](specification/queries.md).

## What runs today and what is not ready <span id="current-alpha-versus-transport-architecture"></span>

**In the Python packages.** Everything runs in process. A caller holds a session in Python, and the session drives an installed Datoviz or Matplotlib backend. Install the [Python packages from PyPI](protocol-and-backends.md#install-and-discover). Optional extensions, such as figure image layers and coordinated frame updates, also run in process. They add no remote transport or command-server contract.

**Not ready yet.** The capability snapshot already names transports, so the model can describe a transport later. However, remote rendering, a general command server and arbitrary extensions are not ready for use. Do not design producers or adapters around them yet.

## Where to go next

- [Concepts](concepts.md)
- [Scene model](specification/scene.md)
- [Resources](specification/resources.md), [Visuals](specification/visuals.md), [Views and layout](specification/views-layout.md)
- [Capabilities and diagnostics](specification/capabilities.md)
- [Queries and readback](specification/queries.md)
- [Protocol and backends](protocol-and-backends.md)
