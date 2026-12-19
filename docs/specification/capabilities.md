# Capabilities and diagnostics

Suppose a producer wants to show a scalar image with a colorbar, then let users pick values on it. Before sending anything, it needs to know whether this session will render that exactly, render an approximation, or refuse. The session's `CapabilitySnapshot` gives that answer. A producer must not infer support from a backend name, imported symbols, screenshots, or unrelated capabilities.

This chapter covers the snapshot itself, how planning uses it to decide each request, and how sessions report problems through diagnostics. The snapshot's field groups and the `GSP-CAP-*` rules form the protocol contract. How a backend works out its support is an implementation detail.

## Capability snapshot

A snapshot is an immutable, identified record. It covers protocol versions, transports, resource formats, visual families, transform placements, query modes, output formats, extensions, and feature-specific limits. Think of it as a checklist the producer reads before anything runs: planning happens before execution. If support or limits change, the server issues a snapshot with a new ID (`GSP-CAP-001`).

### Field groups<span id="capabilitysnapshot"></span>

| Field group | Required contents |
|---|---|
| identity | `snapshot_id`, `server_name`, negotiated protocol version |
| transport | active transport plus supported transport profiles |
| data | buffer dtypes, texture formats, localities, source kinds, limits |
| rendering | visual families plus feature-specific capability IDs |
| views | transform, layout, navigation, View2D/View3D capabilities |
| queries | scopes, hit policies, payload kinds, ordering guarantees |
| output | display/offscreen/publication formats and size policies |
| extensions | accepted extension IDs and versions |
| security | redaction and execution/fetch policies |
| metadata | backend/profile version and non-semantic evidence identifiers |

The `queries` group is what the [Queries and readback](queries.md) chapter relies on when planning panel queries. Query support is negotiated separately from rendering; a producer checks the scopes, hit policies, and payload kinds listed in [QueryRequest fields](queries.md#queryrequest) against this group before sending a request.

### Rules for every field group

| Rule | Requirement |
|---|---|
| `GSP-CAP-001` | A capability snapshot is immutable and has a stable identity for its contents. Changed support or limits require a new snapshot ID. |
| `GSP-CAP-002` | Capability IDs are registered semantic strings. Backend function names and private implementation flags are not protocol capabilities. |
| `GSP-CAP-003` | A coarse family capability never implies optional fields, materials, queries, guides, layouts, outputs, or interaction capabilities. |
| `GSP-CAP-004` | Numeric limits are explicit and non-negative. Zero means unavailable only where the field contract says so; absence is not guessed as unlimited. |

### Python snapshot identity

In the Python reference implementation, generated IDs use the reserved prefix `capabilities:v1:`. The ID is a hash of every field except the ID itself, including nested limits and JSON metadata, with mapping keys sorted.

- Treat metadata as immutable. To change a field, construct a new record with `dataclasses.replace`; generated IDs are recomputed on replacement.
- A server that supplies its own ID outside this namespace is responsible for its uniqueness and must supply a fresh ID whenever support changes.
- Consumers should compare IDs as opaque strings.

## Deciding a request

Two things work together here. A profile summarizes the evidence for a whole feature. A planner decides what to do with one specific request. A renderer with partial support for a feature can therefore accept one request inside its supported subset and reject another request for the same feature.

### Profile states

| Profile state | Required behavior |
|---|---|
| Strict | Execute the stated semantics without a declared deviation and with current conformance evidence. |
| Adapted | Execute a documented approximation and expose the adaptation. |
| Partial | Accept only an enumerated subset and reject requests outside it. |
| Unsupported | Reject or omit the capability deterministically. |
| Blocked | Do not advertise the capability as supported, because required correctness or stability evidence is absent. |

### Planning rules

- Adaptation must never silently discard a requested semantic field. Deactivating or simplifying a feature requires a structured explanation; a fatal incompatibility rejects the operation.
- Planning evaluates the complete requested feature combination. Individually supported fields do not prove their combination. Under the default policy, an unsupported required feature is rejected before native execution. (`GSP-CAP-005`)
- `blocked` and `not-assessed` are documentation/profile states, not executable success outcomes. A runtime snapshot omits or rejects those capabilities. (`GSP-CAP-006`)

### Planning record

The Python reference implementation records an individual choice in `AdaptationDecision`. Its `AdaptationOutcome` values are `accept`, `simplify`, `deactivate`, and `reject`; every choice except `accept` requires a diagnostic.

Across the whole plan, beyond that single Python record, each decision needs the following information:

| Field | Type | Meaning |
|---|---|---|
| `feature_id` | capability/requirement ID | Requested behavior. |
| `entity_id` | public entity ID or null | Affected record. |
| `outcome` | strict/adapted/deactivated/unsupported | Planned disposition. |
| `diagnostics` | tuple of `Diagnostic` | Required for every non-strict outcome. |
| `dependencies` | capability IDs | Exact support intersection used. |

The plan-level `outcome` values and the Python `AdaptationOutcome` values are separate vocabularies. This chapter does not define a mapping between them.

## Diagnostics

When something cannot be done as requested, the session says so with a diagnostic: a stable code, a severity, the affected operation or entity, and an explanatory payload. Diagnostics distinguish validation failure, unsupported capability, declared adaptation, stale state, execution failure, and security rejection.

Console logs may supplement diagnostics but do not replace them. A query miss is a valid result; it must not be used to represent unsupported behavior or an execution error.

### Diagnostic fields<span id="diagnostic"></span>

| Field | Type | Required/default |
|---|---|---|
| `code` | registered diagnostic code | required |
| `severity` | info/warning/error/fatal | required |
| `category` | validation/capability/adaptation/stale/execution/security | required |
| `message` | non-empty human-readable string | required |
| `operation_id` | command/query/frame ID or null | default null |
| `entity_id` | public semantic ID or null | default null |
| `feature_id` | capability/requirement ID or null | default null |
| `data` | typed, redacted JSON-compatible payload | default empty |

### Diagnostic rules

| Rule | Requirement |
|---|---|
| `GSP-CAP-007` | Stable behavior is machine-readable through `code` and typed data; applications must not need to parse message text. Diagnostic codes are never reused for different conditions. |
| `GSP-CAP-008` | Backend exceptions, native signals, timeouts, and teardown failures are execution failures. They cannot be converted into an unsupported capability after execution began. |
| `GSP-CAP-009` | Diagnostic payloads comply with the negotiated redaction profile. Secrets, raw credentials, sensitive local paths, DNS results, and private native handles are excluded or replaced by stable redaction tokens. |

## Checking feature combinations<span id="capability-dependency-examples"></span>

Because one family capability never implies the others (`GSP-CAP-003`), a single visible result usually depends on several independent checks. The scalar image with a colorbar from the opening needs all five listed below.

| Requested operation | Minimum independent checks |
|---|---|
| point display | point geometry, coordinate space/view, color/size fields, presentation target |
| scalar image colorbar | scalar image, normalization, named colormap, colorbar guide, layout |
| strict 3D mesh | View3D projection, DATA/NDC placement, mesh material, opaque depth, culling |
| guide query | guide rendering, resolved guide layout, guide query scope/payload |
| mesh triangle pick | mesh render scope, query scope, identity payload, snapshot freshness; geometry/facing separately |

Support tables and backend profiles use the same separation as runtime planning. Protocol acceptance, producer coverage, rendering, query/readback, output, and evidence are distinct. (`GSP-CAP-010`)

## Scene and host extension capabilities

The table below gives the meaning of each optional identifier, which is the protocol contract. Which backends advertise them is listed separately afterward; that describes availability in the current alpha, not protocol requirements.

| Identifier | Identifies | Requires | Does not imply |
|---|---|---|---|
| `scene.figure_image_layers.v1` | The limited offscreen profile in the [scene model](scene.md#optional-figure-image-layers) | — | Coordinated navigation, resize, or layer-aware picking |
| `scene.frame_updates.v1` | Synchronous preparation and coordinated views/layers/resize | — | Layer-aware picking, asynchronous composition, or general Matplotlib artist extraction |
| `scene.frame_outcomes.v1` | Paired synchronous terminal notifications on coordinated frames | `scene.frame_updates.v1` | Physical presentation (neither does `scene.frame_updates.v1`) |
| `scene.frame_data_updates.v1` | Limited point and image replacements accepted together with a coordinated `SOURCE` frame | `scene.frame_updates.v1` | Topology changes, other visual families, or partial buffer uploads |
| `host.events.v1` | Owner-thread `show` of a rendered scene and a limited `process_events` | — | `output.capture.png.v1`, a timer or toolbar facility, or physical presentation |
| `output.capture.png.v1` | Completed PNG readback of an accepted scene | — | `host.events.v1`, a timer or toolbar facility, or physical presentation |

Further constraints:

- Neither `scene.figure_image_layers.v1` nor `scene.frame_updates.v1` advertises layer-aware picking, asynchronous composition, or general Matplotlib artist extraction.
- With `scene.frame_updates.v1`, hosted display also requires a registered preparer and the backend's input/window path.
- With `scene.frame_data_updates.v1`, point count and dimension and RGBA8 image shape are retained: a replacement cannot change them.
- Frame sessions that do not use `scene.frame_outcomes.v1` may omit outcomes.

Current alpha availability:

- Datoviz advertises `scene.figure_image_layers.v1` only when the required public image, field, attachment and render-suspension APIs are present.
- Matplotlib advertises its reference path for `scene.figure_image_layers.v1`.

## Related chapters

- [Queries and readback](queries.md): the panel-query model, negotiated separately from rendering.
- [QueryRequest fields](queries.md#queryrequest): the scopes, hit policies, and payload kinds to check against this snapshot.
- [Capability snapshot](#capability-snapshot): field groups and `GSP-CAP-*` rules in this chapter.
