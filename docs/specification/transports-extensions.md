# Transports and extensions

A server can receive a `CommandBatch` successfully and still reject one of its commands. The transport must return that rejection to the client unchanged.

These rules also apply to [in-process calls](#in-process-transport). See [related chapters](#related-chapters) for command types and backend support.

<span id="encoding-independence"></span>

## What every transport preserves

The meaning of the protocol does not depend on the transport or the encoding. Every transport preserves command order, identifiers, resource metadata, result states, diagnostics, and capability negotiation.

| Rule | Requirement |
|---|---|
| `GSP-XPORT-001` | A transport preserves record types, field values, ordering, identities, numeric meaning, result states, and diagnostics. |
| `GSP-XPORT-002` | Transport success only means the exchange succeeded. It does not turn a rejected or failed protocol result into success. |
| `GSP-XPORT-003` | Size, timeout, authentication, and backpressure policies are explicit transport/profile limits. |

## In-process transport

`InProcessTransport` forwards native `CommandBatch` objects to an `InProcessGSPServer`. It can carry NumPy and memory-view-compatible payloads without requiring serialization. This avoids the cost of mandatory JSON/base64 encoding, but on its own it does not guarantee zero-copy behavior.

Direct calls do not skip any checks. The in-process boundary performs the same validation, capability planning, sequencing, diagnostics, and state transitions as any other transport (`GSP-XPORT-004`).

<span id="in-process-ownership"></span>

### Who owns the data

The producer keeps its local objects. The server accepts semantic values under documented copy or borrow rules. Borrowed memory must declare its lifetime and immutability requirements. If no such profile is declared, the server may copy.

In the current Python implementation:

| Data | Behavior |
|---|---|
| Array values for visuals, Texture2D, scalar color encodings, and affine transforms | Semantic records hold their own immutable array values. Later changes to caller storage do not affect them. |
| Read-only view of mutable storage owned by the caller | Copied. |
| Explicitly borrowed buffer resource | Keeps the lifetime contract it declared. |

### Point update extension

`PointUpdateSession` is an optional local extension, advertised as `scene.update.points.v1`. It replaces values on one existing visible point visual while keeping that visual's structural bindings and native resource identity. Scene revisions start at zero and advance only after a render/update has been published successfully. This extension does not imply a command server or a remote transport.

## Debug JSON

Debug JSON is meant for fixtures, replay, diagnostics, and simple exchange. Typed binary arrays need explicit dtype, shape, and byte-order information, plus validated base64 chunk rules. The debug encoding must never become the authority on what in-memory protocol values mean.

### Debug typed array envelope

| Field | Type | Meaning |
|---|---|---|
| `dtype` | registered explicit dtype | scalar representation |
| `shape` | non-negative integer tuple | array dimensions |
| `byte_order` | little/big/not-applicable | numeric byte order |
| `encoding` | base64 | debug payload encoding |
| `chunks` | ordered strings, each within a size limit | complete payload chunks |
| `byte_length` | non-negative integer | expected decoded length |
| `checksum` | algorithm/value or null | optional fixture integrity |

Before building an array, the decoder checks the metadata, the chunk vocabulary and limits, the decoded byte length, and that dtype×shape matches that size (`GSP-XPORT-005`). Unknown fields are handled by the forward-compatibility policy that the fixture schema states explicitly.

<span id="reserved-transport-classes"></span>

### Transports not yet available

Binary IPC and production remote transports are reserved in the architecture. They do not exist until an implementation profile and conformance tests are in place.

A session does not advertise a reserved transport name unless there is an accepted profile for it. An older HTTP renderer that lacks the current session, capability, query, and diagnostic semantics is not a GSP remote transport (`GSP-XPORT-006`).

## Extensions

An extension declares a stable identifier, version, kind, schema, capability requirements, implementation declarations, a fallback policy and, where relevant, a query contract. Static validation runs before any extension executes.

An unsupported extension produces an explicit diagnostic. A manifest cannot authorize arbitrary code execution, credential lookup, network access, or filesystem access. Each of these needs its own separately accepted and advertised policy.

### ExtensionManifest

| Field | Type | Required |
|---|---|---:|
| `id` | reverse-domain-style stable identifier | yes |
| `version` | semantic version | yes |
| `kind` | registered extension kind | yes |
| `schema_id` | versioned schema identifier | yes |
| `requires` | capability/version constraints | yes, may be empty |
| `implementations` | declarative implementation descriptors | yes |
| `fallback` | reject/deactivate/adapt policy | yes |
| `query_contracts` | payload IDs and schemas | when applicable |
| `security` | requested effects/localities/policies | yes |

| Rule | Requirement |
|---|---|
| `GSP-EXT-001` | Manifest identity, version, schema, and dependencies are validated before any extension records are accepted. |
| `GSP-EXT-002` | A manifest only declares; on its own it grants no execution effect. Dynamic imports and hooks need a separate accepted security capability. |
| `GSP-EXT-003` | Extension record and query payload kinds are namespaced and versioned. Unknown required payloads are rejected. The schema defines how optional payloads behave. |
| `GSP-EXT-004` | Fallback is explicit. Adaptation or deactivation produces diagnostics. |

## Data-source extensions

Virtual data sources serve data that should not be copied into ordinary buffers. They define how much data can be materialized and queried at once. Source descriptors, decoders, credentials, cache keys, and redaction rules stay explicit, and each one is available only when the matching capability is advertised.

| Rule | Requirement |
|---|---|
| `GSP-EXT-005` | A data-source extension declares request bounds, availability/error states, cache scope, cancellation behavior, decoder policy, and query payloads. It does not expose arbitrary producer callbacks to a remote server. |
| `GSP-EXT-006` | The accepted no-network profile rejects server fetch, local-file access, package entry points, executable hooks, custom runtime decoders, and runtime shaders, unless a later profile advertises each effect on its own. |

## Related chapters

- [Normative registries](registries.md): the stable command kinds a transport carries, such as `submit-frame` and `panel-query`.
- [Backend profiles](backend-profiles.md): what each implementation supports. These profiles are reported separately from protocol meaning.
