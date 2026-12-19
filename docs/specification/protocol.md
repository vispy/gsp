# Protocol lifecycle

A producer has just connected to a GSP server. What must it call first? What happens if it sends batch `#2` before batch `#1`, or tries to update a visual after shutting down? This chapter answers those questions. It defines the transport-independent GSP 0.2 execution lifecycle, from version negotiation to shutdown.

Python classes are one binding of these records. Their module layout is not protocol semantics. Normative rules carry `GSP-LIFE-NNN` labels. Summaries, examples and notes are non-normative.

<span id="lifecycle-at-a-glance"></span>

## How a session runs

This overview is not normative. If it differs from a labeled `GSP-LIFE-NNN` rule in a later section, the rule takes precedence.

1. **Negotiate.** The producer initializes a session. It receives the negotiated version, a session identifier and a capability snapshot. Until initialization succeeds, initialize is the only permitted operation. See [Version and compatibility](#version-and-compatibility), [Initialization](#initialization) and [Session state machine](#session-state-machine).
1. **Mutate.** The producer submits ordered command batches to the active session. The server validates each batch in full before applying any mutation, then either commits or rejects the whole batch. See [Commands and batches](#commands-and-batches).
1. **Execute.** Each accepted mutation advances the scene revision. A frame binds one exact revision, and results and queries derived from that frame report its snapshot. See [Execution](#execution).
1. **Close.** Shutdown runs after all previously accepted work and releases session state. See [Shutdown](#shutdown).

Every outcome maps to a class in the [failure taxonomy](#failure-taxonomy).

## Roles

| Role | Responsibility |
|---|---|
| **Producer** | Submits operations. |
| **GSP server** | Owns session state and executes accepted operations through a backend adapter. |
| **Transport** | Connects producer and server without changing protocol meaning. |

<span id="version-and-compatibility"></span>

## Negotiating a version

The protocol version is the pair `(major, minor)`. GSP 0.2 has major `0` and minor `2`.

| Rule | Requirement |
|---|---|
| `GSP-LIFE-001` | Initialization must negotiate one version supported by both peers before any state-changing command executes. |
| `GSP-LIFE-002` | A peer must reject an unknown major version. During major `0`, a minor-version change may be breaking and must be identified explicitly in release and migration records. |
| `GSP-LIFE-003` | Capabilities refine a negotiated version; they never silently change the meaning of an accepted field. |

In practice, a producer that works with both 0.1 and 0.2 cannot assume they are compatible. It should list each acceptable version in `protocol_versions` and check `protocol_version` in the result.

## Initialization

Initialization must return a validated session identifier and a `CapabilitySnapshot`. All subsequent command batches must target that active session.

```python
result = transport.initialize()
session_id = result.session_id
capabilities = result.capabilities
```

Initialization must be atomic. If it fails, no usable session exists, and the server returns or raises a structured initialization error. A successful result establishes sequence number zero as the first valid submitted batch sequence, unless the transport profile specifies an equivalent explicit starting sequence. (`GSP-LIFE-004`)

### Initialize request

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `client_name` | non-empty string | yes | Diagnostic identity of the producer. |
| `protocol_versions` | ordered tuple of version strings | yes | Versions acceptable to the producer, most preferred first. |
| `transport` | transport identifier | yes | Active exchange profile. |
| `requested_extensions` | tuple of extension IDs | no | Extensions requested for negotiation; default empty. |
| `metadata` | string-keyed JSON-compatible map | no | Non-semantic diagnostic metadata; default empty. |

### Initialize result

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `session_id` | validated identifier | yes | New active session identity. |
| `protocol_version` | version string | yes | Negotiated version. |
| `capabilities` | `CapabilitySnapshot` | yes | Immutable record of what the server supports when the session starts. |
| `diagnostics` | tuple of structured diagnostics | no | Negotiation notices; default empty. |

<span id="session-state-machine"></span>

## Session states

A session is always in one of four states:

```text
NEW --initialize--> ACTIVE --shutdown--> CLOSED
 |                     |                    |
 +------failure------> FAILED <---fatal-----+
```

| State | Permitted operations |
|---|---|
| `NEW` | initialize only |
| `ACTIVE` | capability query, command submission, frame execution, query, shutdown |
| `CLOSED` | idempotent close inspection only; no submission |
| `FAILED` | diagnostic inspection and cleanup only |

An operation that is invalid for the current state must fail before it reaches the backend. Closing an owner that is already closed is idempotent. Submission, polling, query or update after close is an error, not a successful no-op. (`GSP-LIFE-005`)

<span id="commands-and-batches"></span>

## Submitting commands

Producers change state by sending commands, grouped into batches. Accepted command categories include initialization, capability queries, resource and visual creation or update, transform state, panel state, frame submission, panel queries and shutdown.

### Command record

A `ProtocolCommand` has a `kind`, an optional target identifier, and a typed or structured payload.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `kind` | registered command kind | yes | Operation semantics. |
| `target` | identifier or null | command-specific | Entity addressed by the operation. |
| `payload` | command-specific typed record | yes | Parameters validated for `kind`. Empty only when that command schema permits it. |

The core command kinds are registered in [Registries](registries.md). Unknown core kinds are invalid. Extension command kinds require a negotiated extension manifest.

### Batch rules

A `CommandBatch` must:

- carry one valid session identifier;
- have a non-negative sequence number;
- contain at least one command;
- preserve command order.

The server must reject a batch for another session.

Sequence numbers are strictly increasing per session. The server rejects duplicate, decreasing or skipped sequences unless a negotiated transport profile defines replay semantics for that exact case. A rejected batch does not advance the accepted sequence, so the producer retries with the same number. (`GSP-LIFE-006`)

The server validates the complete batch before its first externally visible mutation. By default, a batch that fails is rejected as a whole, and none of its commands take effect. An implementation that supports partial batch commit must advertise a separate capability and return per-command commit state. GSP 0.2 core has accepted no such capability. (`GSP-LIFE-007`)

### Command result

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `sequence` | non-negative integer | yes | Sequence being acknowledged. |
| `status` | `accepted`, `rejected`, or `failed` | yes | Validation/planning/execution outcome. |
| `diagnostics` | tuple of `Diagnostic` | yes | Empty only for an accepted result with no notices. |
| `events` | tuple of typed events | no | Events emitted by accepted execution; default empty. |
| `scene_revision` | non-negative integer or null | no | Accepted scene revision after commit. |

Each status means something different:

- `accepted`: the semantic operation committed.
- `rejected`: execution never started, because validation failed or the server determined while planning that a required capability is unavailable.
- `failed`: execution began, but the adapter/backend could not complete it.

A rejected `CommandResult` must include diagnostics. Rejection must not be encoded as a successful no-op. Backend crashes and timeouts are failures, never unsupported results.

### Worked sequence example

This example is non-normative. It assumes a starting sequence of zero, and `r` stands for the scene revision before the first accepted mutation.

```text
initialize                              -> ACTIVE session s1, capability snapshot; next sequence 0
batch s1 #0 [create-resource, create-visual]
                                        -> accepted; scene_revision > r
batch s1 #2 [update-visual]             -> rejected: skipped sequence; next sequence is still 1
batch s1 #1 [update-visual, bad field]  -> rejected: validation; nothing in the batch is applied;
                                           next sequence is still 1
batch s1 #1 [update-visual]             -> accepted; scene revision increases again
batch s1 #2 [submit-frame]              -> frame bound to that exact scene revision
batch s1 #3 [shutdown]                  -> ordered after batches #0 to #2; session CLOSED
batch s1 #4 [update-visual]             -> error: submission after close is never a no-op
```

<span id="execution"></span>

## Executing frames

Scene mutations define what the scene means. A frame operation asks the server to execute or present that state. Rendering must not silently reinterpret unsupported fields. An implementation may translate records into backend calls immediately or keep them internally and translate them later, provided advertised semantics remain stable.

Accepted scene mutations increment a monotonic scene revision. A submitted frame binds one scene revision, view revision set, resource revision set, capability snapshot ID, and resolved layout snapshot where applicable. Results and queries derived from that frame report the corresponding snapshot identities. (`GSP-LIFE-008`)

### Frame submission

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `frame_id` | validated identifier | yes | Producer identity for this frame request. |
| `scene_revision` | non-negative integer | yes | Exact semantic state to execute. |
| `presentation` | `display`, `offscreen`, or `none` | yes | Requested operation class. |
| `output` | output descriptor or null | operation-specific | Size, format, and destination intent. |
| `deadline_ms` | positive finite number or null | no | Advisory deadline; not permission for partial semantics. |

An implementation may merge intermediate frames (coalescing) only when the producer requested a replaceable presentation policy. Queries and readbacks tied to a frame are never silently redirected to a newer frame.

## Shutdown

Shutdown closes the active session and releases its session-scoped state. Any further submission requires a new initialization.

Shutdown is ordered after all previously accepted commands. The shutdown result states whether pending work completed, was cancelled under an advertised policy, or failed. (`GSP-LIFE-009`)

Cleanup is deterministic and idempotent at the boundary of the object that owns the protocol session. Backend objects, windows, devices, callbacks and event-loop handles belong to the adapter and must not leak through producer records. (`GSP-LIFE-010`)

## Failure taxonomy

Every outcome falls into exactly one of these classes:

| Failure class | Required result |
|---|---|
| Invalid record or state | rejected with validation diagnostic |
| Missing required capability | Reject before execution under the default policy. |
| Missing optional capability | Disable the feature explicitly if the negotiated policy allows it. |
| Declared semantic approximation | accepted with adaptation diagnostic |
| Backend/API failure | failed with backend-execution diagnostic |
| Timeout or native signal | failed; never reclassified as unsupported |
| Stale snapshot | stale query/result or rejected mutation, as defined by the operation |

All diagnostics use the schema in [Capabilities and diagnostics](capabilities.md) and stable codes from [Registries](registries.md).

> **Python 1.0.0a1** implements the records and in-process transport. Neither adapter executes every command category. Check the session capabilities for the operation you need.
