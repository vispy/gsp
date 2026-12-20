# Developer guide

If the third command in a batch refers to a missing buffer, what happens to the first two? By default, GSP rejects the whole batch before anything changes on screen. The producer receives a `rejected` result with diagnostics. Use this guide to trace decisions like this through the [specification](specification/index.md).

The guide is for two kinds of developers. **Producer implementers** build plotting libraries or applications that describe scenes. **Backend implementers** build renderers that draw those scenes.

This guide summarises the specification. It does not replace it. If the two seem to disagree, the specification chapters and the requirement registry at [`specs/requirements/requirements.json`](https://github.com/vispy/gsp/blob/main/specs/requirements/requirements.json) are authoritative.

## Architecture boundaries

GSP has three layers. Keep each concern in its own layer.

| Layer | Owns | Does not own |
|---|---|---|
| **Scene** (producer side) | Immutable `Scene` snapshots, visuals, resources and views authored by a producer such as VisPy2 | Native backend objects, windows, GPU handles |
| **Protocol** (`gsp.protocol` in `gsp-core`) | Transport-independent records: commands, batches, resource descriptors, decoder policies, diagnostics | Rendering, transport framing, backend-specific options |
| **Backend** (adapters such as Matplotlib and Datoviz) | Caller-owned sessions, capability snapshots, native resources, rendering, display, queries | Protocol meaning; a backend never redefines an accepted field |

Three rules, also stated in [protocol and backends](protocol-and-backends.md), keep these layers apart:

- A figure or scene never owns a native backend object. The caller opens a session and passes scenes to it.
- Protocol records are one binding of the specification. Their Python module layout is not protocol semantics.
- Backend capability is advertised through the session's capability snapshot. It is never inferred from the backend name.

Options that only one adapter understands, such as Matplotlib's `depth_order="approximate"`, stay in the backend layer. Do not encode them in protocol records or forward them to other backends.

<span id="the-core-idea"></span>

## Protocol contract and implementation are separate

GSP distinguishes what the protocol means from the code that carries it out:

| | Protocol contract | Implementation |
|---|---|---|
| What it is | The transport-independent GSP 0.2 lifecycle, records and rules in the specification | A particular binding or backend |
| How rules are marked | **must**, **must not**, **should** and **may** | Not applicable; the [protocol lifecycle](specification/protocol.md) chapter says Python classes are one binding of the protocol records, and their module layout is not protocol semantics |
| Version | Protocol version **0.2** | Its own package release number; for example, `gsp-core` 1.0.0a1 advertises protocol 0.2 |

Don't use a package version to guess which protocol features are available.

### Independent conformance claims

Protocol acceptance and backend implementation are independent. A rule being in the protocol does not mean every backend supports it, and a backend being able to draw something does not make that behavior part of the protocol. When you state conformance, say which kind of claim you are making: protocol-level meaning and data, or what a particular backend supports. To see how backends differ, compare the [backend profiles](specification/backend-profiles.md).

If a chapter lacks a field or rule, treat that as an open documentation gap, not as evidence that the behavior was removed. Removing behavior in a breaking way requires an explicit disposition in the requirement registry.

## Roles and lifecycle

The [protocol lifecycle](specification/protocol.md) defines two roles:

- A **producer** submits operations.
- A **GSP server** owns session state and runs accepted operations through a backend adapter.

A **transport** connects the two without changing what the operations mean.

### The protocol lifecycle

Every transport follows the same five steps:

1. **Initialize.** The producer lists the protocol versions it accepts, most
   preferred first. The server negotiates one of them (GSP 0.2 is major `0`,
   minor `2`) and returns a session identifier and an immutable
   `CapabilitySnapshot`. If initialization fails, no usable session exists.
2. **Submit command batches.** Each `CommandBatch` targets the active session,
   carries a strictly increasing sequence number and contains at least one
   command, kept in order. The server validates the whole batch before making
   any visible change. By default, an invalid batch is rejected as a whole.
3. **Read the result.** A `CommandResult` has one of three outcomes:
   - `accepted`: the batch was committed.
   - `rejected`: validation or capability planning prevented execution. A
     rejected result always includes diagnostics.
   - `failed`: execution started but could not finish. Backend crashes and
     timeouts count as failures, never as "unsupported".
4. **Submit frames.** A frame is tied to one exact scene revision and requests
   `display`, `offscreen` or `none` presentation.
5. **Shut down.** Shutdown runs after all previously accepted commands. Closing
   an already closed session does nothing. Submitting after close is an error.

!!! note "Current implementation boundary"
    The Python package implements these records and the in-process transport
    contract. It does not yet ship a complete Matplotlib or Datoviz server that
    executes every command category end to end.

## Version negotiation

A protocol version is the pair `(major, minor)`. GSP 0.2 has major `0` and minor `2`. The lifecycle chapter sets these rules:

| Rule | Requirement |
|---|---|
| `GSP-LIFE-001` | Initialization must negotiate one version supported by both peers before any state-changing command executes. |
| `GSP-LIFE-002` | A peer must reject an unknown major version. During major `0`, a minor-version change may be breaking and must be identified explicitly in release and migration records. |
| `GSP-LIFE-003` | Capabilities refine a negotiated version; they never silently change the meaning of an accepted field. |

## Capability negotiation

Each session exposes a `CapabilitySnapshot` describing what that session can do. It covers protocol versions, transports, resource formats, visual families, transform placements, query modes, output formats, extensions and feature-specific limits. Its identity group includes `snapshot_id`, `server_name` and the negotiated protocol version. See [capabilities](specification/capabilities.md) for the full field list.

Producers plan before anything executes. To decide whether a feature is available, use the negotiated [protocol version](specification/protocol.md) and the capability snapshot. A producer must not infer support from:

- the backend's name
- imported symbols
- screenshots
- unrelated capabilities

## Diagnostics

When a renderer adapts a request or cannot support it, it reports this through diagnostics. The [capabilities and diagnostics](specification/capabilities.md) chapter defines how those reports work, and the [diagnostics and identifiers](specification/registries.md) chapter defines how they are identified. Read both before you emit or interpret diagnostics, and don't rely on backend-specific messages.

## Validation and application lifecycle

A value passes through four stages before it affects rendered output. Each stage catches a different class of error, so do not move a check to a later stage than the one that owns it.

| Stage | Implemented by | What it checks |
|---|---|---|
| 1. Record construction | `gsp.protocol` | Each record's own structure, in `__post_init__`. The resource dataclasses are `frozen=True, slots=True`. These checks are local: they do not see other records, the session or capabilities. |
| 2. Payload validation | `gsp.protocol` | Untrusted bytes, against an explicit policy, before any array is created. Rejection returns structured diagnostics instead of raising. |
| 3. Session planning | Sessions and the specification | Negotiated version and capabilities (`GSP-LIFE-001` to `GSP-LIFE-003`), and references between records, such as an attribute source that names a buffer id. |
| 4. Application | Sessions and the specification | The backend executes accepted work and reports adaptations or unsupported paths through diagnostics. |

For example, `AttributeSource.resource_id` is only checked as a well-formed id when it is constructed. Whether that buffer exists is decided later, during session planning. That is where the missing buffer in the opening example is caught.

### Stage 1: record construction

`gsp/protocol/commands.py` defines the command model:

| API | Constraints |
|---|---|
| `CommandKind` | Lists the minimum command categories: `initialize`, `query-capabilities`, `create-resource`, `update-resource`, `create-visual`, `update-visual`, `create-transform`, `update-transform`, `set-panel-state`, `submit-frame`, `panel-query` and `shutdown`. |
| `ProtocolCommand(kind, target=None, payload={})` | Validates `target` with `validate_id` when it is set. The payload is an opaque mapping at this stage; its content is not checked. |
| `CommandBatch(session_id, sequence, commands)` | Validates the session id. Requires `sequence >= 0` and at least one command. Commands are a tuple, so their order is part of the record. |
| `CommandBatch.single(...)` | Wraps one command. |

`gsp/protocol/resources.py` defines descriptors for the data that commands refer to:

| API | Constraints |
|---|---|
| `BufferResource` | Requires a valid id, a non-empty dtype, a non-empty shape with non-negative dimensions, a non-negative `byte_length` and at least one `ResourceUsage`. Rejects `contiguous=False`. If `data` is present, `data.nbytes` must equal `byte_length`. `EXTERNAL` locality requires `external_source`. |
| `Texture2D` | Accepts only `Texture2DFormat.RGBA8`. The image must be a C-contiguous `uint8` NumPy array with shape `(H, W, 4)` and positive dimensions. After validation, the array fields are made read-only with `freeze_array_fields`. |
| `validate_texture2d_resources(textures)` | Returns a mapping from id to texture. Rejects non-`Texture2D` items and duplicate ids. |
| `AttributeSource` | Refers to data inside a buffer by `resource_id`, dtype, shape, `offset_bytes >= 0` and an optional positive `stride_bytes`. |

`BufferResource` does **not** check that dtype times shape equals `byte_length`, so producers must keep them consistent.

The enums `ResourceUsage`, `ResourceMutability` and `ResourceLocality` describe intent only. A `DYNAMIC` or `STREAM` resource still needs a session that supports updates.

### Stage 2: payload validation

`gsp/protocol/decoders.py` checks `.npy` bytes for the trusted `gsp.decoder.npy.v1` decoder without creating an array. Every input is checked against fixed size and type limits before it is trusted.

**Policy.** `S022NpyDecoderPolicy` declares `expected_shape` and `expected_dtype`, together with these limits. The policy validates its own limits.

| Setting | Value |
|---|---|
| Allowed dtypes | `uint8`, `uint16`, `float32` |
| Allowed format versions | 1.0, 2.0 |
| `max_header_bytes` | `4096` |
| `max_rank` | `3` |
| `max_elements` | `1_048_576` |
| `max_decoded_bytes` | `4_194_304` |
| Fortran order | Disallowed by default |

**Validator.** `validate_s022_npy_decoder_payload(payload, policy)`:

1. Checks the magic prefix, version and header length.
2. Parses the header with `ast.literal_eval` and requires exactly the keys `descr`, `fortran_order` and `shape`.
3. Rejects object, structured, string, unicode, void and big-endian dtypes.
4. Enforces the expected shape and dtype, rank, element count and decoded size.
5. Requires the payload length to equal the header plus the decoded bytes.

Once the header has parsed, the validator collects all dtype and shape diagnostics instead of stopping at the first one.

**Diagnostic codes.**

| Code | Used for |
|---|---|
| `CHUNK_METADATA_INVALID` | Malformed or disallowed metadata |
| `CHUNK_LIMIT_EXCEEDED` | Header size, element count |
| `DECOMPRESSION_LIMIT_EXCEEDED` | Decoded bytes |

**Result.** `S022NpyDecoderValidationResult` enforces its own invariant: an accepted result has a header and no diagnostics, and a rejected result has at least one diagnostic. `as_security_result()` converts it to the generic `SecurityValidationResult`.

## Implementation reading order

Read the code in this order.

1. `gsp/protocol/ids.py` and `gsp/protocol/ownership.py`: id validation and making arrays read-only.
2. `gsp/protocol/commands.py`: the shape of a session conversation.
3. `gsp/protocol/resources.py`: data descriptors referenced by commands.
4. `gsp/protocol/security.py`, then `gsp/protocol/decoders.py`: diagnostic codes and size-limited payload validation.
5. The [protocol lifecycle](specification/protocol.md) and [capabilities](specification/capabilities.md) chapters: planning and execution rules that the records do not enforce by themselves.
6. One backend adapter, read alongside [protocol and backends](protocol-and-backends.md) and the [backend profiles](specification/backend-profiles.md).

## Practical examples

- [Buffer and attribute view](examples.md#buffer-and-attribute-view)
- [Ordered command batch](examples.md#ordered-command-batch)
- [Validate NumPy bytes](examples.md#validate-numpy-bytes)
- [Describing data as resources](examples.md#describing-data-as-resources)

<span id="describing-data-as-resources"></span>

## Where to go next

**Producer implementers** building a plotting library:

- [scene model](specification/scene.md)
- [resources](specification/resources.md)
- [visual families](specification/visuals.md)

**Backend implementers** building a renderer should read these in order, starting with the lifecycle chapter:

- [session lifecycle](specification/protocol.md)
- [capabilities](specification/capabilities.md)
- [diagnostics and identifiers](specification/registries.md)
- [backend profiles](specification/backend-profiles.md)

**Interaction developers:**

- [view and layout](specification/views-layout.md)
- [queries](specification/queries.md)

A query must use the correct snapshot of a changing scene.
