# Developer guide

This guide is for two kinds of developers. **Producer implementers** build plotting libraries or applications that describe scenes. **Backend implementers** build renderers that draw those scenes. It shows where to start in the [specification](specification/index.md) and covers the ideas you need before you read the detailed chapters.

This guide summarises the specification. It does not replace it. If the two seem to disagree, the specification chapters and the requirement registry at `specs/requirements/requirements.json` are authoritative.

## Architecture boundaries

GSP has three layers. Keep each concern in its own layer.

| Layer | Owns | Does not own |
|---|---|---|
| **Scene** (producer side) | Immutable `Scene` snapshots, visuals, resources and views authored by a producer such as VisPy2 | Native backend objects, windows, GPU handles |
| **Protocol** (`gsp.protocol` in `gsp-core`) | Transport-independent records: commands, batches, resource descriptors, decoder policies, diagnostics | Rendering, transport framing, backend-specific options |
| **Backend** (adapters such as Matplotlib and Datoviz) | Caller-owned sessions, capability snapshots, native resources, rendering, display, queries | Protocol meaning; a backend never redefines an accepted field |

The boundaries follow from three rules stated elsewhere in this guide and in [protocol and backends](protocol-and-backends.md):

- A figure or scene never owns a native backend object. The caller opens a session and passes scenes to it.
- Protocol records are one binding of the specification. Their Python module layout is not protocol semantics.
- Backend capability is advertised through the session's capability snapshot. It is never inferred from the backend name.

Adapter-only options, such as Matplotlib's `depth_order="approximate"`, stay in the backend layer. Do not encode them in protocol records or forward them to other backends.

<span id="the-core-idea"></span>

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

### The protocol lifecycle

Underneath the Python API, a **producer** submits operations
and a **GSP server** owns session state and runs accepted operations through a
backend adapter. A **transport** connects the two without changing what the
operations mean. The [protocol lifecycle](specification/protocol.md) is the same
for every transport:

1. **Initialize.** The producer lists the protocol versions it accepts, most
   preferred first. The server negotiates one of them (GSP 0.2 is major `0`,
   minor `2`) and returns a session identifier and an immutable
   `CapabilitySnapshot`. If initialization fails, no usable session exists.
2. **Submit command batches.** Each `CommandBatch` targets the active session.
   It has a strictly increasing sequence number and at least one command, and
   it keeps its commands in order. The server validates the whole batch before
   making any visible change. By default, an invalid batch is rejected as a
   whole.
3. **Read the result.** A `CommandResult` is `accepted` (committed), `rejected`
   (validation or capability planning prevented execution) or `failed`
   (execution started but could not finish). A rejected result always includes
   diagnostics. Backend crashes and timeouts count as failures, never as
   "unsupported".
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

## Validation and application lifecycle

A value passes through these stages before it affects rendered output. Each stage rejects a different class of error, so do not move a check to a later stage than the one that owns it.

1. **Record construction.** The resource dataclasses are `frozen=True, slots=True` and validate their own structure in `__post_init__`. These checks are local: they do not see other records, the session or capabilities.
2. **Payload validation.** Untrusted bytes are checked against an explicit policy before any array is created. Rejection returns structured diagnostics instead of raising.
3. **Session planning.** The session checks negotiated version and capabilities (`GSP-LIFE-001` to `GSP-LIFE-003`) and resolves cross-record references, such as an attribute source that names a buffer id.
4. **Application.** The backend executes accepted work and reports adaptations or unsupported paths through diagnostics.

The `gsp.protocol` code implements stages 1 and 2. Stages 3 and 4 belong to sessions and the specification. For example, `AttributeSource.resource_id` is only checked as a well-formed id when it is constructed. Whether that buffer exists is decided later.

### Stage 1: record construction

`gsp/protocol/commands.py` defines the command model:

- `CommandKind` lists the minimum command categories: `initialize`, `query-capabilities`, `create-resource`, `update-resource`, `create-visual`, `update-visual`, `create-transform`, `update-transform`, `set-panel-state`, `submit-frame`, `panel-query` and `shutdown`.
- `ProtocolCommand(kind, target=None, payload={})` validates `target` with `validate_id` when it is set. The payload is an opaque mapping at this stage, and its content is not checked.
- `CommandBatch(session_id, sequence, commands)` validates the session id. It requires `sequence >= 0` and at least one command. Commands are a tuple, so their order is part of the record. `CommandBatch.single(...)` wraps one command.

`gsp/protocol/resources.py` defines data-plane descriptors:

- `BufferResource` requires a valid id, a non-empty dtype, a non-empty shape with non-negative dimensions, a non-negative `byte_length` and at least one `ResourceUsage`. It rejects `contiguous=False`. If `data` is present, `data.nbytes` must equal `byte_length`. `EXTERNAL` locality requires `external_source`. It does **not** check that dtype times shape equals `byte_length`, so producers must keep them consistent.
- `Texture2D` accepts only `Texture2DFormat.RGBA8`. The image must be a C-contiguous `uint8` NumPy array with shape `(H, W, 4)` and positive dimensions. After validation the array fields are frozen with `freeze_array_fields`.
- `validate_texture2d_resources(textures)` returns a mapping from id to texture. It rejects non-`Texture2D` items and duplicate ids.
- `AttributeSource` refers to data inside a buffer by `resource_id`, dtype, shape, `offset_bytes >= 0` and an optional positive `stride_bytes`.

The enums `ResourceUsage`, `ResourceMutability` and `ResourceLocality` describe intent. A `DYNAMIC` or `STREAM` resource still needs a session that supports updates.

### Stage 2: payload validation

`gsp/protocol/decoders.py` validates `.npy` bytes for the trusted `gsp.decoder.npy.v1` decoder without creating an array:

- `S022NpyDecoderPolicy` declares `expected_shape` and `expected_dtype`, together with bounds: allowed dtypes (`uint8`, `uint16`, `float32`), allowed format versions (1.0, 2.0), `max_header_bytes=4096`, `max_rank=3`, `max_elements=1_048_576` and `max_decoded_bytes=4_194_304`. Fortran order is disallowed by default. The policy validates its own bounds.
- `validate_s022_npy_decoder_payload(payload, policy)` checks the magic prefix, version and header length. It parses the header with `ast.literal_eval`, requires exactly the keys `descr`, `fortran_order` and `shape`, and rejects object, structured, string, unicode, void and big-endian dtypes. It enforces the expected shape and dtype, rank, element count and decoded size, and requires the payload length to equal the header plus the decoded bytes.
- Failures use `CHUNK_METADATA_INVALID`, `CHUNK_LIMIT_EXCEEDED` (header size, element count) or `DECOMPRESSION_LIMIT_EXCEEDED` (decoded bytes). Once the header has parsed, the validator collects all dtype and shape diagnostics instead of stopping at the first one.
- `S022NpyDecoderValidationResult` enforces its own invariant. An accepted result has a header and no diagnostics, and a rejected result has at least one diagnostic. `as_security_result()` converts it to the generic `SecurityValidationResult`.

## Implementation reading order

Read the code in this order.

1. `gsp/protocol/ids.py` and `gsp/protocol/ownership.py`: id validation and array freezing.
2. `gsp/protocol/commands.py`: the shape of a session conversation.
3. `gsp/protocol/resources.py`: data-plane descriptors referenced by commands.
4. `gsp/protocol/security.py`, then `gsp/protocol/decoders.py`: diagnostic codes and bounded payload validation.
5. The [protocol lifecycle](specification/protocol.md) and [capabilities](specification/capabilities.md) chapters: planning and execution rules that the records do not enforce by themselves.
6. One backend adapter, read alongside [protocol and backends](protocol-and-backends.md) and the [backend profiles](specification/backend-profiles.md).

## Practical examples

These examples are illustrative. Ids must satisfy `validate_id`, which is defined in `gsp/protocol/ids.py`.

Describe a buffer and an attribute view into it:

```python
import numpy as np
from gsp.protocol.resources import AttributeSource, BufferResource, ResourceUsage

positions = np.zeros((100, 3), dtype=np.float32)
buffer = BufferResource(
    id="positions",
    dtype="float32",
    shape=(100, 3),
    byte_length=positions.nbytes,
    usage=(ResourceUsage.ATTRIBUTE,),
    data=memoryview(positions),
)
source = AttributeSource(resource_id="positions", dtype="float32", shape=(100, 3))
```

Passing `byte_length=0` together with that `data` raises `ValueError("data byte length does not match byte_length")` at construction. The error never reaches a session.

Wrap a command in an ordered batch:

```python
from gsp.protocol.commands import CommandBatch, CommandKind, ProtocolCommand

batch = CommandBatch.single(
    "session-1", 0, ProtocolCommand(CommandKind.CREATE_RESOURCE, target="positions")
)
```

This is a record, not an execution. As [protocol and backends](protocol-and-backends.md#retained-point-values) notes, local adapter operations do not establish support for a general command server.

Validate untrusted `.npy` bytes before decoding them:

```python
from gsp.protocol.decoders import S022NpyDecoderPolicy, validate_s022_npy_decoder_payload

from io import BytesIO
import numpy as np

stream = BytesIO()
np.save(stream, np.zeros((100, 3), dtype=np.float32), allow_pickle=False)
payload = stream.getvalue()
policy = S022NpyDecoderPolicy(expected_shape=(100, 3), expected_dtype="float32")
result = validate_s022_npy_decoder_payload(payload, policy)
if result.accepted:
    header = result.header  # version, shape, dtype, data_offset, decoded_bytes
else:
    print(result.codes)
```

### Describing data as resources

Resource records check themselves when they are created and
raise `ValueError` or `TypeError` if they are invalid:

```python
import numpy as np
from gsp.protocol.resources import BufferResource, ResourceUsage, Texture2D

x = np.linspace(0.0, 10.0, 501, dtype=np.float32)
positions = BufferResource(
    id="signal-x",
    dtype="float32",
    shape=x.shape,
    byte_length=x.nbytes,
    usage=(ResourceUsage.ATTRIBUTE,),
    data=memoryview(x),  # in-process fast path only
)

image = np.zeros((64, 64, 4), dtype=np.uint8)  # (H, W, 4) RGBA8
texture = Texture2D(id="checker", image=image)
```

Attaching `data` as a `memoryview` is an in-process fast path. Debug JSON and
remote transports use their own encoding. See [Concepts](concepts.md#views-resources-and-visuals)
for a summary of each field, and [Resources](specification/resources.md) for
the normative rules.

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
