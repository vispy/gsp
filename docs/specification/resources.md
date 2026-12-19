# Resources and data

Say you want to put a 512×512 photo, stored as a NumPy array, on a mesh. What must the array look like? How does the backend learn its shape? What happens if the array is RGB instead of RGBA? This chapter answers questions like these. It specifies how producers describe the data that visuals consume. Normative rules are labelled `GSP-DATA-NNN`.

When a resource record is accepted, that never means a renderer supports a visual or material that uses it. Renderer support is negotiated separately.

<span id="resource-contract"></span>

## Rules for every resource

Every resource has validated identity, locality, mutability, usage, data type, shape, and payload rules. A backend must not infer a different shape or data interpretation from raw byte length alone.

| Rule | Requirement |
|---|---|
| `GSP-DATA-001` | Resource metadata is validated before any payload is read, copied, mapped, decoded, fetched, or uploaded. |
| `GSP-DATA-002` | The tuple `(dtype, shape, byte_order, strides/contiguity policy)` defines array interpretation; byte length alone never does. |
| `GSP-DATA-003` | A resource reference resolves by public resource ID and expected kind, never by a backend pointer or allocation handle. |

## Buffers

`BufferResource` holds ordinary finite data. In-process (local) use can pass NumPy arrays or `memoryview` values directly. JSON/base64 is allowed for fixtures, replay, debugging, and simple transport. It is not part of the required protocol semantics.

### BufferResource

| Field | Type | Required | Default | Validation |
|---|---|---:|---|---|
| `id` | identifier | yes | — | Unique live resource ID. |
| `dtype` | registered scalar dtype | yes | — | Explicit width and signedness. |
| `shape` | non-empty tuple of non-negative integers | yes | — | Rank and dimensions are semantic. |
| `byte_length` | non-negative integer | yes | — | Must match payload view when present. |
| `usage` | non-empty set of usages | yes | — | Attribute, index, uniform, texture, or readback. |
| `mutability` | enum | no | `immutable` | `immutable`, `dynamic`, or `stream`. |
| `locality` | enum | no | `client-memory` | Client, server, or external. |
| `contiguous` | boolean | no | true | GSP 0.2 requires contiguous buffers. |
| `data` | native byte view or null | locality-specific | null | In-process payload; exact `byte_length`. |
| `external_source` | source ID or null | locality-specific | null | Required for external locality. |

### Empty and invalid buffers

A zero-length dimension or a zero-byte buffer is valid only where the record consuming it explicitly accepts an empty collection. Negative dimensions, a dtype/length mismatch, and non-contiguous core payloads are invalid. (`GSP-DATA-004`)

### Updating buffers

Check `mutability` before updating a buffer (`GSP-DATA-005`).

- `immutable` data cannot be updated.
- A `dynamic` update atomically replaces a range whose extent is stated explicitly.
- `stream` behavior is available only if the stream capability has been negotiated with the backend and ownership is explicit. Ordinary dynamic buffers do not allow the producer and backend to access the data concurrently.

## Texture2D

Only one texture type is accepted: immutable two-dimensional RGBA8 data with explicit width, height, and format.

### Putting a texture on a mesh

A textured mesh requires:

- a declared `Texture2D` identifier;
- finite per-vertex UV coordinates shaped `(N, 2)`;
- UV topology that matches the mesh's vertex indexing;
- the sampling and color-combination rules that the textured-mesh visual defines: unlit, with nearest or linear sampling.

| Feature | Status for textured meshes |
|---|---|
| Nearest and linear filtering | Accepted |
| Repeat wrapping, mipmaps, color management, generated UVs, separate UV indices | Not covered by this specification |

<span id="texture2d_1"></span>

### Texture2D record fields

| Field | Type | Required | Default | Validation |
|---|---|---:|---|---|
| `id` | identifier | yes | — | Unique live resource ID. |
| `format` | texture format | no | `rgba8` | Only RGBA8 without color management is accepted. |
| `width`, `height` | positive integers | derived or explicit | — | Must match payload shape. |
| `image` | contiguous `uint8[H,W,4]` | yes | — | No implicit RGB expansion or numeric scaling. |
| `origin` | texture-origin policy | no | Set by the material | Python’s `Texture2D` constructor has no `origin` argument. |

In Python, pass `id`, `image` and optionally `format`. The shape supplies the height and width. Add the alpha channel yourself if you have RGB data. GSP rejects RGB arrays and never rescales the values.

Protocol acceptance of `Texture2D` does not imply renderer support for any material. Visual and material capability is negotiated independently. (`GSP-DATA-006`)

### Python constructor validation order

This section covers the Python binding only. Other bindings must enforce the same validity rules, but they need not check in this order or raise these exception types. `Texture2D.__post_init__` runs the checks below in exactly this order. The first check that fails raises, and no later check runs.

| Step | Check | Exception | Diagnostic |
|---:|---|---|---|
| 1 | `validate_id(id)` | `TypeError` or `ValueError` | Identifier error from `validate_id` |
| 2 | `format` is a `Texture2DFormat` instance | `TypeError` | `texture2d_invalid_resource: format must be a Texture2DFormat` |
| 3 | `format is Texture2DFormat.RGBA8` | `ValueError` | `texture2d_invalid_resource: only rgba8 is accepted` |
| 4 | `image` is a `numpy.ndarray` | `TypeError` | `texture2d_invalid_resource: image must be a numpy array` |
| 5 | `image.dtype == uint8` | `TypeError` | `texture2d_invalid_resource: image must have dtype uint8` |
| 6 | `image.ndim == 3` and `image.shape[2] == 4` | `ValueError` | `texture2d_invalid_resource: image must have shape (H, W, 4)` |
| 7 | `shape[0] > 0` and `shape[1] > 0` | `ValueError` | `texture2d_invalid_resource: image dimensions must be positive` |
| 8 | `image.flags.c_contiguous` | `ValueError` | `texture2d_invalid_resource: image must be contiguous` |

## Data locality

Every resource states explicitly where its bytes live. A URL or path in a descriptor is never, by itself, a reason for a backend to access the network or filesystem, run a decoder, or execute an extension. Security and credential policies are validated before any data is materialized.

| Locality | Meaning |
|---|---|
| `client-memory` | Producer supplies native or transported bytes. |
| `server-memory` | Resource refers to bytes already owned by the session/server. |
| `external` | A negotiated data-source descriptor governs materialization. |

A URI is inert data. It is materialized only once all of the following authorize it: an accepted source kind, locality, credential policy, decoder, size limit, and fetch policy. Under the active security profile, diagnostic payloads redact secrets, credential references, sensitive paths, and network-resolution details. (`GSP-DATA-007`)

## Virtual data sources

Data that is too large or changes too often for an ordinary buffer is described by a data source instead. Tiled and preconfigured sources accept only requests whose size is limited up front, and they report whether data is available. An adapter that supports HTTP arrays may still reject other remote sources.

### DataSourceDescriptor

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `id` | identifier | yes | Descriptor identity. |
| `kind` | registered source kind | yes | Materialization/query contract. |
| `locality` | registered locality | yes | Where access occurs. |
| `source_ref` | opaque kind-specific reference | yes | Never executed directly. |
| `credential_policy` | registered policy | yes | Use `none` when network access is disabled. |
| `materialization_policy` | policy with explicit limits | yes | Client/server/preconfigured behavior. |
| `limits` | typed limit record | yes | Bytes, tiles, pixels, requests, and time as applicable. |
| `metadata` | redacted string-keyed map | no | Non-authoritative metadata. |

### Requests and availability

Each request's size is limited before it runs. (`GSP-DATA-008`)

| Request | Must declare |
|---|---|
| Tile | Source, index, encoding, and requested region |
| Mosaic | Maximum tile count and output pixels |

If data is unavailable, the response is a typed availability state, never malformed partial bytes.

### Decoders

Decoders are identified and validated separately. The reference `.npy` decoder parses the header under explicit dtype, rank, byte-order, and size limits before it allocates or reads the array payload. Object dtypes and executable/pickled payloads are rejected. (`GSP-DATA-009`)

## Resource revisions and snapshots

Immutable resources have revision zero. A dynamic resource's revision increases with every accepted update. Frames and queries report, or bind to, the revisions of the resources whose contents affected the result.

## Ownership and copying

Ownership and copy behavior depend on the transport/profile. Accepting a native `memoryview` does not promise zero-copy. An implementation may copy as long as semantics are preserved, and it must document lifetime requirements for any borrowed view. (`GSP-DATA-010`)
