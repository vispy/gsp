# Queries and readback

A user hovers over a scatter plot at panel pixel (412, 230) and you want a tooltip: which point is under the cursor, and what value does it encode? This chapter specifies how a client asks what exists at a point in a rendered panel and what it gets back.

A query names a panel and a coordinate with an explicit coordinate space, either panel logical pixels or plot NDC. It also names a scope (data, guides, or all rendered contributions), a hit policy (frontmost or all), and the payloads it wants. The `QueryRequest` table and the `GSP-QUERY-*` rules form the protocol contract. How a backend evaluates queries is an implementation matter.

## Check support before you ask

Treat a query as a planned question, not a side effect of drawing. A visual that is drawn on screen does not guarantee that you can get its identity, value, coordinate, color, depth, or primitive back.

Before sending a request, check the `queries` group of the session's [capability snapshot](capabilities.md#capability-snapshot), which lists the supported scopes, hit policies, payload kinds, and ordering guarantees. Scopes are negotiated separately: a backend may support data visuals without supporting guides, or the reverse.

| Rule | Requirement |
|---|---|
| `GSP-QUERY-001` | Query support is negotiated independently from rendering. A rendered visual does not imply identity, value, coordinate, color, depth, or primitive payload support. |

<span id="panel-query-model"></span>

## Building a request

A request asks what semantic or rendered contribution exists at a panel coordinate. It declares the panel, coordinate space, scope, hit policy, and desired payloads. For the tooltip above, you would send the scatter panel's `panel_id`, `coordinate` (412, 230) with `coordinate_space` set to panel logical pixels, the default `data` scope and `frontmost` policy, and `payloads` containing identity and scalar value.

### QueryRequest

| Field | Type | Required/default |
|---|---|---|
| `id` | identifier | required request identity |
| `panel_id` | panel identifier | required |
| `coordinate` | finite pair | required |
| `coordinate_space` | panel logical pixels or plot NDC | required; no guessing |
| `scope` | data/guides/all-rendered | default data |
| `hit_policy` | frontmost/all | default frontmost |
| `payloads` | non-empty set of payload kinds | default identity |
| `expected_scene_revision` | non-negative integer or null | recommended for rendered queries |
| `expected_layout_snapshot_id` | identifier or null | non-null for layout-aware queries, otherwise optional |
| `expected_view_snapshot_id` | identifier or null | non-null for inverse or view-dependent payloads, otherwise optional |

The three `expected_*` fields let the backend detect that the scene, layout, or view has changed since you formed the question; see [Staying consistent with the rendered frame](#coherence).

| Rule | Requirement |
|---|---|
| `GSP-QUERY-002` | Query coordinates and their coordinate space are explicit. Outside-panel detection occurs against the named resolved panel rectangle. |
| `GSP-QUERY-003` | Requested payloads are planned before execution. Missing required payload capability returns unsupported, not a partial hit with silently omitted fields. |

<span id="result-states"></span>

## Reading the result

Every result carries exactly one status. Only `hit` returns contribution data; the other statuses tell you why nothing came back.

| Status | Token | Meaning |
|---|---|---|
| Hit | `hit` | A supported contribution satisfies the request. |
| Miss | `miss` | The request was valid and supported, but no contribution matched. |
| Outside panel | `outside-panel` | The coordinate is outside the target region. |
| Unsupported | `unsupported` | Required scope, policy, or payload capability is unavailable. |
| Stale | `stale` | The request references an obsolete scene, view, or layout snapshot. |
| Invalid | `invalid` | The request itself violates the contract. |
| Dropped | `dropped` | The backend discarded the request. This is allowed only if the backend declares a limit on asynchronous queries and a policy for dropping them. |
| Failed | `failed` | Execution failed after a valid supported request. |

These eight tokens are the complete core status vocabulary. Unsupported, stale, and invalid states must not be encoded as misses: a miss means the question was answerable and the answer was nothing.

### QueryResult

| Field | Type | Required/default |
|---|---|---|
| `request_id` | identifier | required |
| `status` | query status | required |
| `hit` | boolean | required; true iff status is hit |
| `panel_coordinate` | finite pair | Keep the request alongside this pair. Python adapters echo the requested coordinate in the query paths described below. Do not assume the pair is always in pixels. |
| `hits` | ordered tuple of `QueryHit` | empty unless hit |
| `snapshot_ids` | scene/layout/view/resource identities | as required by payload |
| `diagnostics` | structured diagnostics | required for unsupported/stale/invalid/dropped/failed |

| Rule | Requirement |
|---|---|
| `GSP-QUERY-004` | Results must be internally consistent. `hit=true` requires at least one hit. Miss and outside-panel results contain no fabricated hit. Unsupported, stale, invalid, dropped, and failed results carry diagnostics. |

<span id="payloads"></span>

## What a hit contains

Each entry in `hits` describes one contribution. Common payloads include visual identity, item or primitive index, visual/data/UV coordinates, displayed RGBA, scalar source and normalized values, depth/order, guide identity, and optional extension data. Only requested and supported fields may be returned.

### QueryHit common fields

| Field | Meaning |
|---|---|
| `contribution_kind` | data or guide |
| `visual_id` / `guide_id` | public semantic identity; exactly as applicable |
| `visual_family` | registered family for data hits |
| `item_index` | public item identity when defined |
| `primitive_index` | face/segment/glyph/texel identity, present only when the session advertises the matching capability |
| `order` / `depth` | ordering values under the advertised guarantee |
| `payloads` | typed payload records requested and supported |

With `frontmost` you get at most one contribution. With `all` you get every matching contribution in a deterministic order, which needs its own advertised ordering guarantee.

| Rule | Requirement |
|---|---|
| `GSP-QUERY-005` | `frontmost` returns at most one contribution under the advertised ordering model. `all` returns a deterministically ordered tuple and requires a separate ordering guarantee. Draw order, depth order, and guide composition order must not be conflated. |

### Typed payloads

| Payload | Minimum fields |
|---|---|
| identity | public entity and item/primitive identity |
| coordinate | visual/data/NDC/UV values plus inverse status |
| color | displayed RGBA and declared color-space role |
| scalar value | source value, normalized value, color-scale ID |
| guide | guide role, axis dimension, tick/label identity as available |
| View3D ray | canonical origin/direction and view projection snapshot |
| mesh pick | visual ID, public face/triangle ID, hit/miss state |
| mesh geometry | barycentric, data-space position, panel-NDC depth |
| mesh facing | projected front-facing classification and culling context |

The color payload is easy to misread. It reports the contribution's color as defined by the advertised query profile, not necessarily the pixel you see after compositing, and not the underlying scientific value.

| Rule | Requirement |
|---|---|
| `GSP-QUERY-006` | Displayed color payload means the contribution color defined by the advertised query profile. It is not automatically a final composited framebuffer pixel or scientific source value; those require distinct payloads/capabilities. |

### Mesh picking

Mesh-triangle picking is limited to advertised opaque DATA-space triangle scopes. The identity-only mesh pick is the base payload. Geometry payloads may add barycentric coordinates, data-space hit position, and panel-NDC depth; facing payloads add projected facing. The base identity-only payload remains valid on its own, whether or not geometry or facing is also supported.

| Rule | Requirement |
|---|---|
| `GSP-QUERY-007` | Identity-only, geometry, and facing mesh-pick capabilities are independent siblings. Supporting geometry or facing does not change the base payload contract. Public face identity must correspond to the protocol mesh topology, not a backend-expanded triangle index. |
| `GSP-QUERY-008` | Culling, clipping, projection, and opaque depth used for picking match the rendered snapshot. A CPU reference picker may claim exact conformance only within its explicitly declared accepted scope and tolerance; outside that scope it reports that its result is an adaptation. |

<span id="coherence"></span>

## Staying consistent with the rendered frame

If the view pans between rendering and your query, an answer computed from the new camera and the old geometry would be wrong. Queries that depend on view, projection, resource, or resolved-layout state therefore carry the relevant snapshot identity, and implementations must reject stale queries rather than combine state from different frames.

| Rule | Requirement |
|---|---|
| `GSP-QUERY-009` | Freshness comparison happens before returning semantic hit data. A stale request returns the current and expected public snapshot/revision identities in a redacted diagnostic. |
| `GSP-QUERY-010` | Query execution never mutates scene state. Internal caches are allowed but cannot change public revisions, ordering, or subsequent rendering semantics. |

<span id="session-lifecycle-and-scene-targeting"></span>

## Which render a session query targets

Public session queries target completed renders owned by that session:

| You pass | The query targets |
|---|---|
| `scene_id=None` | The most recently rendered scene. |
| An explicit `scene_id` | The most recent render recorded for that scene identity. Rendering the same scene identity again replaces its query target; other scene targets remain addressable. |

Two kinds of failure are kept apart:

- **Session-state error:** querying before any render, after session close, or with an unknown explicit scene identity.
- **`unsupported` result:** a known rendered scene whose content, scope, policy, or payload is not queryable returns a structured `unsupported` result. It is not a session-state error and must not be reported as a miss.

### Provider advertisement and snapshot binding

A provider may only claim panel queries when the running session can actually answer them. When you omit snapshot identities, the session fills them in from the render you are targeting, so you still get stale-query protection.

| Rule | Requirement |
|---|---|
| `GSP-QUERY-011` | A provider advertises `query.panel` only when its runtime capability snapshot supports panel queries. Rendering support alone does not justify this provider capability. |
| `GSP-QUERY-012` | When a public session query omits layout or view snapshot identity, the session binds each absent identity to the targeted render before dispatch. Explicit identities are preserved so stale-query detection remains observable. |

## Related chapters

- [Capabilities and diagnostics](capabilities.md) defines the `CapabilitySnapshot`. Its `queries` field group tells you which query scopes, hit policies, payload kinds, and ordering guarantees a session supports.
- [Capability snapshot](capabilities.md#capability-snapshot) explains why producers plan from the snapshot rather than from backend names or screenshots.
- [Panel-query model](#panel-query-model) and [QueryRequest](#queryrequest) in this chapter define the request fields and `GSP-QUERY-*` rules.
