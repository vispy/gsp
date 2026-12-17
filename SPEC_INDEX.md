# Graphics Server Protocol 0.2

[Start with the specification overview](docs/specification/index.md) for a reading path by role.
The Python distribution version (currently 1.0.0a1) and the [protocol version](docs/specification/protocol.md) have independent release cycles.

| Chapter | Scope |
| --- | --- |
| [Protocol lifecycle](docs/specification/protocol.md) | Sessions, initialization, commands, batches, execution, and shutdown |
| [Scene model](docs/specification/scene.md) | Identifiers, panels, views, visuals, guides, and state relationships |
| [Resources and data](docs/specification/resources.md) | Buffers, textures, data locality, and virtual sources |
| [Visual semantics](docs/specification/visuals.md) | Shared visual rules and each accepted visual family |
| [Views, transforms, and layout](docs/specification/views-layout.md) | Coordinate spaces, View2D, View3D, navigation, and resolved layout |
| [Coordinate transforms](docs/specification/xform.md) | Coordinate mappings and projected views |
| [Twin and secondary axes](docs/specification/axes2.md) | Domain sharing, axis placement and secondary scales |
| [3D axes](docs/specification/axes3d.md) | Data boxes and camera-dependent guides |
| [Polar guides](docs/specification/polar-guides.md) | Radial and angular axes |
| [Text markup](docs/specification/text-markup.md) | Mathematical expressions and rendering constraints |
| [Explicit rectangle paints](docs/specification/path-paint.md) | One authored closed rectangle run per ordered paint operation |
| [Atomic surface quads](docs/specification/surface-quads.md) | Opaque planar 3D quads, original boundary rings and whole-unit revisions |
| [Mixed coordinates](docs/specification/mixed-coordinates.md) | Retained paths/spans with independent DATA and plot-fraction channels |
| [Detached UTC calendar axes](docs/specification/calendar.md) | Detached calendar authority, bounded CPU resolution, epoch coordinates and granular capabilities |
| [Capabilities and diagnostics](docs/specification/capabilities.md) | Negotiation, adaptation, support states, and failures |
| [Queries and readback](docs/specification/queries.md) | Panel queries, result states, payloads, and snapshot coherence |
| [Transports and extensions](docs/specification/transports-extensions.md) | Encoding independence, local transport, manifests, and data sources |
| [Backend profiles](docs/specification/backend-profiles.md) | Current Matplotlib and Datoviz implementation posture |
| [Normative registries](docs/specification/registries.md) | Command kinds, visual families, capabilities, diagnostics, and payload IDs |

The documentation website publishes these files under its **Specification** navigation. The requirement registry links each accepted requirement to a current chapter and to test files that provide domain-level evidence. Those test links do not assert that each test independently verifies each listed rule. Chapter prose and registered requirements remain subject to further consolidation where field-level detail is not yet present.

## Supporting material

`specs/requirements/source_inventory.json` and `source_dispositions.json` preserve legacy path and migration provenance. Their source paths are archival references, not a claim that legacy files are present in this checkout. [requirements.json](specs/requirements/requirements.json) is the machine-readable register of accepted requirements and destinations. It does not by itself establish rule-level test coverage.

When wording conflicts, use the authority order in `AGENTS.md`: charter, architecture, this index, the current specification chapters, accepted ADRs, conformance, then implementation. Accepted ADRs explain rationale. Conformance fixtures and backend evidence validate implementation claims but do not redefine protocol semantics.
