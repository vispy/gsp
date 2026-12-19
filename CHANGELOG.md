# Changelog

GSP `1.0.0a1` was published on 19 December 2026 alongside VisPy2 `2.0.0a1`
and Datoviz `0.4.0rc4`. The Python packages implement parts of protocol **0.2**.

## 1.0.0a1 — 2026-12-19

### Rendering and interaction

- The raw Datoviz renderer navigation entry now refuses a View2D on a projected (polar) panel
  by name (`GSP_VIEW2D_PROJECTED_FIELD_UNSUPPORTED`) before changing anything. It no longer
  rotates the polar guides while the markers and queries stay put. Product sessions already
  enabled no projected navigation.
- Enabling raw Datoviz live navigation on a projected panel is refused the same way before any
  panel switch, live view, input router or subscription is created. Cartesian panels beside a
  polar one stay navigable.
- A panel title above a polar guide keeps its gap above the top angle label instead of
  overlapping it. The Matplotlib reference does this itself; Datoviz needs a native runtime
  with the matching panel-title fix.
- Added opt-in per-path `PathRenderingOptions` (`auto`/`envelope`) with structured
  `PathRenderingSession` reports; stroked rendering remains the default.
- Add paired synchronous frame outcomes and owned hosted subscriptions; notify producers before presentation resumes and resize resources retire.

- Render protocol points as circles without an implicit Matplotlib edge stroke, preserving
  their declared pixel diameters independently of global Matplotlib styling.

- Enable native image alpha blending for translucent RGBA uploads, and keep Matplotlib
  grid guides below semantic data attachments, including negative drawing layers.
- Twin and secondary axis guides can draw grid lines. They follow `grid_z_order` like
  primary grids; both adapters used to refuse them. A minor grid drawn without the major
  grid now follows `grid_z_order` too.
- Added opt-in Matplotlib `depth_order="approximate"` for ordering mesh faces, spheres,
  vectors, pixels and primitives across visuals. Legacy ordering remains the default;
  intersections and overlapping depth ranges retain documented approximation limits.
- Added explicit legacy, unlit and Lambert sphere shading modes, with compatible native
  Lambert bindings required for Datoviz.
- Added caller-owned live layout providers so consumed layouts can refresh after resize
  without accepting stale navigation or query geometry.
- Fixed Matplotlib fill seams and plot clipping, native axis registration and colorbar
  reserves; added direct Matplotlib 2D and 3D navigation and optional adapted native titles.
- The Matplotlib reference now draws a `View3D` in its whole allocated panel, as Datoviz
  does. It used to add Matplotlib's default subplot margins inside the panel, which made 3D
  data about 1.3 times smaller than on the native backend. A panel title or colorbar takes
  its room before projection, and 2D panels are unchanged.

### Protocol

- Detached semantic array payloads from caller storage and made them permanently read-only.
- Added optional `PointUpdateSession` (`scene.update.points.v1`) with stable resource identity,
  complete structural validation, and per-scene revisions.
- Exposed bounded Datoviz `MeshPickSession` (`query.mesh.single.v1`) through caller-owned sessions,
  preserving explicit native freshness, stale results, and unsupported multi-visual cases.

- Made `Panel` identity-only and moved outer allocation into required scene-level
  `layout.panel.explicit_rects.v1` intent.
- Made resolved layout explicitly per-panel with one protocol-defined edge quantizer.
- Moved rectangular clipping from `View2D` to `VisualAttachment.clip_scope`.
- Removed producer-emission identifiers from GSP capabilities; only renderer execution
  capabilities remain.

### Packaging

- Include PEP 561 `py.typed` markers in both adapter distributions so installed consumers
  can use their annotations, matching the existing typed-package classifiers.
- Prepared all three GSP packages for the coordinated VisPy2 and Datoviz v0.4 launch; the Datoviz adapter declares a compatible RC3-or-later runtime dependency; the supported coordinated alpha uses Datoviz 0.4.0rc4.
- Require explicit source-checkout selection so an installed runtime cannot be silently replaced by a sibling checkout.
- Added package long descriptions, SPDX licensing, project URLs, classifiers, and license files.

### Native interaction

- Apply the initial recognized drag movement and route mixed-panel input through each panel's native plot rectangle, including after resize.
- Pump interactive frames until exit without reaping native input routers before Python callbacks are unsubscribed.

### Documentation

- Repaired specification tables and requirement destinations; added automated traceability checks.
- Split adapter orchestration from visual lowering, queries, capture, layout, and navigation.
- Fixed Matplotlib attachment ordering, failed-render cleanup, and point footprint queries across
  zoom, DPI, and device scale; corrected Datoviz semantic identity in individual query hits.

- Designated the fresh-root GSP repository as the canonical GSP 0.2 specification home.
- Corrected current native gallery and DATA-space image evidence.

## 0.2.0a1 — unpublished candidate

### Added

- Backend-independent semantic scene, resource, view, layout, capability, diagnostic, transport,
  query, and security records.
- Lazy backend discovery and explicit caller-owned sessions.
- Matplotlib reference/publication provider.
- Development Datoviz v0.4 retained GPU provider with capability-gated execution.
- Versioned conformance fixtures and installed-wheel qualification.

### Boundaries

- The canonical specification remains an alpha contract under active pre-publication refinement.
- Binary IPC and production remote transports are reserved.
- Comprehensive 3D, image-texel, and glyph readback remain capability-gated or unsupported.
- Datoviz requires a compatible installed runtime or an explicitly selected development source. Exact artifact and human review gates remain separate.
