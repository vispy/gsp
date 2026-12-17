# Reference

This page lists the existing specification chapters and groups them by task. It does not define an API. Each link goes to a normative chapter. Read that chapter for the exact rules.

A GSP producer describes a scene once. A renderer then reports which parts it can draw, which parts it must adapt and which parts it cannot support. In the specification's own example, a scatter plot has point coordinates, a view and a mapping from data values to colors. A GPU window and an exported figure can both use that description, even if they draw different pixels.

For a general introduction, start with the [specification overview](specification/index.md).

## Four kinds of information

Keep these four kinds of information separate. They answer different questions.

### 1. Protocol contract

The chapters define valid meaning and valid data. The words **must**, **must not**, **should** and **may** state requirements. The current protocol version is **0.2**.

Accepting a rule into the protocol does not mean any backend implements it. The [overview](specification/index.md) states that protocol acceptance and backend implementation are independent:

- A protocol rule defines valid meaning and data.
- A producer may or may not offer a convenience API for that rule.
- A backend may advertise strict, adapted, partial or no support.
- A query capability is separate from the matching rendering capability.

### 2. Registries

The requirement registry at `specs/requirements/requirements.json` records accepted requirements. Older source paths show where a requirement came from.

The registry also controls removals. If a field or rule is missing from a chapter, treat that as an open documentation gap. It does not mean the behavior was removed. A breaking removal needs an explicit disposition in the requirement registry.

Diagnostics and identifiers are covered in [diagnostics and identifiers](specification/registries.md).

### 3. Backend profiles

[Backend profiles](specification/backend-profiles.md) let you compare renderers. A profile describes how a backend supports features. It does not change the protocol contract.

To find out whether a feature is available in a given session, use the negotiated [protocol version](specification/protocol.md) and the advertised [capabilities](specification/capabilities.md). Don't rely on a package version number.

### 4. Implementation evidence

The Python packages use their own release numbers, separate from the protocol version. For example, `gsp-core` 1.0.0a1 advertises protocol 0.2.

An advertisement like this shows what one package claims. It is not part of the protocol contract and does not promise behavior in other implementations.

## Chapters by task

### Build a plotting library

Start here if you produce scenes.

- [Scene model](specification/scene.md): identifiers, panels, views, visuals, guides and how their states relate.
- [Resources and data](specification/resources.md): buffers, textures, data locality and virtual sources.
- [Visual semantics](specification/visuals.md): rules shared by all visuals and each accepted visual family.

### Implement a renderer

Start here if you consume scenes and draw them.

- [Protocol lifecycle](specification/protocol.md): sessions, initialization, commands, batches, execution and shutdown.
- [Capabilities](specification/capabilities.md): how a renderer advertises strict, adapted, partial or no support.
- [Diagnostics and identifiers](specification/registries.md).
- [Backend profiles](specification/backend-profiles.md): compare your renderer with the existing profiles.

### Implement interaction

- [Views, transforms and layout](specification/views-layout.md): coordinate spaces, View2D, View3D, navigation and resolved layout.
- [Queries](specification/queries.md): a query must use the correct snapshot of a scene that is changing.

Query support is advertised separately from rendering support. A backend can draw a feature without supporting queries on it.

### Coordinates, axes and guides

- [Coordinate transforms](specification/xform.md): coordinate mappings and projected views.
- [Twin and secondary axes](specification/axes2.md): domain sharing, axis placement and secondary scales.
- [3D axes](specification/axes3d.md): data boxes and guides that depend on the camera.
- [Polar guides](specification/polar-guides.md): radial and angular axes.

### Text

- [Text markup](specification/text-markup.md): mathematical expressions and the constraints on rendering them.

### Specialized geometry

- [Explicit rectangle paints](specification/path-paint.md): one authored closed rectangle run for each ordered paint operation.
- [Atomic surface quads](specification/surface-quads.md): opaque planar 3D quads, their original boundary rings and revisions of a whole unit at a time.

## Chapter summary

| Chapter | Defines | Main task |
|---|---|---|
| [Protocol lifecycle](specification/protocol.md) | Sessions, initialization, commands, batches, execution, shutdown | Renderer |
| [Scene model](specification/scene.md) | Identifiers, panels, views, visuals, guides, state relationships | Producer |
| [Resources and data](specification/resources.md) | Buffers, textures, data locality, virtual sources | Producer |
| [Visual semantics](specification/visuals.md) | Shared visual rules, accepted visual families | Producer |
| [Views, transforms and layout](specification/views-layout.md) | Coordinate spaces, View2D, View3D, navigation, resolved layout | Interaction |
| [Coordinate transforms](specification/xform.md) | Coordinate mappings, projected views | Coordinates |
| [Twin and secondary axes](specification/axes2.md) | Domain sharing, axis placement, secondary scales | Axes |
| [3D axes](specification/axes3d.md) | Data boxes, camera-dependent guides | Axes |
| [Polar guides](specification/polar-guides.md) | Radial and angular axes | Axes |
| [Text markup](specification/text-markup.md) | Mathematical expressions, rendering constraints | Text |
| [Explicit rectangle paints](specification/path-paint.md) | Ordered rectangle paint operations | Geometry |
| [Atomic surface quads](specification/surface-quads.md) | Opaque planar 3D quads | Geometry |
