# Graphics Server Protocol

**One scene, two renderers.** Describe a plot once in Python. Use Datoviz for
an interactive GPU window and Matplotlib for a publication figure. GSP defines
what the data, marks, axes and camera mean in both.

[Read the specification](specification/index.md){ .md-button }
[Backend guide](protocol-and-backends.md){ .md-button }

<div class="gsp-flow" role="img" aria-label="VisPy2 creates a GSP scene. A caller-owned session selects Datoviz or Matplotlib to render it.">
  <div class="gsp-flow-step"><strong>VisPy2</strong><br>Author a figure</div>
  <span class="gsp-flow-arrow" aria-hidden="true">→</span>
  <div class="gsp-flow-step"><strong>GSP scene</strong><br>Inspect the data</div>
  <span class="gsp-flow-arrow" aria-hidden="true">→</span>
  <div class="gsp-flow-step"><strong>Backend session</strong><br>Render with Datoviz or Matplotlib</div>
</div>

A **scene** is an immutable snapshot of what to draw. It owns no window or native
renderer. A **session** owns backend resources, reports supported capabilities and
executes rendering or interaction. You can inspect a scene before opening a session.
Closing the session releases its resources.

[User guide](user-guide.md){ .gsp-path title="Plotting data" }
[Developer guide](developer-guide.md){ .gsp-path title="Writing a producer or backend" }
[Reference](reference.md){ .gsp-path title="Chapters by task" }

## Inspect a scene, then render it

<div class="gsp-outputs">
  <figure><img src="assets/signal.png" alt="Blue sinusoid rendered with Datoviz"><figcaption>Datoviz · PNG</figcaption></figure>
  <figure><img src="assets/signal.svg" alt="The same signal exported through Matplotlib"><figcaption>Matplotlib · SVG</figcaption></figure>
</div>

The PNG and SVG come from the same scene. Their renderers can differ in appearance
and supported features. Sessions advertise capabilities so a producer can check
requirements before asking for an operation. A capability check does not promise
identical pixels across backends.

[View the Python example](examples.md){ .md-button }

## Choose your next step

| If you want to… | Continue with… |
| --- | --- |
| Learn the core ideas: scenes, sessions, capabilities and queries | [Concepts](concepts.md) |
| Find the reading path for your role | [User guide](user-guide.md) |
| Use GSP beneath a Python application | [Protocol and backends](protocol-and-backends.md) |
| Update a retained 2D scene | [Retained 2D updates](retained-2d-updates.md) |
| Choose a representation for dense lines | [Path rendering](path-rendering.md) |
| Understand what belongs in a scene | [Scene model](specification/scene.md) and [visual semantics](specification/visuals.md) |
| Implement a producer or backend | [Protocol lifecycle](specification/protocol.md), [capabilities](specification/capabilities.md) and [backend profiles](specification/backend-profiles.md) |
| Add picking or state readback | [Queries and readback](specification/queries.md) |
| Work on transport or interoperability | [Transports and extensions](specification/transports-extensions.md) and [normative registries](specification/registries.md) |

Read the [GSP 0.2 specification](specification/index.md) for the full contract.

## Versions

The Python packages **1.0.0a1** implement parts of **protocol 0.2**.
The specification is a consolidation draft. Where a chapter is incomplete,
the accepted detailed requirements remain authoritative.
