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

Use an environment with VisPy2, `gsp-datoviz` and a compatible Datoviz runtime.
The final export also needs `gsp-matplotlib`. Follow the
[installation and backend guide](protocol-and-backends.md) to prepare the environment.

```python
import math
import vispy2 as vp

x = [i / 50 for i in range(501)]
y = [math.sin(value) for value in x]

fig, ax = vp.subplots()
ax.plot(x, y, color=[40, 110, 220, 255], width=2)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Signal")
ax.fit_data()

# This creates semantic records without opening a renderer.
scene = fig.to_scene()
print(scene.id)
print(len(scene.panels), len(scene.visuals), len(scene.views2d))
print(type(scene.visuals[0]).__name__)  # PathVisual

# Render the inspected snapshot to a native GPU image.
with vp.open_session("datoviz", require={"output.file"}) as session:
    session.render(scene, target="signal.png")

# Export the same snapshot through the publication backend.
with vp.open_session("matplotlib", require={"output.file"}) as session:
    session.render(scene, target="signal.svg")
```

<div class="gsp-outputs">
  <figure><img src="assets/signal.png" alt="Blue sinusoid rendered with Datoviz"><figcaption>Datoviz · PNG</figcaption></figure>
  <figure><img src="assets/signal.svg" alt="The same signal exported through Matplotlib"><figcaption>Matplotlib · SVG</figcaption></figure>
</div>

The PNG and SVG come from the same scene. Their renderers can differ in appearance
and supported features. Sessions advertise capabilities so a producer can check
requirements before asking for an operation. A capability check does not promise
identical pixels across backends.

For an interactive native window, use `fig.show()` in a desktop Python process.
The [backend guide](protocol-and-backends.md) explains session ownership, capability
checks, queries and current limitations.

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
