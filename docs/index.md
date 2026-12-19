# Graphics Server Protocol

Can one Python plot give you both an interactive GPU window and a publication figure, without describing it twice? That is what GSP is for. **One scene, two renderers:** describe the plot once, then render it with Datoviz for an interactive GPU window or with Matplotlib for a publication figure. GSP defines what the data, marks, axes and camera mean in both.

[Read the specification](specification/index.md){ .md-button }
[Backend guide](protocol-and-backends.md){ .md-button }

<div class="gsp-flow" role="img" aria-label="VisPy2 creates a GSP scene. A caller-owned session selects Datoviz or Matplotlib to render it.">
  <div class="gsp-flow-step"><strong>VisPy2</strong><br>Author a figure</div>
  <span class="gsp-flow-arrow" aria-hidden="true">→</span>
  <div class="gsp-flow-step"><strong>GSP scene</strong><br>Inspect the data</div>
  <span class="gsp-flow-arrow" aria-hidden="true">→</span>
  <div class="gsp-flow-step"><strong>Backend session</strong><br>Render with Datoviz or Matplotlib</div>
</div>

## Scenes and sessions

GSP keeps *what to draw* separate from *what draws it*:

| Object | What it is | What it owns or does |
| --- | --- | --- |
| **Scene** | An immutable snapshot of what to draw | Owns no window or native renderer |
| **Session** | A connection to one backend | Owns backend resources, reports supported capabilities, and executes rendering or interaction |

The typical workflow:

1. Build and inspect a scene.
2. Open a session only when you want to render it.
3. Close the session to release its resources.

<div class="gsp-journeys">
  <section class="gsp-journey"><div class="gsp-path-number" aria-hidden="true">01</div><h2>Plotting data</h2><a class="gsp-journey-primary" href="user-guide/">User guide <span aria-hidden="true">↗</span></a><ol><li><a href="concepts/">Concepts</a></li><li><a href="protocol-and-backends/">Choosing a backend</a></li><li><a href="examples/">View the Python example</a></li></ol></section>
  <section class="gsp-journey"><div class="gsp-path-number" aria-hidden="true">02</div><h2>Writing a producer or backend</h2><a class="gsp-journey-primary" href="developer-guide/">Developer guide <span aria-hidden="true">↗</span></a><ol><li><a href="specification/scene/">Scene model</a></li><li><a href="specification/capabilities/">Capabilities and diagnostics</a></li><li><a href="specification/backend-profiles/">Backend profiles</a></li></ol></section>
  <section class="gsp-journey"><div class="gsp-path-number" aria-hidden="true">03</div><h2>Chapters by task</h2><a class="gsp-journey-primary" href="reference/">Reference <span aria-hidden="true">↗</span></a><ol><li><a href="specification/views-layout/#resolved-layout">Views, transforms and layout</a></li><li><a href="specification/queries/">Queries and readback</a></li><li><a href="specification/registries/">Normative registries</a></li></ol></section>
</div>

## Inspect a scene, then render it

<div class="gsp-outputs">
  <figure><img src="assets/signal.png" alt="Blue sinusoid rendered with Datoviz"><figcaption>Datoviz · PNG</figcaption></figure>
  <figure><img src="assets/signal.svg" alt="The same signal exported through Matplotlib"><figcaption>Matplotlib · SVG</figcaption></figure>
</div>

Both images come from the same scene, yet the renderers can differ in appearance and in which features they support. Each session advertises its capabilities, so a producer can check requirements before requesting an operation. Passing a capability check does not mean backends produce identical pixels.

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

The [GSP 0.2 specification](specification/index.md) contains the full contract.

## Versions

Published on **19 December 2026**, GSP **1.0.0a1** works with VisPy2 **2.0.0a1**
and Datoviz **0.4.0rc4**.

Install GSP with both rendering adapters in a Python 3.13 environment.

```bash
python -m pip install "gsp-core==1.0.0a1" "gsp-datoviz==1.0.0a1" "gsp-matplotlib==1.0.0a1" "datoviz==0.4.0rc4"
```

| Component | Version | Status |
| --- | --- | --- |
| Python packages | **1.0.0a1** (alpha) | Implement parts of protocol 0.2, not all of it |
| Protocol specification | **0.2** | Draft describing how producers and backends exchange scenes |

For exact field names, defaults and allowed values, see the [registries](specification/registries.md).

What an installed backend supports also depends on its runtime. To find out what is available, check the session's capabilities and diagnostics rather than this page.
