# GSP

**One description of a scientific plot, several ways to draw it.**

GSP, the Graphics Server Protocol, lets a plotting library describe points, lines, images, meshes,
axes and cameras without choosing a renderer. The same scene can open in a GPU window or become a
PDF.

**Want to make plots?** Start with [VisPy2](https://github.com/vispy/vispy2), the Python plotting
library built on GSP. Use GSP directly when you are building a plotting tool, controlling
rendering sessions or adding a renderer.

> The GSP packages are not on PyPI yet. The first alpha targets
> VisPy2 2.0.0a1 and Datoviz 0.4.0rc4.

## How it fits together

~~~mermaid
flowchart TD
    V[VisPy2 or another plotting library] -->|scene| C[gsp-core session]
    C --> D[gsp-datoviz]
    C --> M[gsp-matplotlib]
    D --> E[Datoviz engine]
    E --> W[GPU windows and PNG]
    M --> F[Reference images, SVG and PDF]
~~~

| Package | Import | Role |
| --- | --- | --- |
| `gsp-core` | `gsp` | Scenes, sessions, feature checks and diagnostics. It needs no renderer. |
| `gsp-datoviz` | `gsp_datoviz` | GPU rendering with [Datoviz](https://datoviz.org/). |
| `gsp-matplotlib` | `gsp_matplotlib` | Reference rendering and publication files. |

Datoviz is the graphics engine. GSP is the contract that tells it what to draw. This repository
contains three packages and no umbrella package.

## Draw a scene

VisPy2 is the easiest way to create a scene. A GSP session then renders it:

```python
import gsp
import vispy2 as vp

fig, ax = vp.subplots()
ax.scatter([0, 1, 2], [0, 1, 0])
ax.fit_data()
scene = fig.to_scene()

with gsp.open_session("matplotlib", require={"output.file"}) as session:
    session.render(scene, target="scene.svg")
```

Use `"datoviz"` and a `.png` target to draw the same scene on the GPU. The session owns the
renderer and its resources. Leaving the `with` block releases them.

## Build a scene directly

You can also create every record yourself, without VisPy2:

```python
import numpy as np
from gsp import Scene
from gsp.protocol import (
    CanvasSize,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    PointVisual,
    View2D,
    VisualAttachment,
)

points = PointVisual(
    "visual:points",
    np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]),
    colors=np.array([[40, 110, 220, 255]] * 3, dtype=np.uint8),
    sizes=np.full(3, 12.0),
    coordinate_space=CoordinateSpace.DATA,
)
panel = Panel("panel:main")
view = View2D("view:main", panel.id, x_range=(-0.5, 2.5), y_range=(-0.5, 1.5))

scene = Scene(
    id="scene:points",
    panels=(panel,),
    panel_layout=ExplicitPanelLayoutV1(
        (PanelPlacement(panel.id, NormalizedRenderTargetRect(0, 0, 1, 1)),)
    ),
    visuals=(points,),
    views2d=(view,),
    attachments=(VisualAttachment(points.id, panel.id, view.id),),
    canvas_size=CanvasSize.reference_px(640, 480),
)
```

IDs connect the records: a panel reserves space, a view sets the visible range, and an attachment
places a visual in both.

## Check what a renderer supports

```python
import gsp

for backend in gsp.discover_backends(probe=True):
    print(backend.name, backend.available, backend.diagnostics)
```

Without `probe=True`, discovery only reads package metadata. Pass the features you need to
`open_session(require={...})` to fail early if one is missing. GSP reports unsupported features
and adaptations instead of hiding them.

## Install

You need Python 3.13 or newer. From this repository, in a clean virtual environment, build the
packages with VisPy2 checked out alongside:

```console
python -m pip install "build>=1,<2"
mkdir -p ../wheels
python -m build --wheel --outdir ../wheels packages/gsp-core
python -m build --wheel --outdir ../wheels packages/gsp-datoviz
python -m build --wheel --outdir ../wheels packages/gsp-matplotlib
python -m build --wheel --outdir ../wheels ../vispy2
```

Add the matching Datoviz 0.4 development wheel to that fresh directory, then install the set:

```console
python -m pip install ../wheels/*.whl
```

GPU rendering also needs a working Vulkan driver. The Datoviz adapter accepts
`datoviz>=0.4.0rc3,<0.5`, but newer features need a later development wheel.
[Matching the Datoviz runtime](docs/release-readiness.md#matching-the-datoviz-runtime) explains
the difference. To use a Datoviz source checkout, set `GSP_DATOVIZ_SOURCE` to its path.

## Know the limits

- Feature support depends on the installed renderer. Check capabilities, not backend names.
- Matplotlib approximates depth in 3D scenes. Use Datoviz when surfaces must hide each other.
- Datoviz enables 3D navigation when the runtime supports retained camera updates, state readback and input.
- Remote rendering, a general command server and arbitrary extensions are not ready for use.

The [protocol and backend guide](docs/protocol-and-backends.md) covers sessions, updates, queries
and each renderer's limits.

## Learn more

| I want to… | Go to |
| --- | --- |
| Make plots | [VisPy2](https://github.com/vispy/vispy2) |
| Use sessions and backends | [Protocol and backend guide](docs/protocol-and-backends.md) |
| Read the specification | [Specification](docs/specification/index.md) |
| Understand the design | [Architecture](ARCHITECTURE.md) and [project charter](PROJECT_CHARTER.md) |
| Follow the release | [Release readiness](docs/release-readiness.md) and [changelog](CHANGELOG.md) |
| Inspect test evidence | [Qualification](QUALIFICATION.md) |
| See pending engine work | [Datoviz requests](docs/datoviz-rc4-requests.md) |
| Review a candidate | [VisPy2 project review](https://github.com/vispy/vispy2/blob/main/docs/review.md) |

GSP is curated from the `vispy/GSP_API` research prototype. Read [provenance](PROVENANCE.md) and
the [migration manifest](migration-manifest.json) before importing code from it. GSP is available
under the [project license](LICENSE).
