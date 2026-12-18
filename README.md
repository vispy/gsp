# GSP

**Describe a scientific plot once. Draw it in several ways.**

GSP stands for Graphics Server Protocol. A plotting library uses it to describe points, lines,
images, meshes, axes and cameras without picking a renderer. The same scene can open in a GPU
window or be saved as a PDF.

**Want to make plots?** Start with [VisPy2](https://github.com/vispy/vispy2), the Python plotting
library built on GSP. Use GSP directly if you are building a plotting tool, controlling rendering
sessions or adding a renderer.

> **Alpha status:** the GSP packages are not on PyPI yet. The first alpha targets
> VisPy2 2.0.0a1 and Datoviz 0.4.0rc4.

## Packages

This repository contains three packages. There is no umbrella package.

| Package | Import | Role |
| --- | --- | --- |
| `gsp-core` | `gsp` | Scenes, sessions, feature checks and diagnostics. Needs no renderer. |
| `gsp-datoviz` | `gsp_datoviz` | GPU rendering with [Datoviz](https://datoviz.org/). |
| `gsp-matplotlib` | `gsp_matplotlib` | Reference rendering and publication files. |

Datoviz is the graphics engine. GSP is the contract that tells it what to draw.

## Draw a scene

The easiest way to build a scene is with VisPy2. A GSP session then renders it:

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

To draw the same scene on the GPU, use `"datoviz"` with a `.png` target. The session owns the
renderer and its resources, and releases them when the `with` block ends.

## Check what a renderer supports

```python
import gsp

for backend in gsp.discover_backends(probe=True):
    print(backend.name, backend.available, backend.diagnostics)
```

Without `probe=True`, discovery reads only package metadata. To fail early when a feature is
missing, pass the features you need to `open_session(require={...})`. GSP reports unsupported
features and adaptations openly rather than hiding them.

## Install (alpha, local wheels)

You need Python 3.13 or newer. Use a clean virtual environment. From this repository, with
VisPy2 checked out next to it, build into an empty or new `../wheels` directory.

```console
python -m pip install "build>=1,<2"
python -m build --wheel --outdir ../wheels packages/gsp-core
python -m build --wheel --outdir ../wheels packages/gsp-datoviz
python -m build --wheel --outdir ../wheels packages/gsp-matplotlib
python -m build --wheel --outdir ../wheels ../vispy2
```

Add the Datoviz 0.4.0rc4 wheel for your platform to that new directory, then install all the wheels:

```console
python -m pip install --find-links ../wheels "vispy2[datoviz,matplotlib]==2.0.0a1" "datoviz==0.4.0rc4" "matplotlib==3.11.2"
python -m pip check
```

Notes:

- GPU rendering also needs a working Vulkan driver.
- Use Datoviz 0.4.0rc4 for this alpha. RC3 lacks features used by the examples. See
  [Matching the Datoviz runtime](docs/release-readiness.md#matching-the-datoviz-runtime).
- To use a Datoviz source checkout, set `GSP_DATOVIZ_SOURCE` to its path.

## Known limits

- Feature support depends on the installed renderer. Check capabilities, not backend names.
- Matplotlib approximates depth in 3D scenes. Use Datoviz when surfaces must hide each other.
- Datoviz enables 3D navigation when the runtime supports retained camera updates, state
  readback and input.
- Remote rendering, a general command server and arbitrary extensions are not ready for use.

The [protocol and backend guide](docs/protocol-and-backends.md) covers sessions, updates, queries
and the limits of each renderer.

## Provenance and license

GSP is curated from the `vispy/GSP_API` research prototype. Before importing code from it, read
[provenance](PROVENANCE.md) and the [migration manifest](migration-manifest.json).

GSP is available under the [project license](LICENSE).
