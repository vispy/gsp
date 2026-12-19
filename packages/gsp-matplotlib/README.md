# gsp-matplotlib

Matplotlib reference, conformance, and publication provider for GSP.

The first alpha, **1.0.0a1**, was published on 19 December 2026 alongside
VisPy2 **2.0.0a1** and Datoviz **0.4.0rc4**.

```bash
python -m pip install "gsp-matplotlib==1.0.0a1"
```

This installs the exactly matching `gsp-core` version. The provider imports as
`gsp_matplotlib` and registers the `matplotlib` backend lazily with GSP.

Matplotlib is the deterministic reference and publication backend. GPU-oriented depth, raster, and
billboard behavior may use explicitly documented adaptations rather than claiming pixel identity
with GPU providers.

`session.render(scene, depth_order="approximate")` and
`session.display(scene, depth_order="approximate")` opt into panel-wide painter ordering
for projected 3D geometry. The default, `depth_order="legacy"`, preserves existing output.
Invalid values are rejected before creating a figure. The option also applies during camera
navigation and resize, and is consumed by the adapter before PNG, SVG or PDF export.

Approximate mode sorts individual mesh faces (or existing merged coplanar quads), complete
spheres, complete vectors including their caps, pixels, and primitive points, segments and
triangles from farthest to nearest within each equal attachment `z_order` layer. Pixels and
points use anchor depth, spheres use center depth, and faces, segments and vectors use mean
vertex or endpoint depth. Equal depths keep visual and item source order. Explicit attachment
layers take precedence. Within one layer, annotations and depth-disabled meshes draw after
sorted geometry; depth-disabled mesh faces retain their source order.

This is representative-depth sorting without a shared depth buffer. Intersecting surfaces,
cyclic overlaps, overlapping depth ranges, large spheres and long vectors can still be ordered
incorrectly. A vector or sphere cannot be partly occluded using its single depth key. Arbitrary
transparency, geometric near-plane clipping, strict frontmost picking and per-fragment occlusion
are outside this adaptation. Depth testing without depth writing cannot be reproduced by this
painter and receives an adaptation diagnostic. Strict depth and analytic sphere surface-depth
capabilities remain unadvertised. Rasterization differences from GPU providers apply independently
of these ordering limits.
