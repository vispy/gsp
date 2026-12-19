# Backend profiles

If you draw a textured mesh, or a 3D scatter of `PointVisual` data, will Matplotlib and Datoviz both render it? A backend profile answers questions like this by reporting what an implementation supports. A profile never redefines protocol semantics: a command, field, or visual family means the same thing whichever backend renders it. When a backend cannot honor a request, its profile states the outcome, such as a refusal or an explicit diagnostic.

Identifiers come from [Normative registries](registries.md); transport limits come from [Transports and extensions](transports-extensions.md).

| Backend | Status | Role |
|---|---|---|
| Matplotlib | Current profile | Reference and publication backend for accepted 2D semantics, scalar color behavior, guides, layout, and many query paths |
| Datoviz v0.4 | Current profile | Flagship retained GPU target; support is advertised per capability and per exact feature combination |
| Datoviz v0.3, `RendererBase`, environment-variable selection, Flask network renderer | Compatibility material only | Not a current backend or transport profile |

## Matplotlib

| Feature | Support |
|---|---|
| 3D meshes | Adapted reference raster implementation. Exact GPU clipping, depth, or interaction equivalence is not established. |
| 3D DATA positions | Projected on the CPU (see below) |
| Texture2D meshes | Unsupported. Rendering must produce an explicit diagnostic, not a flat-color substitute. |

### 3D DATA positions

DATA `(N,3)` positions of `PointVisual`, `MarkerVisual`, `SegmentVisual`, and `PathVisual` on a `View3D`:

- are projected on the CPU in float64 through the view's camera, projection, and `DataBox3D` (`project_view3d_data_point`), as for `PixelVisual` and `VectorVisual`;
- are reprojected on every retained camera update;
- are never drawn as their raw x/y in 2D data units;
- are refused when combined with a 2D visual transform.

Producer arrays are read only.

## Datoviz v0.4

### Drawing and picking

Datoviz draws points, pixels, markers, spheres, vectors, segments, paths, primitives, images and meshes. For all ten families, an item query can identify the frontmost item under the pointer. To ask for a mesh face or an image sample, check the separate [query capabilities](queries.md).

The adapter can keep a 2D view open as you navigate. In 3D, the nearest fragment wins for fully opaque meshes in data coordinates when the session reports `meshvisual.positions3d.opaque_depth.v1`. See [mesh materials](visuals.md#meshes) for the restrictions on flat Lambert lighting and unlit textures.

### Texture2D sampling

The adapter reports texture support only if the installed Datoviz bindings expose the sampling controls for a texture slot. With Datoviz 0.4.0rc4, check two capabilities.

| To use | Look for |
|---|---|
| An unlit texture with nearest sampling, clamped edges and no mipmaps | `meshvisual.material.texture2d_unlit.v1` |
| Linear filtering selected by the visual | Also require `meshvisual.texture_filter.linear.v1` |

### Limitations

- Text and guide behavior is adapted, feature by feature.
- Mesh-face and image pixel/sample queries are each verified independently.
- Offscreen cases run isolated so that a crash does not affect other cases.
- Offscreen PNG output prefers caller-owned RGBA readback and keeps a file-capture compatibility path. A successful image capture does not prove that queries or layout match exactly.

### Nonlinear View2D

On a log or symlog `View2D`, DATA `TextVisual` (clipped or `ClipScope.PANEL`) and straight `VectorVisual` use the native coordinate transform for their anchors. Before drawing, the adapter calls `dvz_panel_visual_coord_supported` without using the GPU. It checks for two results.

- glyph and vector anchors as supported on log and symlog chains;
- a sphere control as unsupported.

A runtime without that report refuses them (`GSP_VIEW2D_UNSUPPORTED_SCALE`). As in the native contract, sphere and image visuals stay refused on nonlinear views.

## Compatibility-only implementations <span id="legacy-implementations"></span>

The Datoviz v0.3 renderer, the `RendererBase` object API, environment-variable backend selection, and the Flask network renderer are kept only for compatibility. They are not current backend or transport profiles.

## Which source is authoritative <span id="runtime-authority"></span>

This chapter summarizes known evidence. For an installed backend build, the active session's capability snapshot is authoritative.

## Related chapters

- [Normative registries](registries.md): the visual families and command kinds that profiles report support for.
- [Transports and extensions](transports-extensions.md): the rules that keep result states and diagnostics intact between backend and caller.
