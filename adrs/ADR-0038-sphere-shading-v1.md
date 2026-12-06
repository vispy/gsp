# ADR-0038 - Opt-in sphere shading v1

## Status

Accepted for the bounded sphere contract. ADR-0026 continues to govern mesh Lambert shading.

## Decision

`SphereVisual.shading` is a `SphereShading` selector with `legacy`, `unlit_rgba`, and `lambert` values. Its default is `legacy`. Omitted fields in v1 records mean `legacy`; producers must serialize an explicit nonlegacy selector when opting in. Existing sphere records retain their backend-dependent appearance: Matplotlib uses its historical unlit or lit circle reference according to declared view lights, while Datoviz retains its native default material. `spherevisual.v1` alone makes no material parity promise.

The capabilities `spherevisual.shading.unlit_rgba.v1` and `spherevisual.shading.lambert.v1` declare the new modes separately. Unlit returns base protocol RGBA. Lambert uses the outward analytic sphere normal `normalize(surface_position - center)` in DATA coordinates, and the world-fixed `View3D` ambient and optional directional light. For finite nonzero input normals and light directions, normalize both before evaluating:

```text
D = intensity * max(0, dot(normalize(normal), normalize(direction_to_light)))
L = clamp(ambient + D, 0, 1)
output.rgb = clamp(base.rgb * L, 0, 1)
output.a = base.a
```

When the directional light is absent, `D = 0`. Both intensities use the existing finite `[0,1]` View3D fields; zero lights produce black RGB while preserving alpha. Uint8 channels are divided by 255 before evaluation. Arithmetic is over normalized protocol RGB, with no sRGB, linear-light, gamma, tone-mapping, or color-management claim. The illumination factor clamps before multiplication; clamping only the final RGB would change the result when ambient plus diffuse exceeds one. Camera changes do not rotate the light in DATA coordinates. Alpha blending and transparent depth remain separately qualified.

## Backend mappings

Matplotlib evaluates Lambert with CPU camera-ray/sphere intersections and outward normals, including perspective views. Each sphere remains an independently rasterized stamp with center-depth painter ordering. The ray path currently requires each sphere to lie wholly ahead of the camera (`camera_forward_distance > radius`). Its silhouette and material arithmetic can be tested locally, but it does not provide a shared depth buffer, intervisual occlusion, or strict analytic surface-depth capability. The legacy mode retains the view-plane circle reference.

Datoviz uses an appended public Lambert material model whose GLSL and WGSL implementations clamp illumination before multiplying RGB and have no specular term. GSP binds a white ambient light and at most one white directional light to the panel, including an explicit zero ambient light when Lambert has no lights. GSP only accepts the new modes with `legacy_srgb_blend`, where native material arithmetic operates on normalized protocol channels. The existing native color attribute is RGBA8, so floating protocol colors retain that upload quantization; image comparisons use byte colors and explicit raster tolerances rather than claiming bit-exact float output. Other color pipelines fail explicitly until separately qualified. Existing native Phong defaults remain unchanged. Native ambient visibility multiplies only the ambient term before the Lambert clamp, following its existing lighting contract; GSP does not enable that effect in this slice.

This decision adds no general material graph, public normal arrays, specular controls, light graph, camera-relative lights, or new depth capability. A backend must reject unsupported new modes rather than silently substitute its legacy appearance.
