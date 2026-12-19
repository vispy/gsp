# Inspect a scene, then render it

How can you see what a VisPy2 plot contains before anything is drawn, then get both a GPU-rendered PNG and a publication SVG from that same snapshot? The example below plots a sine wave, inspects the resulting scene and renders it twice.

## Before you start

| You need | Used for |
|---|---|
| VisPy2, `gsp-datoviz` and a compatible Datoviz runtime | Building the scene and rendering the PNG |
| `gsp-matplotlib` | The final SVG export |

To prepare the environment, follow the [installation and backend guide](protocol-and-backends.md).

## Build, inspect and render one scene

`fig.to_scene()` turns the figure into semantic records without opening a renderer, so you can inspect its panels, visuals and 2D views first. Each `vp.open_session(...)` block then renders that snapshot with one backend.

```bash
python -m pip install "vispy2[datoviz,matplotlib]==2.0.0a1" "datoviz==0.4.0rc4"
```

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
  <figure><img src="../assets/signal.png" alt="Blue sinusoid rendered with Datoviz"><figcaption>Datoviz · PNG</figcaption></figure>
  <figure><img src="../assets/signal.svg" alt="The same signal exported through Matplotlib"><figcaption>Matplotlib · SVG</figcaption></figure>
</div>

### What to expect from two backends

Both images come from the same scene, but their renderers can differ in appearance and in the features they support. Sessions advertise capabilities, so a producer can check requirements (such as `output.file` above) before asking for an operation. Passing a capability check does not promise identical pixels across backends.

For an interactive native window, call `fig.show()` in a desktop Python process. The [backend guide](protocol-and-backends.md) covers session ownership, capability checks, queries and current limitations.

<span id="practical-examples"></span>

## Protocol record examples

This part is for producer and backend authors. The examples build lower-level `gsp.protocol` records directly. They are illustrative and render nothing.

| Rule | Detail |
|---|---|
| Ids | Must satisfy `validate_id`, defined in `gsp/protocol/ids.py` |
| Resource records | Check themselves on construction and raise `ValueError` or `TypeError` if invalid |
| `data` passed as a `memoryview` | In-process fast path only; debug JSON and remote transports use their own encoding |

<span id="describing-data-as-resources"></span>

### Describe data as resources

For a summary of each field, see [Concepts](concepts.md#views-resources-and-visuals). The normative rules are in [Resources](specification/resources.md).

#### Buffer and attribute view

Describe a buffer, then an attribute view that reads from it by `resource_id`:

```python
import numpy as np
from gsp.protocol.resources import AttributeSource, BufferResource, ResourceUsage

positions = np.zeros((100, 3), dtype=np.float32)
buffer = BufferResource(
    id="positions",
    dtype="float32",
    shape=(100, 3),
    byte_length=positions.nbytes,
    usage=(ResourceUsage.ATTRIBUTE,),
    data=memoryview(positions),
)
source = AttributeSource(resource_id="positions", dtype="float32", shape=(100, 3))
```

Mistakes fail early. Passing `byte_length=0` together with that `data` raises `ValueError("data byte length does not match byte_length")` at construction, so the error never reaches a session.

#### Buffer and texture resources

A `Texture2D` takes an `(H, W, 4)` RGBA8 image:

```python
import numpy as np
from gsp.protocol.resources import BufferResource, ResourceUsage, Texture2D

x = np.linspace(0.0, 10.0, 501, dtype=np.float32)
positions = BufferResource(
    id="signal-x",
    dtype="float32",
    shape=x.shape,
    byte_length=x.nbytes,
    usage=(ResourceUsage.ATTRIBUTE,),
    data=memoryview(x),  # in-process fast path only
)

image = np.zeros((64, 64, 4), dtype=np.uint8)  # (H, W, 4) RGBA8
texture = Texture2D(id="checker", image=image)
```

### Ordered command batch

Wrap a command in an ordered batch:

```python
from gsp.protocol.commands import CommandBatch, CommandKind, ProtocolCommand

batch = CommandBatch.single(
    "session-1", 0, ProtocolCommand(CommandKind.CREATE_RESOURCE, target="positions")
)
```

This only builds a record; nothing is executed. As [protocol and backends](protocol-and-backends.md#retained-point-values) notes, local adapter operations do not establish support for a general command server.

### Validate NumPy bytes

Check untrusted `.npy` bytes against an expected shape and dtype before decoding them:

```python
from gsp.protocol.decoders import S022NpyDecoderPolicy, validate_s022_npy_decoder_payload

from io import BytesIO
import numpy as np

stream = BytesIO()
np.save(stream, np.zeros((100, 3), dtype=np.float32), allow_pickle=False)
payload = stream.getvalue()
policy = S022NpyDecoderPolicy(expected_shape=(100, 3), expected_dtype="float32")
result = validate_s022_npy_decoder_payload(payload, policy)
if result.accepted:
    header = result.header  # version, shape, dtype, data_offset, decoded_bytes
else:
    print(result.codes)
```

| Result field | Meaning |
|---|---|
| `result.accepted` | Whether the payload passed the policy |
| `result.header` | If accepted: `version`, `shape`, `dtype`, `data_offset`, `decoded_bytes` |
| `result.codes` | If rejected: the reported rejection codes |
