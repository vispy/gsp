# Inspect a scene, then render it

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
  <figure><img src="../assets/signal.png" alt="Blue sinusoid rendered with Datoviz"><figcaption>Datoviz · PNG</figcaption></figure>
  <figure><img src="../assets/signal.svg" alt="The same signal exported through Matplotlib"><figcaption>Matplotlib · SVG</figcaption></figure>
</div>

The PNG and SVG come from the same scene. Their renderers can differ in appearance
and supported features. Sessions advertise capabilities so a producer can check
requirements before asking for an operation. A capability check does not promise
identical pixels across backends.

For an interactive native window, use `fig.show()` in a desktop Python process.
The [backend guide](protocol-and-backends.md) explains session ownership, capability
checks, queries and current limitations.

## Practical examples

These examples are illustrative. Ids must satisfy `validate_id`, which is defined in `gsp/protocol/ids.py`.

### Buffer and attribute view

Describe a buffer and an attribute view into it:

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

Passing `byte_length=0` together with that `data` raises `ValueError("data byte length does not match byte_length")` at construction. The error never reaches a session.

### Ordered command batch

Wrap a command in an ordered batch:

```python
from gsp.protocol.commands import CommandBatch, CommandKind, ProtocolCommand

batch = CommandBatch.single(
    "session-1", 0, ProtocolCommand(CommandKind.CREATE_RESOURCE, target="positions")
)
```

This is a record, not an execution. As [protocol and backends](protocol-and-backends.md#retained-point-values) notes, local adapter operations do not establish support for a general command server.

### Validate NumPy bytes

Validate untrusted `.npy` bytes before decoding them:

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

### Describing data as resources

Resource records check themselves when they are created and
raise `ValueError` or `TypeError` if they are invalid:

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

Attaching `data` as a `memoryview` is an in-process fast path. Debug JSON and
remote transports use their own encoding. See [Concepts](concepts.md#views-resources-and-visuals)
for a summary of each field, and [Resources](specification/resources.md) for
the normative rules.
