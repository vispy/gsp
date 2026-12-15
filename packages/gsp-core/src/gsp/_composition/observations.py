"""Private cross-check. The caller never delegates acceptance to a backend's own hash."""

from __future__ import annotations

import math
from typing import Literal, TypedDict
from numpy.typing import NDArray
from gsp.protocol.canvas_size import ResolvedCanvas

import numpy as np
from gsp.protocol import figure_composition as fc

from .evidence import ArrayRecord, REGULAR_SHA, array_record, require, sha


class _Panel(TypedDict):
    id: int
    rect: list[int]
    attachments_used: int


class _Resources(TypedDict):
    panels: list[_Panel]
    atlases: list[dict[str, int]]
    visuals_used: int


class _Draw(TypedDict):
    resources: _Resources
    serial_before: int
    serial_after: int
    status: int
    capture_status: int
    png_sha256: str


class _Attribution(TypedDict):
    font_global_bounds: dict[str, object]
    observed_rgba_sha256: str
    reconstructed_rgba_sha256: str
    packed_mask_bytes: int
    tolerance: int
    all_witness_apps_retired: bool


# Fields depend on backend, item kind, visibility and whether this is an isolated draw.
class _Ink(TypedDict, total=False):
    nonbackground_pixels: int
    scope: str


class _Row(TypedDict, total=False):
    id: str
    index: int
    ordinal: int
    visible_edges: list[int]
    visible_sha256: str
    kind: str
    outcome: str
    visible: bool
    z: float
    panel_id: int
    visual_id: int
    field_id: int
    text_id: int
    observed_frame_sha256: str
    atlas: dict[str, int | float]
    physical_size_px: float
    physical_anchor: list[float]
    submitted_position_f32: list[float]
    measurement: dict[str, float]
    horizontal: str
    vertical: str
    font_sha256: str
    full_shape: list[int]
    full_rgba8_sha256: str
    origin: str
    offsets: list[int]
    submitted_pointer_sha256: str
    upload_sha256: str
    expected_upload_sha256: str
    upload_shape: list[int]
    attachment_accepted: bool
    bytes_per_row: int
    rows_per_image: int
    field_format: str
    sampling: str
    color_role: str
    clip: str
    alpha: str
    original: ArrayRecord
    offset: list[int]
    utf8_sha256: str
    code_points: list[int]
    markup: str
    rgba: list[float]
    material_rgba8: list[int]
    ink_observation: _Ink
    string: str
    codepoints: list[int]
    font: str
    size_pt: float
    ha: str
    va: str
    ink: list[int]
    anchor: list[float]
    advance: float
    item_ink_bbox: list[int]
    item_ink_mask_b64: str
    item_ink_mask_shape: list[int]
    item_ink_mask_sha256: str
    item_ink_pixels: int
    item_ink_sha256: str
    witness_padding_px: int
    isolated_native: Proof
    padded_native: Proof
    padded_support_bounds: list[float]
    isolated_readback_sha256: list[str]
    padded_readback_sha256: list[str]


class Proof(TypedDict, total=False):
    item: _Row
    items: list[_Row]
    actual_resources: _Resources
    submissions: list[_Draw] | int
    target: dict[str, int | float]
    provider: str
    scratch_removed: bool
    teardown: str
    png_sha256: str
    containment_mode: str
    width: int
    height: int
    captures: int
    observation: str
    text_attribution: _Attribution


def _draws(proof: Proof) -> list[_Draw]:
    submissions = proof["submissions"]
    if isinstance(submissions, int):
        raise TypeError("native submission records required")
    return submissions


# The only accepted face has this exact sfnt head table. The SHA is checked
# separately. The table constants keep the independent reader renderer-free.
_HEAD = (-2090, -948, 3673, 2524)
_EM = 2048

_INTENT = "id ordinal index kind z visible outcome".split()
_IMAGE = "full_shape full_rgba8_sha256 origin offsets".split()
_TEXT = (
    "utf8_sha256 code_points font_sha256 size_pt anchor_fraction horizontal vertical rgba".split()
)
_ATTACHMENT = "panel_id observed_frame_sha256".split()
_SAMPLER = """aligned_upload_bytes alpha attachment_accepted bytes_per_row clip color_role
    expected_upload_sha256 field_format field_id rows_per_image sampling submitted_pointer_sha256
    upload_sha256 upload_shape visible_edges visible_sha256 visual_id""".split()
_GLYPHS = """atlas ink_observation markup material_rgba8 material_rgba8_sha256 measurement
    physical_anchor physical_size_px position_error_px retained_center_sha256 submitted_position_f32 text_id""".split()
_MASK = """isolated_native isolated_readback_sha256 item_ink_bbox item_ink_mask_b64 item_ink_mask_sha256
    item_ink_mask_shape item_ink_pixels item_ink_sha256 padded_native padded_readback_sha256
    padded_support_bounds witness_padding_px""".split()


def _positive_id(value: object) -> bool:
    return type(value) is int and 0 < value < 2**64


def verify_resources(proof: Proof, *, isolated: bool = False) -> None:
    """Match this frame's owned paints to its actual panels and allocation observations."""
    rows = [proof["item"]] if isolated else proof["items"]
    live = []
    identities: set[int] = set()
    for row in rows:
        kind, state = row["kind"], row["outcome"]
        require(kind in ("text", "image") and type(row["visible"]) is bool, "invalid item kind")
        image = kind == "image"
        fields = _INTENT + (_IMAGE if image else _TEXT)
        if not row["visible"]:
            require(state == "hidden", "hidden item submitted")
        elif state == "empty-clip":
            require(image, "clipped text not admitted")
            fields += ["aligned_upload_bytes"]
        else:
            require(
                state == "painted" and row["observed_frame_sha256"] == proof["png_sha256"],
                "missing paint",
            )
            live.append(row)
            fields += _ATTACHMENT + (_SAMPLER if image else _GLYPHS)
            if not image and not isolated:
                fields += _MASK
            ids = [row["panel_id"]]
            if image:
                ids.extend([row["visual_id"], row["field_id"]])
            else:
                ids.append(row["text_id"])
                require(_positive_id(row["atlas"]["field_id"]), "invalid atlas identity")
            for identifier in ids:
                require(
                    _positive_id(identifier) and identifier not in identities,
                    "invalid native identity",
                )
                identities.add(identifier)
        require(set(row) == set(fields), "unexpected item evidence")
    receipts = proof["actual_resources"]
    panels = receipts["panels"]
    submissions = _draws(proof)
    require(
        len(live) > 0
        and len(panels) == 1 + len(live)
        and all(s["resources"] == receipts for s in submissions[-2:]),
        "missing observed panels",
    )
    target = proof["target"]
    background = panels[0]["id"]
    require(
        _positive_id(background) and background not in identities, "invalid background identity"
    )
    atlases = []
    total = 0
    for panel, item in zip(panels, [None, *live], strict=True):
        text = item is not None and item["kind"] == "text"
        count = 2 if text else 1
        require(
            panel["rect"] == [0, 0, target["width"], target["height"]]
            and type(panel["attachments_used"]) is int
            and panel["attachments_used"] == count
            and _positive_id(panel["id"])
            and (item is None or item["panel_id"] == panel["id"]),
            "missing or unrelated native attachment",
        )
        total += count
        if text and item is not None:
            atlases.append(
                {k: item["atlas"][k] for k in ("width", "height", "glyph_count", "generation")}
            )
    require(
        receipts["atlases"] == atlases and receipts["visuals_used"] == total, "unrelated resources"
    )


def _support(item: _Row, font: dict[str, object]) -> list[float]:
    box = [v / _EM for v in _HEAD]
    require(
        font == dict(bbox_em=box, bbox_units=list(_HEAD), units_per_em=_EM)
        and item["font_sha256"] == REGULAR_SHA,
        "unbound glyph bounds",
    )
    size = item["physical_size_px"]
    x, y = item["physical_anchor"]
    advance = item["measurement"]["width_px"]
    em = item["atlas"]["em_px"]
    radius = item["atlas"]["distance_range_px"]
    require(
        all(type(v) in (float, int) and math.isfinite(v) for v in (x, y, size, advance, em, radius))
        and 0 < size <= 256
        and advance > 0
        and em > 0
        and radius >= 0,
        "invalid glyph support inputs",
    )
    left = {"left": 0, "center": 0.5, "right": 1}[item["horizontal"]]
    margin = size * radius / em + 2
    bounds = [
        x - left * advance + size * box[0] - margin,
        y - size * box[3] - margin,
        x + (1 - left) * advance + size * box[2] + margin,
        y - size * box[1] + margin,
    ]
    require(
        all(math.isfinite(v) for v in bounds) and bounds[0] < bounds[2] and bounds[1] < bounds[3],
        "nonfinite or collapsed support",
    )
    return bounds


def _realized_image(item: fc.FigureImageV1, row: _Row, native: bool) -> None:
    raw = item.rgba8
    if native:
        h, w = raw.shape[:2]
        require(
            row["full_shape"] == list(raw.shape)
            and row["full_rgba8_sha256"] == sha(raw)
            and row["origin"] == item.origin.value
            and row["offsets"] == [item.x_px, item.y_px],
            "native image intent",
        )
        if row["outcome"] != "painted":
            return
        submit = raw if item.origin.value == "upper" else np.ascontiguousarray(raw[::-1])
        require(
            row["submitted_pointer_sha256"]
            == row["upload_sha256"]
            == row["expected_upload_sha256"]
            == sha(submit)
            and row["upload_shape"] == list(submit.shape),
            "wrong submitted image",
        )
        require(
            row["attachment_accepted"] is True
            and row["field_id"]
            and row["visual_id"]
            and row["bytes_per_row"] == w * 4
            and row["rows_per_image"] == h
            and row["field_format"] == "RGBA8_UNORM"
            and row["sampling"] == "nearest"
            and row["color_role"] == "sRGB"
            and row["clip"] == "panel"
            and row["alpha"] == "straight; no second opacity",
            "native sampling evidence",
        )
    else:
        require(
            row["original"] == array_record(raw)
            and row["origin"] == item.origin.value
            and row["offset"] == [item.x_px, item.y_px],
            "reference image intent",
        )


def _realized_text(item: fc.FigureTextV1, row: _Row, native: bool, target: ResolvedCanvas) -> None:
    w, h = target.framebuffer_width, target.framebuffer_height
    u, v = item.anchor
    x, y = u * w, (1 - v) * h
    utf8 = sha(item.text.encode())
    codepoints = list(map(ord, item.text))
    face = REGULAR_SHA
    if native:
        require(
            row["utf8_sha256"] == utf8
            and row["code_points"] == codepoints
            and row["font_sha256"] == face
            and row["horizontal"] == item.horizontal.value
            and row["vertical"] == item.vertical.value
            and row["markup"] == "plain"
            and row["rgba"] == list(item.rgba),
            "native text intent",
        )
        metrics = row["measurement"]
        require(
            metrics["width_px"] > 0
            and all(math.isfinite(z) for z in metrics.values())
            and row["atlas"]["missing_glyph_count"] == 0
            and row["text_id"],
            "unproved text metrics",
        )
        if item.vertical is fc.Vertical.CENTER:
            y += (metrics["box_ascent_px"] - metrics["box_descent_px"]) / 2
        require(
            max(
                abs(x - row["physical_anchor"][0]),
                abs(y - row["physical_anchor"][1]),
                abs(row["physical_size_px"] - item.size_pt * target.output_dpi / 72),
            )
            <= 1 / 64,
            "native anchor or size drift",
        )
        require(
            row["ink_observation"]["nonbackground_pixels"] > 0,
            "native text without observed ink",
        )
    else:
        require(
            row["string"] == utf8
            and row["codepoints"] == codepoints
            and row["font"] == face
            and row["size_pt"] == item.size_pt
            and row["ha"] == item.horizontal.value
            and row["va"] == item.vertical.value
            and row["rgba"] == list(item.rgba),
            "reference text intent",
        )
        left, t, r, b = row["ink"]
        require(0 <= left < r <= w and 0 <= t < b <= h, "reference ink evidence")
        require(
            row["advance"] > 0
            and max(abs(x - row["anchor"][0]), abs(y - row["anchor"][1])) <= 1 / 64,
            "reference position",
        )


def verify(
    c: fc.FigureCompositionV1,
    target: ResolvedCanvas,
    role: Literal["reference", "native"],
    png: bytes,
    proof: Proof,
    pixels: NDArray[np.uint8],
) -> None:
    native = role == "native"
    w, h = target.framebuffer_width, target.framebuffer_height
    if native:
        require(
            proof["provider"] == "datoviz.native.private.figure_composition.v1"
            and proof["scratch_removed"] is True
            and proof["teardown"]
            and proof["png_sha256"] == sha(png),
            "native ownership",
        )
        require(
            proof["target"]
            == dict(width=w, height=h, output_dpi=target.output_dpi, device_scale=1),
            "native measured target",
        )
        verify_resources(proof)
        draws = _draws(proof)
        require(2 <= len(draws) <= 4, "native submissions")
        a, b = draws[-2:]
        require(
            a["serial_after"] == b["serial_before"]
            and a["resources"] == b["resources"]
            and a["png_sha256"] == b["png_sha256"] == sha(png),
            "native equal adjacent draws",
        )
        require(
            all(
                d["status"] == 0
                and d["capture_status"] == 0
                and d["serial_after"] == d["serial_before"] + 1
                for d in draws
            ),
            "native readbacks",
        )
    else:
        require(
            proof["width"] == w
            and proof["height"] == h
            and isinstance(proof["submissions"], int)
            and 2 <= proof["submissions"] == proof["captures"] <= 4
            and proof["observation"],
            "reference measured target and captures",
        )
    for item, row in zip(fc._paint_order(c.program), proof["items"], strict=True):
        assert isinstance(item, (fc.FigureImageV1, fc.FigureTextV1))
        if native:
            require(
                row["visible"] is item.visible and row["z"] == item.z,
                "native visibility or z order",
            )
        if not item.visible:
            continue
        if isinstance(item, fc.FigureImageV1):
            _realized_image(item, row, native)
        else:
            _realized_text(item, row, native, target)

    if type(c.program.items[0]) is fc.FigureTextV1:
        _attributed_ink(c, target, pixels, proof, native)


def _attributed_ink(
    c: fc.FigureCompositionV1,
    target: ResolvedCanvas,
    pixels: NDArray[np.uint8],
    proof: Proof,
    native: bool,
) -> None:
    import base64

    w, h = target.framebuffer_width, target.framebuffer_height
    background = np.array(
        [round(x * 255) if native else int(x * 255 + 0.5) for x in c.program.background_rgba],
        dtype=np.uint8,
    )
    explained = np.zeros((h, w), dtype=bool)
    packed_size = 0
    for row in proof["items"]:
        if row["outcome"] == "hidden":
            continue
        box = row["item_ink_bbox"]
        require(type(box) is list and all(type(x) is int for x in box), "invalid ink box")
        left, top, right, bottom = box
        require(0 <= left < right <= w and 0 <= top < bottom <= h, "uncontained ink")
        width, height = right - left, bottom - top
        size = width * height
        text = row["item_ink_mask_b64"]
        require(type(text) is str and len(text) == 4 * ((size + 23) // 24), "ink mask length")
        packed_size += (size + 7) // 8
        packed = base64.b64decode(text, validate=True)
        require(
            len(packed) == (size + 7) // 8
            and base64.b64encode(packed).decode() == text
            and row["item_ink_mask_shape"] == [height, width]
            and sha(packed) == row["item_ink_mask_sha256"],
            "ink mask identity",
        )
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")
        require(not bits[size:].any(), "noncanonical padding")
        mask = bits[:size].reshape(height, width).view(bool)
        count = int(mask.sum())
        require(
            mask[0].any()
            and mask[-1].any()
            and mask[:, 0].any()
            and mask[:, -1].any()
            and type(row["item_ink_pixels"]) is int
            and count == row["item_ink_pixels"],
            "ink bounds and count",
        )
        region = explained[top:bottom, left:right]
        require(not np.any(region & mask), "ambiguous overlapping ink")
        region |= mask
        observed = pixels[top:bottom, left:right][mask]
        require(
            sha(observed) == row["item_ink_sha256"]
            and np.all(np.any(observed != background, axis=1)),
            "ink attribution",
        )
        if native:
            require(row["ink_observation"]["nonbackground_pixels"] == count, "unattributed ink")
            pad = row["witness_padding_px"]
            require(type(pad) is int and (pad == 0 or pad >= 16), "missing witness padding")
            font = proof["text_attribution"]["font_global_bounds"]
            solo = _support(row["isolated_native"]["item"], font)
            expanded = _support(row["padded_native"]["item"], font)
            mode = (
                "expanded-target native support guard"
                if pad
                else "original-target complete-support margin"
            )
            require(
                row["padded_native"]["containment_mode"] == mode
                and row["padded_support_bounds"] == expanded
                and 2 <= expanded[0] < expanded[2] <= w + 2 * pad - 2
                and 2 <= expanded[1] < expanded[3] <= h + 2 * pad - 2
                and all(
                    abs(old + pad - new) <= 1 / 64 for old, new in zip(solo, expanded, strict=True)
                ),
                "wrong full glyph support or insufficient margin",
            )
            if not pad:
                require(
                    row["isolated_readback_sha256"][-1] == row["padded_readback_sha256"][-1],
                    "incomplete same-target containment proof",
                )
            for isolated, delta in ((True, 0), (False, pad)):
                witness = row["isolated_native"] if isolated else row["padded_native"]
                require(
                    witness["teardown"]
                    and witness["scratch_removed"] is True
                    and witness["target"]
                    == dict(
                        width=w + 2 * delta,
                        height=h + 2 * delta,
                        output_dpi=target.output_dpi,
                        device_scale=1,
                    ),
                    "isolated lifetime and target",
                )
                verify_resources(witness, isolated=True)
                actual = witness["item"]
                require(
                    all(
                        actual[k] == row[k]
                        for k in (
                            "id",
                            "measurement",
                            "physical_size_px",
                            "code_points",
                            "font_sha256",
                            "material_rgba8",
                            "horizontal",
                            "vertical",
                        )
                    )
                    and all(
                        abs(actual[k][axis] - row[k][axis] - delta) <= 1 / 64
                        for axis in (0, 1)
                        for k in ("physical_anchor", "submitted_position_f32")
                    ),
                    "unrelated isolated label",
                )
                draws = _draws(witness)
                require(
                    2 <= len(draws) <= 4
                    and draws[-2]["resources"] == draws[-1]["resources"]
                    and draws[-2]["serial_after"] == draws[-1]["serial_before"]
                    and all(
                        d["serial_after"] == d["serial_before"] + 1
                        and d["capture_status"] == d["status"] == 0
                        for d in draws
                    ),
                    "invalid isolated submission",
                )
                readings = (
                    row["isolated_readback_sha256"] if isolated else row["padded_readback_sha256"]
                )
                require(
                    type(readings) is list
                    and 2 <= len(readings) <= 4
                    and readings == [d["png_sha256"] for d in draws]
                    and readings[-2] == readings[-1] == witness["png_sha256"]
                    and all(
                        type(d) is str and len(d) == 64 and bytes.fromhex(d).hex() == d
                        for d in readings
                    ),
                    "missing isolated ink proof",
                )
        else:
            require(row["ink"] == box, "incorrect reference ink box")
    require(
        np.array_equal(explained, np.any(pixels != background, axis=2)), "unexplained frame pixels"
    )

    if native:
        facts = proof["text_attribution"]
        require(
            facts["observed_rgba_sha256"] == facts["reconstructed_rgba_sha256"] == sha(pixels)
            and facts["packed_mask_bytes"] == packed_size
            and facts["tolerance"] == 0
            and facts["all_witness_apps_retired"] is True,
            "incomplete native attribution",
        )
