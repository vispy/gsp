"""Pinned 64-bit and wasm32 record layouts of the capability probes (CPU only).

The wasm32 records are derived from the installed binding: every pointer becomes a 4-byte
integer and ctypes lays the fields out again. This is independent of the pinned table. The
behaviour probes then run on the host library, where the host records are still the right ones.
"""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from gsp.protocol import AXES3D_GUIDE_CAPABILITY, DATA_BOX3D_CAPABILITY
from gsp_datoviz import (
    _axes2,
    _axes3d,
    _axis_scales,
    _font_roles,
    _native_abi,
    _polar_guides,
    _text_batches,
    _text_markup,
    _xform,
)

_POINTERS = (ctypes._Pointer, ctypes._CFuncPtr, ctypes.c_void_p, ctypes.c_char_p)


def _wasm32_type(ctype: Any) -> Any:
    if issubclass(ctype, _POINTERS):
        return ctypes.c_uint32
    if issubclass(ctype, ctypes.Array):
        return _wasm32_type(ctype._type_) * ctype._length_
    if issubclass(ctype, ctypes.Structure):
        # Older bindings spell out the host padding; ctypes computes the wasm32 one.
        fields = [
            (name, _wasm32_type(field))
            for name, field in ctype._fields_
            if not name.startswith("_ctypes_padding_")
        ]
        return type(ctype.__name__, (ctypes.Structure,), {"_fields_": fields})
    return ctype


class _Wasm32Records:
    """The installed runtime, with the records it would have on wasm32."""

    def __init__(self, runtime: Any, **records: Any) -> None:
        self._runtime = runtime
        self._records = records

    def __getattr__(self, name: str) -> Any:
        if name in self._records:
            return self._records[name]
        value = getattr(self._runtime, name)
        if isinstance(value, type) and issubclass(value, ctypes.Structure):
            value = self._records[name] = _wasm32_type(value)
        return value


@pytest.fixture
def datoviz() -> Any:
    runtime = pytest.importorskip("datoviz")
    if not hasattr(runtime, "dvz_text_markup_check") or not hasattr(runtime, "dvz_axes3d_style"):
        pytest.skip("installed Datoviz predates the probed records")
    return runtime


@pytest.fixture
def wasm32(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_abi, "native_abi", lambda: "wasm32")
    monkeypatch.setattr(_text_markup, "native_abi", lambda: "wasm32")


@pytest.mark.parametrize(
    ("platform", "pointer_size", "expected"),
    [
        ("linux", 8, "64-bit"),
        ("win32", 8, "64-bit"),
        ("emscripten", 4, "wasm32"),
        ("emscripten", 8, None),
        ("linux", 4, None),
        ("wasi", 4, None),
    ],
)
def test_only_emscripten_selects_the_wasm32_pins(monkeypatch, platform, pointer_size, expected):
    monkeypatch.setattr(sys, "platform", platform)
    fake = SimpleNamespace(sizeof=lambda _: pointer_size, c_void_p=ctypes.c_void_p)
    monkeypatch.setattr(_native_abi, "ctypes", fake)
    assert _native_abi.native_abi() == expected
    assert _native_abi.record_size("DvzAxisTicks", 32) == (20 if expected == "wasm32" else 32)
    assert _native_abi.record_size("DvzAxes3DStyle", 136) == 136


def test_unknown_target_is_refused_by_name(monkeypatch, datoviz):
    monkeypatch.setattr(_text_markup, "native_abi", lambda: None)
    diagnostics = _text_markup.datoviz_text_markup_diagnostics(datoviz)
    assert len(diagnostics) == 1
    assert diagnostics[0].startswith("datoviz_text_markup_abi_unpinned_target")


@pytest.mark.parametrize("name", sorted(_native_abi.WASM32_RECORDS))
def test_wasm32_table_matches_the_derived_layout(datoviz, name):
    record = _wasm32_type(getattr(datoviz, name))
    size, alignment, offsets = _native_abi.WASM32_RECORDS[name]
    assert (ctypes.sizeof(record), ctypes.alignment(record)) == (size, alignment)
    assert {field: getattr(record, field).offset for field, _ in record._fields_} == offsets


def test_every_other_pinned_record_has_the_same_wasm32_layout(datoviz):
    names = {
        *_axes3d.DATA_BOX3D_RECORDS,
        *_axes3d.AXES3D_RECORDS,
        *(name for name, _ in _axes2.NATIVE_AXES2_RECORD_SIZES),
        *(name for name, _, _ in _axes2.NATIVE_AXES2_QUALIFICATION_LAYOUT),
        *(name for name, _ in _polar_guides.NATIVE_POLAR_GUIDE_RECORD_SIZES),
        *(name for name, _, _ in _text_markup.NATIVE_TEXT_MARKUP_RECORDS),
        *(name for name, _ in _xform.NATIVE_XFORM_RECORD_SIZES),
        "DvzAxisScaleDesc",
        "DvzAxisStyle",
        "DvzTextExtent",
        "DvzTextItem",
        "DvzStockMarkerDescV1",
        "DvzStockMarkerStyleV1",
        "DvzStockMarkerF64SpanV1",
        "DvzStockMarkerU32SpanV1",
        "DvzStockMarkerRGBA8SpanV1",
    } - set(_native_abi.WASM32_RECORDS)
    for name in sorted(names):
        native = getattr(datoviz, name)
        derived = _wasm32_type(native)
        assert ctypes.sizeof(derived) == ctypes.sizeof(native), name
        assert ctypes.alignment(derived) == ctypes.alignment(native), name
        for field, _ in derived._fields_:
            assert getattr(derived, field).offset == getattr(native, field).offset, name


def test_wasm32_records_pass_the_layout_probes(datoviz, wasm32, monkeypatch):
    dvz = _Wasm32Records(datoviz)
    assert _axes3d.datoviz_axes3d_diagnostics(dvz) == ()
    assert {DATA_BOX3D_CAPABILITY, AXES3D_GUIDE_CAPABILITY} <= set(
        _axes3d.datoviz_axes3d_capabilities(dvz)
    )
    assert _font_roles.font_api_ready(dvz)
    assert _axis_scales.axis_scale_ready(dvz)
    assert _text_batches.native_text_batches_ready(dvz)
    # The host check function names the host record in its signature: substitute the derived one.
    record = _wasm32_type(datoviz.DvzTextMarkupCheck)
    check = SimpleNamespace(argtypes=[None, None, ctypes.POINTER(record)])
    markup = _Wasm32Records(datoviz, DvzTextMarkupCheck=record, dvz_text_markup_check=check)
    assert _text_markup._record_diagnostics(markup) == []
    monkeypatch.setattr(_xform, "datoviz_xform_diagnostics", lambda dvz: ())
    monkeypatch.setattr(_polar_guides, "_behaviour_gaps", lambda dvz: ["behaviour probed"])
    assert _polar_guides.datoviz_polar_guide_diagnostics(dvz) == ("behaviour probed",)


def test_host_records_are_refused_on_wasm32(datoviz, wasm32, monkeypatch):
    assert "DvzAxisTicks struct_size 32 != 20" in _axes3d.datoviz_axes3d_diagnostics(datoviz)
    assert not _font_roles.font_api_ready(datoviz)
    assert _text_markup.datoviz_text_markup_diagnostics(datoviz) == (
        "datoviz_text_markup_record_size:DvzTextStyle=48!=40",
    )
    monkeypatch.setattr(_xform, "datoviz_xform_diagnostics", lambda dvz: ())
    assert "datoviz_polar_guide_record_size:DvzAxisTicks=32!=20" in _polar_guides._probe(datoviz)


def test_wasm32_records_are_refused_on_64_bit_hosts(datoviz):
    dvz = _Wasm32Records(datoviz)
    assert _axes3d.datoviz_axes3d_diagnostics(dvz) == ("DvzAxisTicks struct_size 20 != 32",)
    assert "datoviz_text_markup_record_size:DvzTextStyle=40!=48" in (
        _text_markup.datoviz_text_markup_diagnostics(dvz)
    )


def test_right_size_with_moved_pointers_is_refused_on_wasm32(datoviz, wasm32, monkeypatch):
    fields = [(n, ctypes.c_uint32) for n in ("struct_size", "flags", "count", "labels", "values")]
    swapped = type("DvzAxisTicks", (ctypes.Structure,), {"_fields_": fields})
    dvz = _Wasm32Records(datoviz, DvzAxisTicks=swapped)
    expected = ("DvzAxisTicks.values offset 16 != 12", "DvzAxisTicks.labels offset 12 != 16")
    assert _axes3d.datoviz_axes3d_diagnostics(dvz) == expected
    monkeypatch.setattr(_xform, "datoviz_xform_diagnostics", lambda dvz: ())
    assert _polar_guides.datoviz_polar_guide_diagnostics(dvz) == tuple(
        f"datoviz_polar_guide_record_layout:{gap}" for gap in expected
    )


def test_behaviour_probes_still_gate_mathtext_on_wasm32(datoviz, wasm32, monkeypatch):
    monkeypatch.setattr(_text_markup, "_record_diagnostics", lambda dvz: [])
    assert _text_markup.datoviz_text_markup_diagnostics(datoviz) == ()
    small = _Wasm32Records(
        datoviz, dvz_text_style=lambda: SimpleNamespace(struct_size=32, markup=0, reserved0=0)
    )
    assert _text_markup.datoviz_text_markup_diagnostics(small) == (
        "datoviz_text_markup_style_size:32<40",
    )
    monkeypatch.setattr(_text_markup, "native_markup_check", lambda dvz, text: None)
    (refused,) = _text_markup.datoviz_text_markup_diagnostics(datoviz)
    assert refused.startswith("datoviz_text_markup_check_accepted_or_misnamed")
