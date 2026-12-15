"""Private installed native candidate consumer; no registration or session ownership.

Readiness allocates no native resources, calls no native functions and imports no raster
renderer. Python validation/hash buffers are permitted. Calls require the owner's GPU lease.
"""

from __future__ import annotations
import ctypes as C
import base64
import math
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
import importlib
from importlib import metadata
import re
import zlib
from types import MappingProxyType, ModuleType
from pathlib import Path
import struct
import sys
import tempfile
import threading
import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, NoReturn
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable

    from gsp.protocol.canvas_size import ResolvedCanvas
    from gsp.protocol.figure_composition import (
        FigureCompositionV1,
        FigureImageV1,
        FigureLineV1,
        FigurePanelV1,
        FigureTextV1,
    )

PROVIDER = "datoviz.native.private.figure_composition.v1"
_QUARANTINE: list[object] = []
_LOCK = threading.Lock()
_FRAME_LOCK = threading.Lock()
# ctypes does not export its foreign-function pointer base; it is the runtime ABI boundary.
_CFUNC_PTR: type[Any] = getattr(C, "_CFuncPtr")
_SCRATCH_QUARANTINE: list[object] = []
# Mixed programs deliberately remain closed pending the independent combined paint gate.
_MIXED_READY = False


@dataclass(frozen=True)
class NativeDiagnostic:
    code: str
    item_id: str | None
    stage: str
    message: str


class NativeRefusal(RuntimeError):
    def __init__(self, diagnostic: NativeDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(f"{diagnostic.stage}: {diagnostic.code}: {diagnostic.message}")


def _refuse(code: str, message: str, item: str | None = None, stage: str = "admission") -> NoReturn:
    raise NativeRefusal(NativeDiagnostic(code, item, stage, message))


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_hash(path: Path) -> str:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    after = path.stat()
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    ):
        _refuse("asset.changed", "file changed while hashing", stage="readiness")
    return digest.hexdigest()


def _pins() -> dict[str, Any]:
    return _installed_assets().evidence()


def _code_identity(module: ModuleType) -> None:
    # Reject stale imported functions after an on-disk overlay rebind, as well as replaced hooks.
    if module.__file__ is None:
        _refuse("core.code_identity", "unlocated " + module.__name__, stage="readiness")
    source = Path(module.__file__)
    compiled = compile(
        source.read_bytes(), str(source), "exec", dont_inherit=True, optimize=sys.flags.optimize
    )

    def verify(code: types.CodeType, namespace: Mapping[str, object]) -> None:
        for child in code.co_consts:
            if not isinstance(child, types.CodeType) or child.co_name.startswith("<"):
                continue
            actual = namespace.get(child.co_name)
            if isinstance(actual, type):
                verify(child, vars(actual))
                continue
            if isinstance(actual, (staticmethod, classmethod)):
                actual = actual.__func__
            if isinstance(actual, property):
                actual = actual.fget
            if not isinstance(actual, types.FunctionType) or actual.__code__ != child:
                _refuse(
                    "core.code_identity",
                    "stale or replaced " + module.__name__ + "." + child.co_name,
                    stage="readiness",
                )

    verify(compiled, vars(module))


def _core() -> tuple[ModuleType, ModuleType]:
    core = importlib.import_module("gsp.protocol.figure_composition")
    canvas = importlib.import_module("gsp.protocol.canvas_size")
    proof = _record("gsp-core")
    for module in [core, canvas]:
        proof.module(module)
        _code_identity(module)
    proof.verify()
    return core, canvas


# Typed native ABI contract, independent of installation path and wheel byte identity.
# Port provenance: private native ink source SHA256 0a6c33d91ba5e1240eaa63ec518955dc636fe6129d2e373dcf63f3b0fddeccaa.
_ABI_SIGNATURES = (
    ("dvz_scene", (), "datoviz._ctypes.LP_DvzScene"),
    ("dvz_scene_destroy", ("datoviz._ctypes.LP_DvzScene",), None),
    (
        "dvz_figure",
        ("datoviz._ctypes.LP_DvzScene", "ctypes.c_uint", "ctypes.c_uint", "ctypes.c_uint"),
        "datoviz._ctypes.LP_DvzFigure",
    ),
    (
        "dvz_figure_set_color_pipeline",
        ("datoviz._ctypes.LP_DvzFigure", "ctypes.c_int"),
        "ctypes.c_int",
    ),
    ("dvz_panel_full", ("datoviz._ctypes.LP_DvzFigure",), "datoviz._ctypes.LP_DvzPanel"),
    ("dvz_panel_clear_background", ("datoviz._ctypes.LP_DvzPanel",), "ctypes.c_int"),
    (
        "dvz_panel_set_background_color",
        ("datoviz._ctypes.LP_DvzPanel", "datoviz._ctypes.DvzColor"),
        "ctypes.c_int",
    ),
    ("dvz_panel_set_paint_order", ("datoviz._ctypes.LP_DvzPanel", "ctypes.c_int"), "ctypes.c_int"),
    ("dvz_panel_id", ("datoviz._ctypes.LP_DvzPanel",), "ctypes.c_ulong"),
    (
        "dvz_panel_inner_rect_px",
        ("datoviz._ctypes.LP_DvzPanel", "datoviz._ctypes.LP_DvzRect"),
        "ctypes.c_bool",
    ),
    ("dvz_panel_visual_slots_remaining", ("datoviz._ctypes.LP_DvzPanel",), "ctypes.c_uint"),
    ("dvz_scene_visual_slots_remaining", ("datoviz._ctypes.LP_DvzScene",), "ctypes.c_uint"),
    ("dvz_app", ("datoviz._ctypes.LP_DvzScene",), "datoviz._ctypes.LP_DvzApp"),
    ("dvz_app_destroy", ("datoviz._ctypes.LP_DvzApp",), None),
    (
        "dvz_view_offscreen",
        (
            "datoviz._ctypes.LP_DvzApp",
            "datoviz._ctypes.LP_DvzFigure",
            "ctypes.c_uint",
            "ctypes.c_uint",
        ),
        "datoviz._ctypes.LP_DvzView",
    ),
    ("dvz_view_render_once", ("datoviz._ctypes.LP_DvzView",), "ctypes.c_int"),
    ("dvz_view_render_serial", ("datoviz._ctypes.LP_DvzView",), "ctypes.c_ulong"),
    ("dvz_view_capture_png", ("datoviz._ctypes.LP_DvzView", "ctypes.c_char_p"), "ctypes.c_int"),
    (
        "dvz_view_capabilities",
        ("datoviz._ctypes.LP_DvzView", "datoviz._ctypes.LP_DvzCapabilitySnapshot"),
        "ctypes.c_bool",
    ),
    (
        "dvz_view_resolved_size",
        ("datoviz._ctypes.LP_DvzView",),
        "datoviz._ctypes.DvzResolvedViewSize",
    ),
    ("dvz_view_render_scale", ("datoviz._ctypes.LP_DvzView",), "ctypes.c_float"),
    ("dvz_image", ("datoviz._ctypes.LP_DvzScene", "ctypes.c_uint"), "datoviz._ctypes.LP_DvzVisual"),
    (
        "dvz_visual_set_depth_test",
        ("datoviz._ctypes.LP_DvzVisual", "ctypes.c_bool"),
        "ctypes.c_int",
    ),
    ("dvz_visual_set_alpha_mode", ("datoviz._ctypes.LP_DvzVisual", "ctypes.c_int"), "ctypes.c_int"),
    (
        "dvz_visual_set_data",
        ("datoviz._ctypes.LP_DvzVisual", "ctypes.c_char_p", "ctypes.c_void_p", "ctypes.c_uint"),
        "ctypes.c_int",
    ),
    (
        "dvz_visual_set_field",
        ("datoviz._ctypes.LP_DvzVisual", "ctypes.c_char_p", "datoviz._ctypes.LP_DvzSampledField"),
        "ctypes.c_int",
    ),
    (
        "dvz_visual_set_field_sampling",
        (
            "datoviz._ctypes.LP_DvzVisual",
            "ctypes.c_char_p",
            "datoviz._ctypes.LP_DvzFieldSamplingDesc",
        ),
        "ctypes.c_int",
    ),
    (
        "dvz_panel_add_visual",
        (
            "datoviz._ctypes.LP_DvzPanel",
            "datoviz._ctypes.LP_DvzVisual",
            "datoviz._ctypes.LP_DvzVisualAttachDesc",
        ),
        "ctypes.c_int",
    ),
    ("dvz_sampled_field_desc", (), "datoviz._ctypes.DvzSampledFieldDesc"),
    (
        "dvz_sampled_field",
        ("datoviz._ctypes.LP_DvzScene", "datoviz._ctypes.LP_DvzSampledFieldDesc"),
        "datoviz._ctypes.LP_DvzSampledField",
    ),
    ("dvz_sampled_field_id", ("datoviz._ctypes.LP_DvzSampledField",), "ctypes.c_ulong"),
    ("dvz_field_data_view", (), "datoviz._ctypes.DvzFieldDataView"),
    (
        "dvz_sampled_field_set_data",
        ("datoviz._ctypes.LP_DvzSampledField", "datoviz._ctypes.LP_DvzFieldDataView"),
        "ctypes.c_int",
    ),
    ("dvz_field_sampling_desc", (), "datoviz._ctypes.DvzFieldSamplingDesc"),
    ("dvz_visual_attach_desc", (), "datoviz._ctypes.DvzVisualAttachDesc"),
    ("dvz_visual_id", ("datoviz._ctypes.LP_DvzVisual",), "ctypes.c_ulong"),
    (
        "dvz_font",
        ("datoviz._ctypes.LP_DvzScene", "datoviz._ctypes.LP_DvzFontDesc"),
        "datoviz._ctypes.LP_DvzFont",
    ),
    ("dvz_text_style", (), "datoviz._ctypes.DvzTextStyle"),
    (
        "dvz_text_measure_check",
        (
            "datoviz._ctypes.LP_DvzScene",
            "datoviz._ctypes.LP_DvzTextStyle",
            "ctypes.c_char_p",
            "datoviz._ctypes.LP_DvzTextExtent",
            "datoviz._ctypes.LP_DvzTextMarkupCheck",
        ),
        "ctypes.c_int",
    ),
    ("dvz_text", ("datoviz._ctypes.LP_DvzPanel", "ctypes.c_uint"), "datoviz._ctypes.LP_DvzText"),
    ("dvz_text_id", ("datoviz._ctypes.LP_DvzText",), "ctypes.c_ulong"),
    (
        "dvz_text_set_style",
        ("datoviz._ctypes.LP_DvzText", "datoviz._ctypes.LP_DvzTextStyle"),
        "ctypes.c_int",
    ),
    ("dvz_text_set_string", ("datoviz._ctypes.LP_DvzText", "ctypes.c_char_p"), "ctypes.c_int"),
    ("dvz_text_placement", (), "datoviz._ctypes.DvzTextPlacement"),
    (
        "dvz_text_set_placement",
        ("datoviz._ctypes.LP_DvzText", "datoviz._ctypes.LP_DvzTextPlacement"),
        "ctypes.c_int",
    ),
    ("dvz_text_atlas_spec", ("ctypes.c_int", "ctypes.c_float"), "datoviz._ctypes.DvzTextAtlasSpec"),
    (
        "dvz_font_atlas_ensure_string",
        ("datoviz._ctypes.LP_DvzFont", "datoviz._ctypes.LP_DvzTextAtlasSpec", "ctypes.c_char_p"),
        "ctypes.c_bool",
    ),
    (
        "dvz_font_atlas",
        ("datoviz._ctypes.LP_DvzFont", "datoviz._ctypes.LP_DvzTextAtlasSpec"),
        "datoviz._ctypes.LP_DvzTextAtlas",
    ),
    (
        "dvz_text_atlas_info",
        ("datoviz._ctypes.LP_DvzTextAtlas",),
        "datoviz._ctypes.DvzTextAtlasInfo",
    ),
    (
        "dvz_text_atlas_field",
        ("datoviz._ctypes.LP_DvzTextAtlas",),
        "datoviz._ctypes.LP_DvzSampledField",
    ),
    (
        "dvz_text_atlas_glyph",
        ("datoviz._ctypes.LP_DvzTextAtlas", "ctypes.c_uint"),
        "datoviz._ctypes.LP_DvzTextAtlasGlyph",
    ),
)
_ABI_LAYOUTS = (
    (
        "DvzCapabilitySnapshot",
        72,
        8,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("max_buffer_size", ("scalar", "L", 8), 8),
            ("max_texture_dimension_2d", ("scalar", "I", 4), 16),
            ("max_bind_groups", ("scalar", "I", 4), 20),
            ("max_vertex_buffers", ("scalar", "I", 4), 24),
            ("max_color_attachments", ("scalar", "I", 4), 28),
            ("max_color_sample_count", ("scalar", "I", 4), 32),
            ("max_depth_sample_count", ("scalar", "I", 4), 36),
            ("shader_format_wgsl", ("scalar", "?", 1), 40),
            ("shader_format_glsl", ("scalar", "?", 1), 41),
            ("render_target_format_rgba16float", ("scalar", "?", 1), 42),
            ("render_target_format_r16float", ("scalar", "?", 1), 43),
            ("supports_render_target_sampling", ("scalar", "?", 1), 44),
            ("supports_color_blending", ("scalar", "?", 1), 45),
            ("supports_readback", ("scalar", "?", 1), 46),
            ("min_texture_copy_bytes_per_row_alignment", ("scalar", "I", 4), 48),
            ("max_readback_size", ("scalar", "L", 8), 56),
            ("texture_format_r32uint", ("scalar", "?", 1), 64),
            ("texture_format_rg32uint", ("scalar", "?", 1), 65),
            ("render_target_format_r32uint", ("scalar", "?", 1), 66),
            ("render_target_format_rg32uint", ("scalar", "?", 1), 67),
            ("query_profile_u32_r32", ("scalar", "?", 1), 68),
            ("query_profile_u64_rg32", ("scalar", "?", 1), 69),
            ("query_profile_u64_2xr32", ("scalar", "?", 1), 70),
        ),
    ),
    (
        "DvzColor",
        4,
        1,
        (
            ("r", ("scalar", "B", 1), 0),
            ("g", ("scalar", "B", 1), 1),
            ("b", ("scalar", "B", 1), 2),
            ("a", ("scalar", "B", 1), 3),
        ),
    ),
    (
        "DvzFieldDataView",
        32,
        8,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("data", ("scalar", "P", 8), 8),
            ("bytes_per_row", ("scalar", "L", 8), 16),
            ("rows_per_image", ("scalar", "L", 8), 24),
        ),
    ),
    (
        "DvzFieldSamplingDesc",
        32,
        4,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("min_filter", ("scalar", "i", 4), 8),
            ("mag_filter", ("scalar", "i", 4), 12),
            ("address_u", ("scalar", "i", 4), 16),
            ("address_v", ("scalar", "i", 4), 20),
            ("address_w", ("scalar", "i", 4), 24),
            ("mipmap_mode", ("scalar", "i", 4), 28),
        ),
    ),
    (
        "DvzFontDesc",
        40,
        8,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("path", ("scalar", "z", 8), 8),
            ("family", ("scalar", "z", 8), 16),
            ("style", ("scalar", "z", 8), 24),
            ("face_index", ("scalar", "I", 4), 32),
            ("font_flags", ("scalar", "I", 4), 36),
        ),
    ),
    (
        "DvzRect",
        16,
        4,
        (
            ("x", ("scalar", "f", 4), 0),
            ("y", ("scalar", "f", 4), 4),
            ("width", ("scalar", "f", 4), 8),
            ("height", ("scalar", "f", 4), 12),
        ),
    ),
    (
        "DvzResolvedViewSize",
        160,
        8,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("requested_policy", ("scalar", "i", 4), 8),
            ("requested_width", ("scalar", "d", 8), 16),
            ("requested_height", ("scalar", "d", 8), 24),
            ("reference_dpi", ("scalar", "d", 8), 32),
            ("canvas_width_px", ("scalar", "d", 8), 40),
            ("canvas_height_px", ("scalar", "d", 8), 48),
            ("host_logical_width", ("scalar", "I", 4), 56),
            ("host_logical_height", ("scalar", "I", 4), 60),
            ("framebuffer_width", ("scalar", "I", 4), 64),
            ("framebuffer_height", ("scalar", "I", 4), 68),
            ("device_scale_x", ("scalar", "d", 8), 72),
            ("device_scale_y", ("scalar", "d", 8), 80),
            ("canvas_to_host_scale_x", ("scalar", "d", 8), 88),
            ("canvas_to_host_scale_y", ("scalar", "d", 8), 96),
            ("framebuffer_per_canvas_px_x", ("scalar", "d", 8), 104),
            ("framebuffer_per_canvas_px_y", ("scalar", "d", 8), 112),
            ("target_width_mm", ("scalar", "d", 8), 120),
            ("target_height_mm", ("scalar", "d", 8), 128),
            ("estimated_width_mm", ("scalar", "d", 8), 136),
            ("estimated_height_mm", ("scalar", "d", 8), 144),
            ("physical_metrics_source", ("scalar", "i", 4), 152),
            ("exactness", ("scalar", "i", 4), 156),
        ),
    ),
    (
        "DvzSampledFieldDesc",
        36,
        4,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("dim", ("scalar", "i", 4), 8),
            ("format", ("scalar", "i", 4), 12),
            ("semantic", ("scalar", "i", 4), 16),
            ("color_role", ("scalar", "i", 4), 20),
            ("width", ("scalar", "I", 4), 24),
            ("height", ("scalar", "I", 4), 28),
            ("depth", ("scalar", "I", 4), 32),
        ),
    ),
    (
        "DvzTextAtlasInfo",
        80,
        8,
        (
            ("spec", ("struct", "DvzTextAtlasSpec"), 0),
            ("backend", ("scalar", "i", 4), 16),
            ("encoding", ("scalar", "i", 4), 20),
            ("width", ("scalar", "I", 4), 24),
            ("height", ("scalar", "I", 4), 28),
            ("glyph_count", ("scalar", "I", 4), 32),
            ("channels", ("scalar", "I", 4), 36),
            ("em_px", ("scalar", "f", 4), 40),
            ("distance_range_px", ("scalar", "f", 4), 44),
            ("ascent", ("scalar", "f", 4), 48),
            ("descent", ("scalar", "f", 4), 52),
            ("line_gap", ("scalar", "f", 4), 56),
            ("line_height", ("scalar", "f", 4), 60),
            ("missing_glyph_count", ("scalar", "I", 4), 64),
            ("generation", ("scalar", "L", 8), 72),
        ),
    ),
    (
        "DvzTextAtlasSpec",
        16,
        4,
        (
            ("backend", ("scalar", "i", 4), 0),
            ("em_px", ("scalar", "f", 4), 4),
            ("distance_range_px", ("scalar", "f", 4), 8),
            ("flags", ("scalar", "I", 4), 12),
        ),
    ),
    (
        "DvzTextExtent",
        28,
        4,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("width_px", ("scalar", "f", 4), 8),
            ("ascent_px", ("scalar", "f", 4), 12),
            ("descent_px", ("scalar", "f", 4), 16),
            ("box_ascent_px", ("scalar", "f", 4), 20),
            ("box_descent_px", ("scalar", "f", 4), 24),
        ),
    ),
    (
        "DvzTextMarkupCheck",
        240,
        4,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("status", ("scalar", "i", 4), 8),
            ("code", ("array", 64, ("scalar", "c", 1)), 12),
            ("construct", ("array", 32, ("scalar", "c", 1)), 76),
            ("byte_offset", ("scalar", "I", 4), 108),
            ("message", ("array", 128, ("scalar", "c", 1)), 112),
        ),
    ),
    (
        "DvzTextPlacement",
        80,
        8,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("mode", ("scalar", "i", 4), 8),
            ("anchor", ("scalar", "i", 4), 12),
            ("position", ("array", 3, ("scalar", "d", 8)), 16),
            ("offset", ("array", 2, ("scalar", "f", 4)), 40),
            ("text_anchor", ("array", 2, ("scalar", "f", 4)), 48),
            ("has_text_anchor", ("scalar", "?", 1), 56),
            ("angle", ("scalar", "f", 4), 60),
            ("depth_test", ("scalar", "?", 1), 64),
            ("domain_x", ("scalar", "I", 4), 68),
            ("domain_y", ("scalar", "I", 4), 72),
        ),
    ),
    (
        "DvzTextStyle",
        48,
        8,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("font", ("pointer", "DvzFont"), 8),
            ("size_px", ("scalar", "f", 4), 16),
            ("renderer", ("scalar", "i", 4), 20),
            ("color", ("array", 4, ("scalar", "B", 1)), 24),
            ("style_flags", ("scalar", "I", 4), 28),
            ("bold", ("scalar", "?", 1), 32),
            ("italic", ("scalar", "?", 1), 33),
            ("underline", ("scalar", "?", 1), 34),
            ("markup", ("scalar", "I", 4), 36),
            ("reserved0", ("scalar", "I", 4), 40),
        ),
    ),
    (
        "DvzVisualAttachDesc",
        40,
        4,
        (
            ("struct_size", ("scalar", "I", 4), 0),
            ("flags", ("scalar", "I", 4), 4),
            ("z_layer", ("scalar", "i", 4), 8),
            ("controller_mode", ("scalar", "i", 4), 12),
            ("coord_space", ("scalar", "i", 4), 16),
            ("clip_rect", ("scalar", "i", 4), 20),
            ("viewport_rect", ("scalar", "i", 4), 24),
            ("domain_x", ("scalar", "I", 4), 28),
            ("domain_y", ("scalar", "I", 4), 32),
            ("interpolation", ("scalar", "i", 4), 36),
        ),
    ),
)
_ABI_CONSTANTS = (
    ("DVZ_ALPHA_BLENDED", 1),
    ("DVZ_COLOR_PIPELINE_LEGACY_SRGB_BLEND", 1),
    ("DVZ_COLOR_ROLE_SRGB_COLOR", 1),
    ("DVZ_CONTROLLER_FIXED", 1),
    ("DVZ_FIELD_DIM_2D", 0),
    ("DVZ_FIELD_FILTER_NEAREST", 1),
    ("DVZ_FIELD_FORMAT_RGBA8_UNORM", 22),
    ("DVZ_FIELD_SEMANTIC_COLOR", 4),
    ("DVZ_PANEL_PAINT_ORDER_SOURCE", 1),
    ("DVZ_SCENE_ANCHOR_PANEL_TOP_LEFT", 1),
    ("DVZ_TEXT_MARKUP_PLAIN", 0),
    ("DVZ_TEXT_PLACEMENT_SCREEN", 0),
    ("DVZ_TEXT_RENDERER_MSDF_ATLAS", 3),
    ("DVZ_VISUAL_CLIP_PANEL", 1),
    ("DVZ_VISUAL_COORD_VIEW", 0),
    ("DVZ_VISUAL_VIEWPORT_PANEL", 1),
)
_REGULAR_FACE_SHA256 = "3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22"


_RECORDS: dict[str, _RecordProof] = {}
_NATIVE: _Native | None = None
_ASSETS: _Assets | None = None


class _RecordProof:
    """One unique installed distribution and its checked hashed members."""

    def __init__(self, package: str) -> None:
        def canonical(name: str) -> str:
            return re.sub(r"[-_.]+", "-", name).lower()

        found = list(metadata.distributions(name=package))
        if len(found) != 1 or canonical(found[0].name) != canonical(package):
            _refuse(
                "asset.distribution", "missing or ambiguous installed " + package, stage="readiness"
            )
        self.dist = found[0]
        self.root = Path(str(self.dist.locate_file(""))).resolve()
        self.entries: dict[str, metadata.PackagePath] = {}
        self.members: dict[str, tuple[Path, str, int]] = {}
        self.metadata: dict[str, str] = {}
        for entry in self.dist.files or ():
            name = entry.as_posix()
            if name in self.entries:
                _refuse("asset.record", "duplicate RECORD member", stage="readiness")
            self.entries[name] = entry
            if entry.name in {"METADATA", "RECORD"} and entry.parent.name.endswith(".dist-info"):
                file = self._path(name)
                self.metadata[name] = _file_hash(file)
        if len(self.metadata) != 2:
            _refuse("asset.record", "installed hashed wheel metadata required", stage="readiness")
        self.name, self.version = self.dist.name, self.dist.version

    def _path(self, member: str) -> Path:
        path = self.root / member
        resolved = path.resolve()
        if resolved != path or not resolved.is_relative_to(self.root):
            _refuse("asset.origin", "escaped or symlinked installed member", stage="readiness")
        return resolved

    def member(self, member: str) -> Path:
        entry = self.entries.get(member)
        if entry is None or entry.hash is None or entry.hash.mode != "sha256" or entry.size is None:
            _refuse("asset.record", "missing/unhashed member " + member, stage="readiness")
        file = self._path(member)
        digest = _file_hash(file)
        encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=").decode("ascii")
        if encoded != entry.hash.value or file.stat().st_size != entry.size:
            _refuse("asset.changed", "RECORD mismatch " + member, stage="readiness")
        old = self.members.setdefault(member, (file, digest, entry.size))
        if old != (file, digest, entry.size):
            _refuse("asset.changed", "installed member replaced", stage="readiness")
        return file

    def module(self, module: ModuleType) -> str:
        if type(module) is not ModuleType:
            _refuse("asset.module", "exact installed module required", stage="readiness")
        namespace = vars(module)
        name, file = namespace.get("__name__"), namespace.get("__file__")
        if type(name) is not str or type(file) is not str:
            _refuse("asset.module", "uninitialized installed module", stage="readiness")
        member = name.replace(".", "/")
        member += "/__init__.py" if namespace.get("__path__") is not None else ".py"
        if Path(file) != self.member(member):
            _refuse("asset.origin", "wrong actual imported module", stage="readiness")
        return member

    def verify(self) -> None:
        for member, digest in self.metadata.items():
            if _file_hash(self._path(member)) != digest:
                _refuse("asset.metadata", "installed metadata changed", stage="readiness")
        for member, (path, digest, size) in self.members.items():
            if (
                self._path(member) != path
                or path.stat().st_size != size
                or _file_hash(path) != digest
            ):
                _refuse("asset.changed", "installed bytes changed", stage="readiness")

    def evidence(self) -> dict[str, Any]:
        return {
            "distribution": self.name,
            "version": self.version,
            "root": str(self.root),
            "metadata_sha256": dict(self.metadata),
            "members": {key: value[1] for key, value in self.members.items()},
        }


def _record(package: str) -> _RecordProof:
    proof = _RECORDS.get(package)
    if proof is None:
        proof = _RecordProof(package)
        _RECORDS[package] = proof
    proof.verify()
    return proof


class _Assets:
    def __init__(self) -> None:
        self.font = _record("matplotlib").member("matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf")
        if _file_hash(self.font) != _REGULAR_FACE_SHA256:
            _refuse("asset.font", "regular face differs from the approved face", stage="readiness")
        # Optional Pillow must be an intact installed dependency of the approved profile.
        # It is never executed: comparisons use this backend's bounded PNG decoder.
        pillow = _record("Pillow")
        for member in [
            "PIL/__init__.py",
            "PIL/Image.py",
            "PIL/ImageFile.py",
            "PIL/PngImagePlugin.py",
        ]:
            pillow.member(member)

    def verify(self) -> None:
        for package in ("matplotlib", "Pillow"):
            _RECORDS[package].verify()
        if _file_hash(self.font) != _REGULAR_FACE_SHA256:
            _refuse("asset.font", "regular face changed", stage="readiness")

    def evidence(self) -> dict[str, Any]:
        # Called immediately after _installed_assets has verified both assets.
        library = None if _NATIVE is None else _NATIVE.library
        return {
            "status": "INSTALLED_RECORD_PRIVATE_NATIVE_CANDIDATE",
            "core_commit": None,
            "font_sha256": _REGULAR_FACE_SHA256,
            "native_library_sha256": None if library is None else _file_hash(library),
            "installed_records": {name: proof.evidence() for name, proof in _RECORDS.items()},
            "native_abi": None
            if _NATIVE is None
            else {
                "contract_sha256": _hash(
                    json.dumps(
                        (_ABI_SIGNATURES, _ABI_LAYOUTS, _ABI_CONSTANTS), separators=(",", ":")
                    ).encode()
                ),
                "library_path": str(_NATIVE.library),
                "symbols": {
                    name: address for name, (_, address, _, _) in _NATIVE.originals.items()
                },
                "layout_count": len(_ABI_LAYOUTS),
                "mapped_executable_inode_checked": True,
            },
        }


def _installed_assets() -> _Assets:
    global _ASSETS
    if _ASSETS is None:
        _ASSETS = _Assets()
    _ASSETS.verify()
    return _ASSETS


def regular_path() -> Path:
    """Return the checked actual RECORD-owned regular face without importing Matplotlib."""
    return _installed_assets().font


# The owner authenticates ctypes before loading this provider. Preserve that snapshot,
# including genuine CPython scalar methods (c_char_p.__repr__ is Python on 3.13).
_CTYPE_SCALARS = tuple(
    (
        value,
        tuple(vars(value).items()),
        tuple(
            (member, member.__code__)
            for member in vars(value).values()
            if type(member) is types.FunctionType
        ),
    )
    for name, value in vars(C).items()
    if name.startswith("c_") and isinstance(value, type) and issubclass(value, C._SimpleCData)
)


def _plain_type(ctype: object) -> None:
    if not isinstance(ctype, type):
        _refuse("runtime.layout", "non-type ctypes binding", stage="readiness")
    for original, members, methods in _CTYPE_SCALARS:
        if ctype is original:
            actual = vars(ctype)
            if (
                set(actual) != {key for key, _ in members}
                or any(actual[key] is not value for key, value in members)
                or any(function.__code__ is not code for function, code in methods)
            ):
                _refuse("runtime.layout", "changed ctypes scalar", stage="readiness")
            return
    for key, value in vars(ctype).items():
        if isinstance(value, (types.FunctionType, staticmethod, classmethod, property)) or key in {
            "_check_retval_",
            "__getattribute__",
            "__init__",
        }:
            _refuse("runtime.layout", "Python hook on a native ABI type", stage="readiness")


def _ctype_shape(ctype: Any) -> tuple[object, ...]:
    _plain_type(ctype)
    if issubclass(ctype, C.Array):
        return ("array", ctype._length_, _ctype_shape(ctype._type_))
    if issubclass(ctype, C._Pointer):
        _plain_type(ctype._type_)
        return ("pointer", ctype._type_.__name__)
    if issubclass(ctype, C.Structure):
        return ("struct", ctype.__name__)
    return ("scalar", ctype._type_, C.sizeof(ctype))


def _expected_type(name: str | None, binding: ModuleType) -> Any:
    if name is None:
        return None
    if name.startswith("ctypes."):
        result = vars(C).get(name.split(".")[-1])
    else:
        leaf = name.split(".")[-1]
        result = (
            C.POINTER(vars(binding)[leaf[3:]])
            if leaf.startswith("LP_")
            else vars(binding).get(leaf)
        )
    _plain_type(result)
    return result


def _binding_member(module: object, name: str) -> Any:
    """Return a dynamic ctypes binding member; callers validate it before any use."""
    return vars(module).get(name)


def _pointer(function: Any) -> int | None:
    return C.cast(function, C.c_void_p).value


def _mapped_binary(address: int | None, library: Path) -> None:
    """Bind the actual mapped code inode/path, without calling a native constructor."""
    if address is None:
        _refuse("runtime.loaded_binary", "null native symbol address", stage="readiness")
    try:
        stat = library.stat()
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields_ = line.split(maxsplit=5)
            if len(fields_) < 6:
                continue
            interval, permissions, _, device, inode, path = fields_
            low, high = (int(value, 16) for value in interval.split("-"))
            if low <= address < high:
                import os

                major, minor = (int(value, 16) for value in device.split(":"))
                if (
                    "x" in permissions
                    and Path(path) == library
                    and int(inode) == stat.st_ino
                    and (major, minor) == (os.major(stat.st_dev), os.minor(stat.st_dev))
                ):
                    return
                break
    except (OSError, ValueError):
        pass
    _refuse(
        "runtime.loaded_binary",
        "actual code mapping does not prove the installed library",
        stage="readiness",
    )


class _Native:
    """Captured ABI-safe calls; later poisoned raw wrappers are never used for cleanup."""

    __slots__ = (
        "binding",
        "raw",
        "proof",
        "library",
        "dll",
        "originals",
        "types",
        "symbols",
        "_members",
        "_sealed",
    )

    def __setattr__(self, name: str, value: object) -> None:
        try:
            sealed = object.__getattribute__(self, "_sealed")
        except AttributeError:
            sealed = False
        if sealed:
            raise AttributeError("captured native facade is immutable")
        object.__setattr__(self, name, value)

    def __init__(self, binding: ModuleType, raw: ModuleType) -> None:
        self.binding, self.raw = binding, raw
        self.proof = _record("datoviz")
        self.proof.module(binding)
        self.proof.module(raw)
        self.library = self.proof.member("datoviz/libdatoviz.so")
        dll = vars(binding).get("dvz")
        if type(dll) is not C.CDLL or Path(vars(dll).get("_name", "")) != self.library:
            _refuse("runtime.library", "wrong actual typed loaded library", stage="readiness")
        self.dll = dll
        originals: dict[str, tuple[Any, int | None, tuple[Any, ...], Any]] = {}
        types_: dict[str, Any] = {}
        symbols: dict[str, Any] = {}
        self.originals: Mapping[str, tuple[Any, int | None, tuple[Any, ...], Any]] = originals
        self.types: Mapping[str, Any] = types_
        self.symbols: Mapping[str, Any] = symbols
        for name, size, alignment, expected in _ABI_LAYOUTS:
            cls = _binding_member(binding, name)
            _plain_type(cls)
            if (
                _binding_member(raw, name) is not cls
                or C.sizeof(cls) != size
                or C.alignment(cls) != alignment
            ):
                _refuse("runtime.layout", name, stage="readiness")
            fields_ = {field[0]: field[1] for field in cls._fields_}
            for field, shape, offset in expected:
                if (
                    field not in fields_
                    or _ctype_shape(fields_[field]) != shape
                    or getattr(cls, field).offset != offset
                ):
                    _refuse("runtime.layout", name + "." + field, stage="readiness")
            types_[name] = cls
        for name, args, restype in _ABI_SIGNATURES:
            function = _binding_member(raw, name)
            expected_args = tuple(_expected_type(value, binding) for value in args)
            expected_return = _expected_type(restype, binding)
            if (
                not isinstance(function, _CFUNC_PTR)
                or _binding_member(binding, name) is not function
                or _binding_member(dll, name) is not function
            ):
                _refuse("runtime.symbol", name, stage="readiness")
            _plain_type(type(function))
            if (
                tuple(function.argtypes or ()) != expected_args
                or function.restype is not expected_return
                or getattr(function, "errcheck", None) is not None
                or function._flags_ != 1
            ):
                _refuse("runtime.signature", name, stage="readiness")
            address = _pointer(function)
            _mapped_binary(address, self.library)
            clone = type(function)(address)
            clone.argtypes, clone.restype = list(expected_args), expected_return
            symbols[name] = clone
            originals[name] = (function, address, expected_args, expected_return)
            for ctype in (*expected_args, expected_return):
                if ctype is not None and issubclass(ctype, C._Pointer):
                    cls = ctype._type_
                    types_.setdefault(cls.__name__, cls)
        for name, value in _ABI_CONSTANTS:
            actual: Any = vars(raw).get(name)
            if not issubclass(type(actual), int) or int.__int__(actual) != value:
                _refuse("runtime.constant", name, stage="readiness")
            symbols[name] = value
        symbols.update(types_)
        self.symbols = MappingProxyType(symbols)
        self.types = MappingProxyType(types_)
        self.originals = MappingProxyType(originals)
        self._members = self.symbols
        self._sealed = True

    def disposer(self) -> tuple[Any, ...]:
        # Private fresh calls live only in the render frame, never in the exposed cache.
        calls = []
        for name in ("dvz_app_destroy", "dvz_scene_destroy"):
            function, address, args, result = self.originals[name]
            clone = type(function)(address)
            clone.argtypes, clone.restype = list(args), result
            calls.append(clone)
        return tuple(calls)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._members[name]
        except KeyError:
            raise AttributeError(name) from None

    def verify(self, binding: ModuleType, raw: ModuleType) -> None:
        if (
            binding is not self.binding
            or raw is not self.raw
            or vars(binding).get("dvz") is not self.dll
        ):
            _refuse("runtime.identity", "replaced native module/library", stage="readiness")
        self.proof.verify()
        for name, cls in self.types.items():
            if vars(binding).get(name) is not cls or vars(raw).get(name) is not cls:
                _refuse("runtime.layout", "replaced native ABI type " + name, stage="readiness")
            _plain_type(cls)
        for name, size, alignment, expected in _ABI_LAYOUTS:
            cls = self.types[name]
            fields_ = {field[0]: field[1] for field in cls._fields_}
            if (
                C.sizeof(cls) != size
                or C.alignment(cls) != alignment
                or any(
                    field not in fields_
                    or _ctype_shape(fields_[field]) != shape
                    or getattr(cls, field).offset != offset
                    for field, shape, offset in expected
                )
            ):
                _refuse("runtime.layout", "changed ABI layout " + name, stage="readiness")
        for name, (function, address, args, result) in self.originals.items():
            clone = self.symbols[name]
            _plain_type(type(function))
            if (
                type(clone) is not type(function)
                or _pointer(clone) != address
                or tuple(clone.argtypes or ()) != args
                or clone.restype is not result
                or getattr(clone, "errcheck", None) is not None
            ):
                _refuse("runtime.clone", "changed captured native call " + name, stage="readiness")
            if (
                vars(raw).get(name) is not function
                or vars(binding).get(name) is not function
                or vars(self.dll).get(name) is not function
                or _pointer(function) != address
            ):
                _refuse("runtime.symbol", name, stage="readiness")
            if (
                tuple(function.argtypes or ()) != args
                or function.restype is not result
                or getattr(function, "errcheck", None) is not None
            ):
                _refuse("runtime.signature", name, stage="readiness")
            _mapped_binary(address, self.library)
        for name, value in _ABI_CONSTANTS:
            actual: Any = vars(raw).get(name)
            if not issubclass(type(actual), int) or int.__int__(actual) != value:
                _refuse("runtime.constant", name, stage="readiness")


def _runtime() -> _Native:
    global _NATIVE
    _installed_assets()
    # This authority is pinned by GSP before source execution. It authenticates before
    # first execution and rejects uncertain preloaded/loader state; no ordinary fallback.
    try:
        from gsp._composition.discovery import checked_dependency

        binding = checked_dependency("datoviz", "_ctypes")
        raw = checked_dependency("datoviz", "raw")
    except (ImportError, ValueError, RuntimeError) as exc:
        _refuse("runtime.authority", str(exc), stage="readiness")
    if _NATIVE is None:
        _NATIVE = _Native(binding, raw)
    _NATIVE.verify(binding, raw)
    return _NATIVE


def decode(png: bytes, target: ResolvedCanvas) -> npt.NDArray[np.uint8]:
    """Decode the native RGBA8 PNG into immutable, owned, opaque C-order pixels.

    Shape, encoding and encoded size are checked before decompression/allocation.
    Only the noninterlaced RGBA8 PNG emitted by this backend is admitted.
    """
    _, canvas = _core()
    if type(target) is not canvas.ResolvedCanvas or type(png) is not bytes:
        _refuse("png.input", "exact PNG bytes and resolved target required", stage="readback")
    w, h = target.framebuffer_width, target.framebuffer_height
    if (
        type(w) is not int
        or type(h) is not int
        or not (1 <= w <= 16384 and 1 <= h <= 16384)
        or w * h > 16_777_216
    ):
        _refuse("png.bounds", "invalid target extent", stage="readback")
    if not (45 <= len(png) <= 4 * w * h + 65536) or png[:8] != b"\x89PNG\r\n\x1a\n":
        _refuse("png.format", "invalid PNG signature or encoded length", stage="readback")
    chunks: list[memoryview] = []
    position = 8
    seen_data = False
    ended_data = False
    ended = False
    for ordinal in range(4096):
        if position + 12 > len(png):
            _refuse("png.chunk", "truncated PNG chunk", stage="readback")
        size = int.from_bytes(png[position : position + 4], "big")
        kind = png[position + 4 : position + 8]
        stop = position + 8 + size
        if stop + 4 > len(png):
            _refuse("png.chunk", "chunk exceeds PNG bytes", stage="readback")
        payload = memoryview(png)[position + 8 : stop]
        if zlib.crc32(memoryview(png)[position + 4 : stop]) != int.from_bytes(
            png[stop : stop + 4], "big"
        ):
            _refuse("png.crc", "PNG checksum mismatch", stage="readback")
        if ordinal == 0:
            if (
                kind != b"IHDR"
                or size != 13
                or bytes(payload) != struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
            ):
                _refuse(
                    "png.header", "only exact-target noninterlaced RGBA8 admitted", stage="readback"
                )
        elif kind == b"IDAT":
            if ended_data:
                _refuse("png.order", "noncontiguous PNG data", stage="readback")
            seen_data = True
            chunks.append(payload)
        elif kind == b"IEND":
            if size or not seen_data or stop + 4 != len(png):
                _refuse("png.end", "invalid PNG end", stage="readback")
            ended = True
            break
        elif kind == b"fdEC" and size == 5 and not seen_data:
            pass  # Native fpng encoder marker; no pixel semantics.
        elif kind in (b"sRGB", b"gAMA", b"pHYs", b"tEXt"):
            ended_data |= seen_data
        else:
            _refuse("png.chunk", "unsupported PNG chunk", stage="readback")
        position = stop + 4
    if not ended:
        _refuse("png.end", "missing PNG end", stage="readback")
    stride = 4 * w
    expected = (stride + 1) * h
    inflater = zlib.decompressobj()
    scanlines = bytearray()
    try:
        for chunk in chunks:
            data: memoryview | bytes = chunk
            while len(data):
                part = inflater.decompress(data, min(65536, expected + 1 - len(scanlines)))
                scanlines.extend(part)
                if len(scanlines) > expected or inflater.unused_data:
                    _refuse("png.payload", "excess decompressed PNG data", stage="readback")
                data = inflater.unconsumed_tail
                if not data:
                    break
        if not inflater.eof or inflater.unused_data or len(scanlines) != expected:
            _refuse("png.payload", "truncated or excess PNG payload", stage="readback")
    except zlib.error:
        _refuse("png.payload", "invalid compressed PNG data", stage="readback")
    output = np.empty((h, stride), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.uint8)
    for y in range(h):
        offset = y * (stride + 1)
        mode = scanlines[offset]
        row = np.frombuffer(scanlines, dtype=np.uint8, count=stride, offset=offset + 1).copy()
        if mode == 1:
            row = (
                np.cumsum(row.reshape(w, 4), axis=0, dtype=np.uint64)
                .astype(np.uint8)
                .reshape(stride)
            )
        elif mode == 2:
            row += previous
        elif mode in (3, 4):
            for i in range(stride):
                a = int(row[i - 4]) if i >= 4 else 0
                b = int(previous[i])
                c = int(previous[i - 4]) if i >= 4 else 0
                if mode == 3:
                    predictor = (a + b) // 2
                else:
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    predictor = a if pa <= pb and pa <= pc else b if pb <= pc else c
                row[i] = (int(row[i]) + predictor) & 255
        elif mode != 0:
            _refuse("png.filter", "unsupported PNG filter", stage="readback")
        output[y] = row
        previous = row
    result = np.frombuffer(output.tobytes(), dtype=np.uint8).reshape(h, w, 4)
    if not np.all(result[:, :, 3] == 255):
        _refuse("png.alpha", "native target must be opaque", stage="readback")
    return result


def ready() -> bool:
    """Strict installed dependency admission; creates no scene/app/context or image."""
    try:
        _core()
        _runtime()
        return True
    except (NativeRefusal, ImportError, OSError, TypeError, ValueError):
        return False


def _digest(value: object) -> str:
    digest = hashlib.sha256()

    def put(tag: bytes, data: bytes) -> None:
        digest.update(tag)
        digest.update(struct.pack("!Q", len(data)))
        digest.update(data)

    def visit(v: object) -> None:
        if v is None:
            put(b"n", b"")
        elif type(v) is bool:
            put(b"b", bytes([v]))
        elif type(v) is int:
            put(b"i", str(v).encode())
        elif type(v) is float:
            put(b"f", struct.pack("!d", v))
        elif type(v) is str:
            put(b"s", v.encode())
        elif isinstance(v, Enum):
            put(b"e", type(v).__qualname__.encode())
            visit(v.value)
        elif type(v) is tuple:
            put(b"t", str(len(v)).encode())
            for item in v:
                visit(item)
        elif type(v) is np.ndarray:
            put(b"a", v.dtype.str.encode())
            visit(v.shape)
            put(b"d", v.tobytes(order="C"))
        elif is_dataclass(v):
            put(b"c", type(v).__qualname__.encode())
            for f in fields(v):
                put(b"k", f.name.encode())
                visit(getattr(v, f.name))
        else:
            _refuse("digest.type", type(v).__name__)

    visit(value)
    return digest.hexdigest()


def _distinct_pixels(lo: float, hi: float, extent: float) -> bool:
    return bool(
        hi > lo
        and np.float32(lo) != np.float32(hi)
        and np.float32(2 * lo / extent - 1) != np.float32(2 * hi / extent - 1)
    )


def _validate(
    composition: FigureCompositionV1, target: ResolvedCanvas
) -> tuple[ModuleType, tuple[Any, ...], dict[str, int]]:
    core, canvas = _core()
    core._expect(composition, core.FigureCompositionV1, "native.composition")
    if type(target) is not canvas.ResolvedCanvas:
        _refuse("target.type", "exact ResolvedCanvas required")
    if composition.scene is not None:
        _refuse("profile.scene", "only zero semantic axes are admitted")
    expected = core._resolve_target(composition.program.canvas, target.output_dpi, 1.0)
    if _digest(target) != _digest(expected):
        _refuse("target.mismatch", "target must equal exact core resolution with unit scales")
    p = composition.program
    items = core._paint_order(p)
    if not 1 <= len(items) <= 16 or not any(i.visible for i in items):
        _refuse("budget.items", "1..16 items, at least one visible")
    texts = images = pixels = utf8 = 0
    for item in items:
        if type(item) is core.FigureTextV1:
            texts += 1
            utf8 += len(item.text.encode())
            if item.markup is not core.Markup.PLAIN or any(
                not (32 <= ord(c) <= 126 or ord(c) == 0x2212) for c in item.text
            ):
                _refuse("text.profile", "printable ASCII and U+2212 plain text only", item.id)
            if item.rgba[3] != 1 or not item.text.strip():
                _refuse("text.ink", "opaque text with supported non-space ink required", item.id)
            if item.visible and tuple(round(c * 255) for c in item.rgba) == tuple(
                round(c * 255) for c in p.background_rgba
            ):
                _refuse(
                    "text.no_contrast",
                    "visible text material equals background after quantization",
                    item.id,
                )
            if core._points_to_physical(item.size_pt, target.output_dpi) > 256:
                _refuse(
                    "text.capacity", "physical text size exceeds privately bounded 256 px", item.id
                )
            px, py = core._fraction_to_physical(
                item.anchor, target.framebuffer_width, target.framebuffer_height
            )
            physical_size = core._points_to_physical(item.size_pt, target.output_dpi)
            for value in (px, py, physical_size):
                core._retained_logical(value, 1.0)
            retained_size = float(np.float32(physical_size))
            if (
                retained_size < np.finfo(np.float32).tiny
                or not _distinct_pixels(px, px + retained_size, target.framebuffer_width)
                or not _distinct_pixels(py, py + retained_size, target.framebuffer_height)
            ):
                _refuse(
                    "text.collapsed_length",
                    "retained size or translated nominal endpoints collapse",
                    item.id,
                )
        elif type(item) is core.FigureImageV1:
            images += 1
            h, w, _ = item.rgba8.shape
            pixels += w * h
            if max(h, w) > 8192:
                _refuse("image.dimensions", "image side exceeds 8192", item.id)
        else:
            _refuse("profile.item", "text/image only", getattr(item, "id", None))
    if texts and images and not _MIXED_READY:
        _refuse("profile.mixed", "independent combined paint gate is closed")
    if utf8 > 1024 or pixels > 4_000_000:
        _refuse("budget.aggregate", "combined UTF-8/image ceiling including hidden and clipped")
    reserve = 2 * (1 + len(items)) + 3 * texts + images
    if reserve > 128 or 1 + len(items) > 64 or texts > 128 or images + texts > 128:
        _refuse("budget.native", "conservative lifetime/render reservation exceeded")
    # Full target, readbacks, PNG buffers, retained image/upload copies and one 2048 RGBA atlas per text.
    peak = (
        target.framebuffer_width * target.framebuffer_height * 32
        + pixels * 12
        + texts * 2048 * 2048 * 4
    )
    # CPU source-over/checking uses at most 64 rows at once, independently of image area.
    peak += (96 * 1024 * 1024 if images else 0) + 67_108_864 + 16_000_000 + 131072
    # Reserve the prior committed PNG/program maxima too; producer raw source storage is owner-budgeted.
    if peak > 512 * 1024 * 1024:
        _refuse("budget.peak", "bounded candidate peak exceeds 512 MiB")
    return (
        core,
        items,
        {
            "reserved_panels": 1 + len(items),
            "reserved_visuals": reserve,
            "reserved_texts": texts,
            "reserved_fields": images + texts,
            "public_buffers": 0,
            "utf8_bytes": utf8,
            "original_image_pixels": pixels,
            "estimated_peak_bytes": peak,
        },
    )


def _frame_readiness(
    composition: FigureCompositionV1, target: ResolvedCanvas
) -> Literal[True] | NativeDiagnostic:
    """Return True or an immutable typed diagnostic, without native allocation/function calls."""
    try:
        _validate(composition, target)
        _runtime()
        return True
    except NativeRefusal as exc:
        return exc.diagnostic
    except (ValueError, TypeError, AttributeError, ImportError, OSError) as exc:
        return NativeDiagnostic("invalid.or.unready", None, "admission", str(exc))


def _ok(result: object, operation: str, item: str | None = None) -> None:
    if result != 0:
        _refuse("native.rejected", operation, item, "realization")


def _handle(value: Any, operation: str, item: str | None = None) -> Any:
    if not value:
        _refuse("native.null", operation, item, "realization")
    return value


def _copy(composition: FigureCompositionV1) -> FigureCompositionV1:
    core, _ = _core()
    image_type: type[FigureImageV1] = core.FigureImageV1
    items: list[FigurePanelV1 | FigureTextV1 | FigureLineV1 | FigureImageV1] = []
    for item in composition.program.items:
        if type(item) is image_type:
            a = np.frombuffer(item.rgba8.tobytes(), dtype=np.uint8).reshape(item.rgba8.shape)
            items.append(replace(item, rgba8=a))
        else:
            items.append(replace(item))
    copied: FigureCompositionV1 = core.FigureCompositionV1(
        replace(
            composition.program, canvas=replace(composition.program.canvas), items=tuple(items)
        ),
        None,
    )
    return copied


def _set(n: _Native, visual: Any, name: str, array: npt.NDArray[Any]) -> None:
    _ok(
        n.dvz_visual_set_data(visual, name.encode(), C.c_void_p(array.ctypes.data), len(array)),
        name,
    )


def _panel(n: _Native, figure: Any, color: list[int] | None = None) -> Any:
    p = _handle(n.dvz_panel_full(figure), "panel_full")
    _ok(n.dvz_panel_clear_background(p), "clear_background")
    _ok(n.dvz_panel_set_paint_order(p, n.DVZ_PANEL_PAINT_ORDER_SOURCE), "paint_order")
    if color is not None:
        _ok(n.dvz_panel_set_background_color(p, n.DvzColor(*color)), "background")
    return p


def _image(
    n: _Native,
    scene: Any,
    panel: Any,
    item: FigureImageV1,
    target: ResolvedCanvas,
    keep: list[object],
    row: dict[str, Any],
) -> None:
    core, _ = _core()
    a = item.rgba8
    h, w, _ = a.shape
    clip = core._image_clip(item, target.framebuffer_width, target.framebuffer_height)
    row.update(
        full_rgba8_sha256=_hash(a.tobytes()),
        full_shape=list(a.shape),
        origin=item.origin.value,
        offsets=[item.x_px, item.y_px],
    )
    if clip is None:
        row["outcome"] = "empty-clip"
        return
    edges, (column, first, step) = clip
    left, t, r, b = edges
    # Independently derive oriented physical upload from retained original-size intent.
    oriented = a if item.origin is core.Origin.UPPER else a[::-1]
    upload = np.frombuffer(oriented.tobytes(), dtype=np.uint8).reshape(a.shape)
    keep.append(upload)
    visible = np.ascontiguousarray(
        upload[
            t - (target.framebuffer_height - item.y_px - h) : b
            - (target.framebuffer_height - item.y_px - h),
            left - item.x_px : r - item.x_px,
        ]
    )
    selected = np.stack([a[first + j * step, column : column + r - left] for j in range(b - t)])
    if visible.tobytes() != selected.tobytes():
        _refuse("image.orientation", "independent clipped mapping disagrees", item.id)
    row.update(
        visible_edges=list(edges),
        visible_sha256=_hash(visible.tobytes()),
        upload_sha256=_hash(upload.tobytes()),
        upload_shape=list(upload.shape),
        bytes_per_row=w * 4,
        rows_per_image=h,
        field_format="RGBA8_UNORM",
        sampling="nearest",
        color_role="sRGB",
        clip="panel",
        alpha="straight; no second opacity",
        expected_upload_sha256=_hash(oriented.tobytes()),
    )
    v = _handle(n.dvz_image(scene, 0), "image", item.id)
    _ok(n.dvz_visual_set_depth_test(v, False), "depth", item.id)
    _ok(n.dvz_visual_set_alpha_mode(v, n.DVZ_ALPHA_BLENDED), "alpha", item.id)
    for name, value in [
        ("position_px", [[item.x_px, target.framebuffer_height - item.y_px - h, 0]]),
        ("extent_px", [[w, h]]),
        ("anchor", [[-1, -1]]),
    ]:
        arr = np.array(value, dtype=np.float32)
        keep.append(arr)
        _set(n, v, name, arr)
    desc = n.dvz_sampled_field_desc()
    desc.dim = n.DVZ_FIELD_DIM_2D
    desc.format = n.DVZ_FIELD_FORMAT_RGBA8_UNORM
    desc.semantic = n.DVZ_FIELD_SEMANTIC_COLOR
    desc.color_role = n.DVZ_COLOR_ROLE_SRGB_COLOR
    desc.width = w
    desc.height = h
    desc.depth = 1
    field = _handle(n.dvz_sampled_field(scene, C.byref(desc)), "sampled_field", item.id)
    view = n.dvz_field_data_view()
    view.data = upload.ctypes.data
    view.bytes_per_row = w * 4
    view.rows_per_image = h
    if _hash(C.string_at(view.data, h * w * 4)) != row["expected_upload_sha256"]:
        _refuse("image.pointer", "submitted pointer differs", item.id)
    _ok(n.dvz_sampled_field_set_data(field, C.byref(view)), "field upload", item.id)
    _ok(n.dvz_visual_set_field(v, b"field", field), "field bind", item.id)
    sampling = n.dvz_field_sampling_desc()
    sampling.min_filter = sampling.mag_filter = n.DVZ_FIELD_FILTER_NEAREST
    _ok(n.dvz_visual_set_field_sampling(v, b"field", C.byref(sampling)), "sampling", item.id)
    attach = n.dvz_visual_attach_desc()
    attach.coord_space = n.DVZ_VISUAL_COORD_VIEW
    attach.controller_mode = n.DVZ_CONTROLLER_FIXED
    attach.clip_rect = n.DVZ_VISUAL_CLIP_PANEL
    attach.viewport_rect = n.DVZ_VISUAL_VIEWPORT_PANEL
    _ok(n.dvz_panel_add_visual(panel, v, C.byref(attach)), "image attach", item.id)
    row.update(
        outcome="painted",
        field_id=int(n.dvz_sampled_field_id(field)),
        visual_id=int(n.dvz_visual_id(v)),
        attachment_accepted=True,
        submitted_pointer_sha256=_hash(C.string_at(view.data, h * w * 4)),
    )


def _text(
    n: _Native,
    scene: Any,
    panel: Any,
    item: FigureTextV1,
    target: ResolvedCanvas,
    keep: list[object],
    row: dict[str, Any],
) -> Any:
    core, _ = _core()
    fd = n.DvzFontDesc()
    fd.struct_size = C.sizeof(fd)
    path = str(regular_path()).encode()
    keep.append(path)
    fd.path = path
    fd.family = b"DejaVu Sans"
    fd.style = b"Book"
    font = _handle(n.dvz_font(scene, C.byref(fd)), "font", item.id)
    style = n.dvz_text_style()
    style.font = font
    style.size_px = core._retained_logical(
        core._points_to_physical(item.size_pt, target.output_dpi), 1.0
    )
    style.renderer = n.DVZ_TEXT_RENDERER_MSDF_ATLAS
    style.markup = n.DVZ_TEXT_MARKUP_PLAIN
    style.color[:] = [round(c * 255) for c in item.rgba]
    string = item.text.encode()
    keep.append(string)
    extent = n.DvzTextExtent()
    extent.struct_size = C.sizeof(extent)
    diagnostic = n.DvzTextMarkupCheck()
    diagnostic.struct_size = C.sizeof(diagnostic)
    _ok(
        n.dvz_text_measure_check(
            scene, C.byref(style), string, C.byref(extent), C.byref(diagnostic)
        ),
        "text measurement",
        item.id,
    )
    spec = n.dvz_text_atlas_spec(style.renderer, style.size_px)
    if not n.dvz_font_atlas_ensure_string(font, C.byref(spec), string):
        _refuse("text.atlas", "glyph atlas admission failed", item.id)
    atlas = _handle(n.dvz_font_atlas(font, C.byref(spec)), "font atlas", item.id)
    info = n.dvz_text_atlas_info(atlas)
    if info.missing_glyph_count or max(info.width, info.height) > 2048:
        _refuse("text.atlas", "missing glyph or privately unbounded atlas growth", item.id)
    fallback = C.cast(n.dvz_text_atlas_glyph(atlas, ord("?")), C.c_void_p).value
    for cp in sorted(set(map(ord, item.text))):
        glyph = C.cast(n.dvz_text_atlas_glyph(atlas, cp), C.c_void_p).value
        if not glyph or (cp != ord("?") and glyph == fallback):
            _refuse("text.glyph", "glyph fallback refused", item.id)
    t = _handle(n.dvz_text(panel, 0), "text", item.id)
    _ok(n.dvz_text_set_style(t, C.byref(style)), "text style", item.id)
    _ok(n.dvz_text_set_string(t, string), "text string", item.id)
    x, y = core._fraction_to_physical(
        item.anchor, target.framebuffer_width, target.framebuffer_height
    )
    if item.vertical is core.Vertical.CENTER:
        y += (extent.box_ascent_px - extent.box_descent_px) / 2
    placement = n.dvz_text_placement()
    placement.mode = n.DVZ_TEXT_PLACEMENT_SCREEN
    placement.anchor = n.DVZ_SCENE_ANCHOR_PANEL_TOP_LEFT
    placement.position[:] = [core._retained_logical(x, 1), core._retained_logical(y, 1), 0]
    placement.depth_test = False
    placement.has_text_anchor = True
    placement.text_anchor[:] = [
        {core.Horizontal.LEFT: 0, core.Horizontal.CENTER: 0.5, core.Horizontal.RIGHT: 1}[
            item.horizontal
        ],
        1,
    ]
    horizontal = {core.Horizontal.LEFT: 0, core.Horizontal.CENTER: 0.5, core.Horizontal.RIGHT: 1}[
        item.horizontal
    ]
    left = x - horizontal * extent.width_px
    right = x + (1 - horizontal) * extent.width_px
    top = y - extent.ascent_px
    bottom = y + extent.descent_px
    if not _distinct_pixels(left, right, target.framebuffer_width) or not _distinct_pixels(
        top, bottom, target.framebuffer_height
    ):
        _refuse("text.collapsed_extent", "translated measured text endpoints collapse", item.id)
    _ok(n.dvz_text_set_placement(t, C.byref(placement)), "text placement", item.id)
    row.update(
        submitted_position_f32=[float(placement.position[0]), float(placement.position[1])],
        position_error_px=[abs(placement.position[0] - x), abs(placement.position[1] - y)],
        retained_center_sha256=_hash(
            struct.pack("!ff", placement.position[0], placement.position[1])
        ),
        material_rgba8=list(style.color),
        material_rgba8_sha256=_hash(bytes(style.color)),
    )
    field = _handle(n.dvz_text_atlas_field(atlas), "atlas field", item.id)
    row.update(
        outcome="painted",
        text_id=int(n.dvz_text_id(t)),
        utf8_sha256=_hash(string),
        code_points=list(map(ord, item.text)),
        font_sha256=_pins()["font_sha256"],
        physical_anchor=[x, y],
        physical_size_px=float(style.size_px),
        horizontal=item.horizontal.value,
        vertical=item.vertical.value,
        markup="plain",
        rgba=list(item.rgba),
        measurement={
            name: float(getattr(extent, name))
            for name in ["width_px", "ascent_px", "descent_px", "box_ascent_px", "box_descent_px"]
        },
        atlas={
            "width": int(info.width),
            "height": int(info.height),
            "glyph_count": int(info.glyph_count),
            "missing_glyph_count": int(info.missing_glyph_count),
            "generation": int(info.generation),
            "field_id": int(n.dvz_sampled_field_id(field)),
            "em_px": float(info.em_px),
            "distance_range_px": float(info.distance_range_px),
        },
    )
    return atlas


def _resources(
    n: _Native,
    scene: Any,
    panels: list[Any],
    atlases: list[Any],
    target: ResolvedCanvas,
    reservation: dict[str, int],
    caps: Any,
) -> dict[str, Any]:
    panel_facts: list[dict[str, object]] = []
    atlas_facts: list[dict[str, int]] = []
    facts: dict[str, Any] = {
        "visuals_used": 256 - int(n.dvz_scene_visual_slots_remaining(scene)),
        "panels": panel_facts,
        "atlases": atlas_facts,
    }
    if facts["visuals_used"] > reservation["reserved_visuals"]:
        _refuse(
            "resource.deferred", "realized visual demand exceeded reservation", stage="observation"
        )
    for p in panels:
        rect = n.DvzRect()
        if not n.dvz_panel_inner_rect_px(p, C.byref(rect)):
            _refuse("panel.extent", "unresolved full-target panel", stage="observation")
        edges = [float(rect.x), float(rect.y), float(rect.width), float(rect.height)]
        if edges != [0, 0, target.framebuffer_width, target.framebuffer_height]:
            _refuse(
                "panel.extent", "panel does not cover exact physical target", stage="observation"
            )
        panel_facts.append(
            {
                "id": int(n.dvz_panel_id(p)),
                "rect": edges,
                "attachments_used": 256 - int(n.dvz_panel_visual_slots_remaining(p)),
            }
        )
    for atlas in atlases:
        info = n.dvz_text_atlas_info(atlas)
        if info.missing_glyph_count or max(info.width, info.height) > min(
            2048, caps.max_texture_dimension_2d
        ):
            _refuse("resource.atlas", "actual atlas exceeds device/admission", stage="observation")
        atlas_facts.append(
            {
                "width": int(info.width),
                "height": int(info.height),
                "glyph_count": int(info.glyph_count),
                "generation": int(info.generation),
            }
        )
    return facts


def _dispose(
    n: _Native | tuple[Any, ...] | None,
    app: Any,
    scene: Any,
    keep: list[object],
    poison: Callable[[], object],
) -> None:
    """Pinned native99 app_destroy waits devices before scene destruction; never retry uncertainty."""
    try:
        if type(n) is tuple:
            # Invoke the captured native base call, bypassing replaced wrapper methods.
            if app:
                _CFUNC_PTR.__call__(n[0], app)
            if scene:
                _CFUNC_PTR.__call__(n[1], scene)
        elif isinstance(n, _Native):
            if app:
                n.dvz_app_destroy(app)
            if scene:
                n.dvz_scene_destroy(scene)
    except BaseException:
        _QUARANTINE.append((n, app, scene, keep))
        poison()
        raise


def _render_frame(
    composition: FigureCompositionV1,
    target: ResolvedCanvas,
    *,
    check: Callable[[], object],
    poison: Callable[[], object],
) -> tuple[bytes, dict[str, Any]]:
    """Own one isolated candidate through observations and teardown; never publish session state.

    check/poison are internal owner closures, never external user callbacks. The caller owns
    transaction/thread admission and must hold the GPU lease. An uncertain teardown poisons it.
    """
    if not callable(check) or not callable(poison):
        _refuse("internal.closure", "owner closures required")
    if not _FRAME_LOCK.acquire(blocking=False):
        _refuse("owner.busy", "concurrent/reentrant native consumer")
    n: _Native | None = None
    app: Any = None
    scene: Any = None
    disposer: tuple[Any, ...] | _Native | None = None
    keep: list[object] = []
    panels: list[Any] = []
    atlases: list[Any] = []
    try:
        ready = _frame_readiness(composition, target)
        if ready is not True:
            raise NativeRefusal(ready)
        core, items, reservation = _validate(composition, target)
        owned = _copy(composition)
        before = _digest((composition, target))
        owned_before = _digest((owned, target))

        def guard() -> None:
            check()
            # Runtime verifies actual assets, RECORD/library and captured calls; core
            # validation below verifies its own installed bytes. One proof per guard.
            _runtime()
            _validate(composition, target)
            _validate(owned, target)
            if _digest((composition, target)) != before or _digest((owned, target)) != owned_before:
                _refuse("graph.changed", "caller or owned graph changed", stage="observation")

        guard()
        n = _runtime()
        disposer = n.disposer() if type(n) is _Native else n
        scene = _handle(n.dvz_scene(), "scene")
        figure = _handle(
            n.dvz_figure(scene, target.framebuffer_width, target.framebuffer_height, 0), "figure"
        )
        _ok(
            n.dvz_figure_set_color_pipeline(figure, n.DVZ_COLOR_PIPELINE_LEGACY_SRGB_BLEND),
            "legacy sRGB",
        )
        bg = _panel(n, figure, [round(c * 255) for c in owned.program.background_rgba])
        panels.append(bg)
        app = _handle(n.dvz_app(scene), "app")
        view = _handle(
            n.dvz_view_offscreen(app, figure, target.framebuffer_width, target.framebuffer_height),
            "offscreen",
        )
        caps = n.DvzCapabilitySnapshot()
        caps.struct_size = C.sizeof(caps)
        if not n.dvz_view_capabilities(view, C.byref(caps)):
            _refuse("device.unknown", "actual device capabilities unavailable")
        if (
            not caps.supports_readback
            or not caps.supports_color_blending
            or max(target.framebuffer_width, target.framebuffer_height)
            > caps.max_texture_dimension_2d
        ):
            _refuse("device.target", "unsupported target/readback/blending")
        alignment = max(1, int(caps.min_texture_copy_bytes_per_row_alignment))
        readback_pitch = ((target.framebuffer_width * 4 + alignment - 1) // alignment) * alignment
        if (
            caps.max_readback_size
            and readback_pitch * target.framebuffer_height > caps.max_readback_size
        ):
            _refuse("device.readback", "aligned actual byte budget")
        if caps.max_vertex_buffers < 6 or caps.max_bind_groups < 1:
            _refuse("device.binding", "insufficient runtime bindings")
        installed_proof = _pins()
        evidence = {
            "provider": PROVIDER,
            "dependency_status": installed_proof["status"],
            "core_commit": installed_proof["core_commit"],
            "semantic_digest": owned_before,
            "library_sha256": installed_proof["native_library_sha256"],
            "font_sha256": installed_proof["font_sha256"],
            "installed_dependency_proof": installed_proof,
            "items": [],
            "reservation": reservation,
            "background_rgba8": [round(c * 255) for c in owned.program.background_rgba],
            "target": {
                "width": target.framebuffer_width,
                "height": target.framebuffer_height,
                "output_dpi": target.output_dpi,
                "device_scale": 1,
            },
            "submissions": [],
            "scope": "private candidate only; no source correspondence or public capability",
        }
        for index, item in enumerate(core._paint_order(owned.program)):
            row = {
                "id": item.id,
                "ordinal": item.ordinal,
                "index": index,
                "kind": "text" if type(item) is core.FigureTextV1 else "image",
                "z": item.z,
                "visible": item.visible,
                "outcome": "hidden",
            }
            evidence["items"].append(row)
            if type(item) is core.FigureImageV1:
                row.update(
                    full_shape=list(item.rgba8.shape),
                    full_rgba8_sha256=_hash(item.rgba8.tobytes()),
                    origin=item.origin.value,
                    offsets=[item.x_px, item.y_px],
                )
            else:
                row.update(
                    utf8_sha256=_hash(item.text.encode()),
                    code_points=list(map(ord, item.text)),
                    font_sha256=_pins()["font_sha256"],
                    size_pt=item.size_pt,
                    anchor_fraction=list(item.anchor),
                    horizontal=item.horizontal.value,
                    vertical=item.vertical.value,
                    rgba=list(item.rgba),
                )
            if not item.visible:
                continue
            if type(item) is core.FigureImageV1:
                h, w, _ = item.rgba8.shape
                alignment = max(1, int(caps.min_texture_copy_bytes_per_row_alignment))
                pitch = ((w * 4 + alignment - 1) // alignment) * alignment
                row["aligned_upload_bytes"] = pitch * h
                if max(h, w) > caps.max_texture_dimension_2d or (
                    caps.max_buffer_size and pitch * h > caps.max_buffer_size
                ):
                    _refuse("device.image", "texture/upload limits", item.id)
                if (
                    core._image_clip(item, target.framebuffer_width, target.framebuffer_height)
                    is None
                ):
                    row.update(
                        outcome="empty-clip",
                        full_shape=list(item.rgba8.shape),
                        full_rgba8_sha256=_hash(item.rgba8.tobytes()),
                    )
                    continue
            p = _panel(n, figure)
            panels.append(p)
            row["panel_id"] = int(n.dvz_panel_id(p))
            if type(item) is core.FigureImageV1:
                _image(n, scene, p, item, target, keep, row)
            else:
                atlases.append(_text(n, scene, p, item, target, keep, row))
        guard()
        last: dict[str, Any] | None = None
        last_png: bytes | None = None
        png: bytes | None = None
        accepted: npt.NDArray[np.uint8] | None = None
        # All scratch captures are private, removed before returning bytes or raising.
        with _Scratch(poison) as scratch:
            for attempt in range(4):
                guard()
                serial_before = int(n.dvz_view_render_serial(view))
                status = int(n.dvz_view_render_once(view))
                serial_after = int(n.dvz_view_render_serial(view))
                if status < 0 or serial_after != serial_before + 1:
                    _refuse(
                        "frame.submission",
                        "render did not advance actual submission serial",
                        stage="observation",
                    )
                guard()
                path = Path(scratch) / f"{attempt}.png"
                capture = int(n.dvz_view_capture_png(view, str(path).encode()))
                guard()
                _ok(capture, "blocking capture")
                png = path.read_bytes()
                if len(png) > target.framebuffer_width * target.framebuffer_height * 4 + 65536:
                    _refuse("frame.png", "encoded output exceeds conservative budget")
                pixels = decode(png, target)
                if not np.all(pixels[:, :, 3] == 255):
                    _refuse("frame.alpha", "opaque final target required")
                size = n.dvz_view_resolved_size(view)
                if (
                    (
                        size.framebuffer_width,
                        size.framebuffer_height,
                        size.host_logical_width,
                        size.host_logical_height,
                    )
                    != (
                        target.framebuffer_width,
                        target.framebuffer_height,
                        target.framebuffer_width,
                        target.framebuffer_height,
                    )
                    or size.device_scale_x != 1
                    or size.device_scale_y != 1
                    or n.dvz_view_render_scale(view) != 1
                ):
                    _refuse("frame.target", "actual target scale/extent drift")
                resource = _resources(n, scene, panels, atlases, target, reservation, caps)
                observed = {"png_sha256": _hash(png), "resources": resource}
                evidence["submissions"].append(
                    {
                        "attempt": attempt,
                        "status": status,
                        "serial_before": serial_before,
                        "serial_after": serial_after,
                        "capture_status": capture,
                        **observed,
                    }
                )
                if last == observed and last_png == png:
                    accepted = pixels
                    break
                last = observed
                last_png = png
            else:
                _refuse("frame.nonconvergent", "no consecutive matching actual frames within four")
        if accepted is None or png is None:
            _refuse("frame.nonconvergent", "no consecutive matching actual frames within four")
        bgbytes = np.array([round(c * 255) for c in owned.program.background_rgba], dtype=np.uint8)
        changed = np.any(accepted != bgbytes, axis=2)
        y, x = np.where(changed)
        evidence["frame_ink"] = {
            "nonbackground_pixels": int(changed.sum()),
            "bounds": None
            if not len(x)
            else [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
        }
        if not atlases:
            # Independent CPU execution witness for the already-resolved typed RGBA8 intent.
            # No source conversion, renderer output, or normalized producer witness is reused.
            expected = np.empty_like(accepted)
            expected[:] = bgbytes
            for item in core._paint_order(owned.program):
                if not item.visible:
                    continue
                clip = core._image_clip(item, target.framebuffer_width, target.framebuffer_height)
                if clip is None:
                    continue
                (left, t, r, b), (column, first, step) = clip
                for offset in range(0, b - t, 64):
                    stop = min(b - t, offset + 64)
                    source = np.stack(
                        [
                            item.rgba8[first + j * step, column : column + r - left]
                            for j in range(offset, stop)
                        ]
                    ).astype(np.uint32)
                    alpha = source[:, :, 3:4]
                    destination = expected[t + offset : t + stop, left:r, :3].astype(np.uint32)
                    expected[t + offset : t + stop, left:r, :3] = (
                        (source[:, :, :3] * alpha + destination * (255 - alpha) + 127) // 255
                    ).astype(np.uint8)
            error = 0
            for top in range(0, target.framebuffer_height, 64):
                error = max(
                    error,
                    int(
                        np.max(
                            np.abs(
                                expected[top : top + 64].astype(np.int16)
                                - accepted[top : top + 64].astype(np.int16)
                            )
                        )
                    ),
                )
            evidence["resolved_image_frame_check"] = {
                "expected_rgba_sha256": _hash(expected.tobytes()),
                "observed_rgba_sha256": _hash(accepted.tobytes()),
                "max_byte_error": int(error),
                "tolerance": 0,
            }
            if error:
                _refuse(
                    "image.frame_mismatch",
                    "resolved typed image composition differs from independently calculated encoded-sRGB source-over",
                    stage="observation",
                )
        for row in evidence["items"]:
            if row["outcome"] == "painted":
                row["observed_frame_sha256"] = _hash(png)
                if row["kind"] == "text":
                    row["ink_observation"] = {
                        "scope": "unattributed internal frame; public return requires independent item witnesses"
                    }
        evidence.update(
            png_sha256=_hash(png),
            actual_resources=resource,
            device={
                "max_texture_dimension_2d": caps.max_texture_dimension_2d,
                "max_buffer_size": caps.max_buffer_size,
                "max_readback_size": caps.max_readback_size,
            },
            scratch_removed=True,
        )
        guard()
        # Ownership is cleared before each disposal call; uncertain handles are quarantined once.
        dispose_app, dispose_scene = app, scene
        app = scene = None
        _dispose(disposer, dispose_app, dispose_scene, keep, poison)
        guard()
        evidence["teardown"] = "app device wait/destroy, then scene destroy completed before return"
        return png, evidence
    finally:
        try:
            if n is not None and (app or scene):
                dispose_app, dispose_scene = app, scene
                app = scene = None
                _dispose(disposer, dispose_app, dispose_scene, keep, poison)
        finally:
            _FRAME_LOCK.release()


def _cleanup_scratch(temporary: tempfile.TemporaryDirectory[str] | None) -> None:
    if temporary is None:
        raise RuntimeError("scratch directory was never created")
    temporary.cleanup()


class _Scratch:
    """Explicit cleanup uncertainty poisons ownership; no implicit retry is relied upon."""

    def __init__(self, poison: Callable[[], object]) -> None:
        self.poison = poison
        self.temporary: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> str:
        try:
            self.temporary = tempfile.TemporaryDirectory(prefix="gsp-native-candidate-")
            return self.temporary.name
        except BaseException:
            self.poison()
            raise

    def __exit__(self, *exc: object) -> Literal[False]:
        try:
            _cleanup_scratch(self.temporary)
        except BaseException:
            finalizer = getattr(self.temporary, "_finalizer", None)
            if finalizer is not None:
                finalizer.detach()
            _SCRATCH_QUARANTINE.append(self.temporary)
            self.poison()
            raise
        return False


def _font_bounds() -> dict[str, Any]:
    """Read the byte-pinned sfnt global glyph box without a renderer or dependency."""
    data = regular_path().read_bytes()
    count = struct.unpack_from(">H", data, 4)[0]
    for i in range(count):
        tag, _, offset, size = struct.unpack_from(">4sIII", data, 12 + 16 * i)
        if tag == b"head":
            if size < 54 or offset + size > len(data):
                break
            em = struct.unpack_from(">H", data, offset + 18)[0]
            box = struct.unpack_from(">hhhh", data, offset + 36)
            if em and box[0] < box[2] and box[1] < box[3] and max(abs(v / em) for v in box) < 2:
                return {
                    "units_per_em": em,
                    "bbox_units": list(box),
                    "bbox_em": [v / em for v in box],
                }
            break
    _refuse("text.font_bounds", "unproven regular font extent", stage="readiness")


def _attribution_plan(composition: FigureCompositionV1, target: ResolvedCanvas) -> dict[str, Any]:
    core, items, reservation = _validate(composition, target)
    visible = [i for i in items if type(i) is core.FigureTextV1 and i.visible]
    if not visible:
        return {"visible_texts": 0}
    width, height = target.framebuffer_width, target.framebuffer_height
    area = width * height
    pads: dict[str, int] = {}
    padded_areas: list[int] = []
    for item in visible:
        pad = math.ceil(2 * core._points_to_physical(item.size_pt, target.output_dpi)) + 16
        pw, ph = width + 2 * pad, height + 2 * pad
        if max(pw, ph) > 16384 or pw * ph > 16_777_216:
            _refuse("text.witness_capacity", "padded native witness exceeds target bound", item.id)
        pads[item.id] = pad
        padded_areas.append(pw * ph)
    maximum_captured_pixels = 4 * (area * (1 + len(visible)) + sum(padded_areas))
    if maximum_captured_pixels > 268_435_456:
        _refuse("text.witness_work", "bounded cumulative native readback work exceeded")
    # All apps are serial. Retained reconstruction/occupancy, decoding, masks and metadata
    # coexist with at most one candidate and the maximum previous PNG/program snapshot.
    retained_metadata = 32 * 1024 * 1024
    combined_peak = reservation["estimated_peak_bytes"] + 5 * area + retained_metadata
    isolated_peak = (
        max(padded_areas) * 32 + 2048 * 2048 * 4 + 83_240_000 + 13 * area + retained_metadata
    )
    if max(combined_peak, isolated_peak) > 512 * 1024 * 1024:
        _refuse("text.witness_memory", "serial witness peak exceeds 512 MiB")
    return {
        "visible_texts": len(visible),
        "pads": pads,
        "max_apps": 2 * len(visible) + 1,
        "maximum_captured_pixels": maximum_captured_pixels,
        "maximum_captures": 4 * (2 * len(visible) + 1),
        "estimated_peak_bytes": max(combined_peak, isolated_peak),
        "maximum_packed_mask_bytes": 4_194_304,
    }


def can_render(
    composition: FigureCompositionV1, target: ResolvedCanvas
) -> Literal[True] | NativeDiagnostic:
    """Native-allocation/function-free readiness; observed text attribution is a later gate."""
    ready = _frame_readiness(composition, target)
    if ready is not True:
        return ready
    try:
        _attribution_plan(composition, target)
        return True
    except NativeRefusal as exc:
        return exc.diagnostic
    except (ValueError, TypeError, AttributeError, OSError) as exc:
        return NativeDiagnostic("invalid.or.unready", None, "admission", str(exc))


def _ink_bounds(mask: npt.NDArray[np.bool_]) -> list[int] | None:
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(rows) or not len(columns):
        return None
    return [int(columns[0]), int(rows[0]), int(columns[-1] + 1), int(rows[-1] + 1)]


def _masked_hash(pixels: npt.NDArray[np.uint8], mask: npt.NDArray[np.bool_]) -> str:
    digest = hashlib.sha256()
    for row, selected in zip(pixels, mask):
        digest.update(np.ascontiguousarray(row[selected]).tobytes())
    return digest.hexdigest()


def _witness_summary(evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "target": evidence["target"],
        "png_sha256": evidence["png_sha256"],
        "submissions": evidence["submissions"],
        "actual_resources": evidence["actual_resources"],
        "teardown": evidence["teardown"],
        "scratch_removed": evidence["scratch_removed"],
        "item": evidence["items"][0],
    }


def _complete_glyph_support(
    row: dict[str, Any],
    width: int,
    height: int,
    font: dict[str, Any],
    require_contained: bool = True,
) -> list[float]:
    x, y = row["physical_anchor"]
    size = row["physical_size_px"]
    advance = row["measurement"]["width_px"]
    horizontal = {"left": 0, "center": 0.5, "right": 1}[row["horizontal"]]
    atlas = row["atlas"]
    if atlas["em_px"] <= 0 or atlas["distance_range_px"] < 0:
        _refuse("text.witness_extent", "unknown atlas fringe", row["id"], "observation")
    fringe = size * atlas["distance_range_px"] / atlas["em_px"] + 2
    xmin, ymin, xmax, ymax = font["bbox_em"]
    bounds = [
        x - horizontal * advance + min(0, xmin) * size - fringe,
        y - max(0, ymax) * size - fringe,
        x + (1 - horizontal) * advance + max(0, xmax) * size + fringe,
        y - min(0, ymin) * size + fringe,
    ]
    if require_contained and (
        bounds[0] < 0 or bounds[1] < 0 or bounds[2] > width or bounds[3] > height
    ):
        _refuse(
            "text.witness_extent",
            "complete glyph support is outside padded native target",
            row["id"],
            "observation",
        )
    return bounds


def render_candidate(
    composition: FigureCompositionV1,
    target: ResolvedCanvas,
    *,
    check: Callable[[], object],
    poison: Callable[[], object],
) -> tuple[bytes, dict[str, Any]]:
    """Return only after serial item proofs, full-frame comparison and all native teardown.

    Each visible text requires contained, nonempty, disjoint own ink. Padded regions may
    overlap. Source pixels never feed native rendering. Mixed support remains closed.
    """
    if not callable(check) or not callable(poison):
        _refuse("internal.closure", "owner closures required")
    if not _LOCK.acquire(blocking=False):
        _refuse("owner.busy", "concurrent/reentrant native consumer")
    poisoned = False

    def poison_once() -> None:
        nonlocal poisoned
        if not poisoned:
            poisoned = True
            poison()

    try:
        ready = can_render(composition, target)
        if ready is not True:
            raise NativeRefusal(ready)
        plan = _attribution_plan(composition, target)
        if not plan["visible_texts"]:
            return _render_frame(composition, target, check=check, poison=poison_once)
        core, _ = _core()
        owned = _copy(composition)
        original_digest = _digest((composition, target))
        owned_digest = _digest((owned, target))

        def guard() -> None:
            check()
            _validate(composition, target)
            _validate(owned, target)
            if (
                _digest((composition, target)) != original_digest
                or _digest((owned, target)) != owned_digest
            ):
                _refuse(
                    "graph.changed",
                    "caller/owned graph changed during item attribution",
                    stage="observation",
                )

        guard()
        font = _font_bounds()
        width, height = target.framebuffer_width, target.framebuffer_height
        background = np.array(
            [round(c * 255) for c in owned.program.background_rgba], dtype=np.uint8
        )
        reconstructed = np.empty((height, width, 4), dtype=np.uint8)
        reconstructed[:] = background
        occupied = np.zeros((height, width), dtype=bool)
        proofs: dict[str, dict[str, Any]] = {}
        packed_total = 0
        for item in core._paint_order(owned.program):
            if not item.visible:
                continue
            guard()
            single = replace(item, ordinal=0)
            solo = replace(owned, program=replace(owned.program, items=(single,)))
            solo_png, solo_evidence = _render_frame(solo, target, check=guard, poison=poison_once)
            solo_pixels = decode(solo_png, target)
            del solo_png
            solo_mask = np.any(solo_pixels != background, axis=2)
            bounds = _ink_bounds(solo_mask)
            if bounds is None:
                _refuse(
                    "text.own_ink_missing",
                    "isolated item has no visible own ink",
                    item.id,
                    "observation",
                )
            support_original = _complete_glyph_support(
                solo_evidence["items"][0], width, height, font, require_contained=False
            )
            original_guard = (
                support_original[0] >= 2
                and support_original[1] >= 2
                and support_original[2] <= width - 2
                and support_original[3] <= height - 2
            )
            if original_guard:
                # The actual target itself contains the complete font/atlas support plus
                # a positive guard. A second fresh app preserves every clip-space operation.
                pad = 0
                pw, ph = width, height
                padded, padded_target = solo, target
                containment_mode = "original-target complete-support margin"
            else:
                pad = max(
                    16,
                    math.ceil(
                        max(
                            0,
                            -support_original[0],
                            -support_original[1],
                            support_original[2] - width,
                            support_original[3] - height,
                        )
                    )
                    + 2,
                )
                if pad > plan["pads"][item.id]:
                    _refuse(
                        "text.witness_extent",
                        "complete isolated glyph support exceeds bounded padding",
                        item.id,
                        "observation",
                    )
                pw, ph = width + 2 * pad, height + 2 * pad
                x, y = core._fraction_to_physical(item.anchor, width, height)
                padded_item = replace(single, anchor=((x + pad) / pw, 1 - (y + pad) / ph))
                canvas = core.FigureCanvasV1(pw, ph, target.output_dpi)
                padded = replace(
                    solo, program=replace(solo.program, canvas=canvas, items=(padded_item,))
                )
                padded_target = core._resolve_target(canvas, target.output_dpi, 1.0)
                containment_mode = "expanded-target native support guard"
            padded_png, padded_evidence = _render_frame(
                padded, padded_target, check=guard, poison=poison_once
            )
            padded_pixels = decode(padded_png, padded_target)
            del padded_png
            sr, pr = solo_evidence["items"][0], padded_evidence["items"][0]
            for key in [
                "measurement",
                "physical_size_px",
                "font_sha256",
                "code_points",
                "material_rgba8",
                "horizontal",
                "vertical",
            ]:
                if sr[key] != pr[key]:
                    _refuse(
                        "text.witness_placement",
                        "isolated and padded metrics/material differ",
                        item.id,
                        "observation",
                    )
            for key in ["physical_anchor", "submitted_position_f32"]:
                if max(abs(pr[key][i] - sr[key][i] - pad) for i in range(2)) > 1 / 64:
                    _refuse(
                        "text.witness_phase",
                        "padded placement changed physical subpixel phase",
                        item.id,
                        "observation",
                    )
            support = _complete_glyph_support(pr, pw, ph, font)
            if support[0] < 2 or support[1] < 2 or support[2] > pw - 2 or support[3] > ph - 2:
                _refuse(
                    "text.witness_extent",
                    "complete support lacks positive two-pixel guard",
                    item.id,
                    "observation",
                )
            # Exact padding/interior proof: no glyph pixels may be silently clipped by either target.
            padded_mask = np.any(padded_pixels != background, axis=2)
            outer = padded_mask.copy()
            outer[pad : pad + height, pad : pad + width] = False
            if outer.any():
                _refuse(
                    "text.clipped_ink",
                    "independent padded witness reveals ink outside the candidate target",
                    item.id,
                    "observation",
                )
            if not np.array_equal(
                padded_pixels[pad : pad + height, pad : pad + width], solo_pixels
            ):
                _refuse(
                    "text.witness_pixels",
                    "isolated and padded native pixels differ",
                    item.id,
                    "observation",
                )
            left, t, r, b = bounds
            local_mask = solo_mask[t:b, left:r]
            if np.any(occupied[t:b, left:r] & local_mask):
                _refuse(
                    "text.ink_overlap",
                    "actual item ink overlaps an earlier item",
                    item.id,
                    "observation",
                )
            packed = np.packbits(local_mask.reshape(-1), bitorder="little").tobytes()
            packed_total += len(packed)
            if packed_total > plan["maximum_packed_mask_bytes"]:
                _refuse(
                    "text.witness_masks",
                    "retained mask byte budget exceeded",
                    item.id,
                    "observation",
                )
            own_hash = _masked_hash(solo_pixels[t:b, left:r], local_mask)
            region = reconstructed[t:b, left:r]
            region[local_mask] = solo_pixels[t:b, left:r][local_mask]
            occupied[t:b, left:r] |= local_mask
            proofs[item.id] = {
                "item_ink_bbox": bounds,
                "item_ink_pixels": int(local_mask.sum()),
                "item_ink_sha256": own_hash,
                "item_ink_mask_b64": base64.b64encode(packed).decode("ascii"),
                "item_ink_mask_sha256": _hash(packed),
                "item_ink_mask_shape": [b - t, r - left],
                "isolated_readback_sha256": [s["png_sha256"] for s in solo_evidence["submissions"]],
                "padded_readback_sha256": [s["png_sha256"] for s in padded_evidence["submissions"]],
                "isolated_native": _witness_summary(solo_evidence),
                "padded_native": {
                    "containment_mode": containment_mode,
                    **_witness_summary(padded_evidence),
                },
                "padded_support_bounds": support,
                "witness_padding_px": pad,
                "ink_observation": {
                    "scope": "independent contained/disjoint item mask",
                    "bounds": bounds,
                    "nonbackground_pixels": int(local_mask.sum()),
                    "sha256": own_hash,
                },
            }
            guard()
            del solo_pixels, solo_mask, padded_pixels, padded_mask, outer, local_mask
        guard()
        png, evidence = _render_frame(owned, target, check=guard, poison=poison_once)
        actual = decode(png, target)
        if not np.array_equal(actual, reconstructed):
            _refuse(
                "text.frame_reconstruction",
                "combined frame differs from disjoint isolated item reconstruction",
                stage="observation",
            )
        for row in evidence["items"]:
            if row["outcome"] == "hidden":
                continue
            proof = proofs[row["id"]]
            solo_row = proof["isolated_native"]["item"]
            for key in [
                "physical_anchor",
                "submitted_position_f32",
                "physical_size_px",
                "measurement",
                "code_points",
                "material_rgba8",
                "font_sha256",
            ]:
                if row[key] != solo_row[key]:
                    _refuse(
                        "text.witness_placement",
                        "combined item differs from isolated native realization",
                        row["id"],
                        "observation",
                    )
            row.update(proof)
            row["outcome"] = "painted"
        evidence["text_attribution"] = {
            "policy": "nonempty fully contained disjoint per-item native ink; exact frame reconstruction",
            "font_global_bounds": font,
            "budget": plan,
            "packed_mask_bytes": packed_total,
            "reconstructed_rgba_sha256": _hash(reconstructed.tobytes()),
            "observed_rgba_sha256": _hash(actual.tobytes()),
            "tolerance": 0,
            "all_witness_apps_retired": True,
        }
        guard()
        return png, evidence
    finally:
        _LOCK.release()
