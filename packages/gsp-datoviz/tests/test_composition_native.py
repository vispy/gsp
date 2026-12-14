"""Private consumer acceptance/adverse controls; run under the GPU lease only."""

import ctypes as C
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import threading
import numpy as np
import pytest

import os

Image = pytest.importorskip("PIL.Image")

if "GSP_COMPOSITION_EVIDENCE_DIR" not in os.environ:
    pytest.skip(
        "explicit GPU-leased installed-wheel composition gate only", allow_module_level=True
    )
HERE = Path(os.environ["GSP_COMPOSITION_EVIDENCE_DIR"])
HERE.mkdir(parents=True, exist_ok=True)
(HERE / "receipts").mkdir(exist_ok=True)
discovery = pytest.importorskip("gsp._composition.discovery")
if not hasattr(discovery, "pin_dependency"):
    pytest.skip("checked installed dependency authority unavailable", allow_module_level=True)
pin_dependency = discovery.pin_dependency

pin_dependency("datoviz")
import gsp.protocol.figure_composition as core  # noqa: E402
from gsp_datoviz import _composition_native as consumer  # noqa: E402


def _isolated(function):
    """Poison tests run in a fresh interpreter inheriting the caller's GPU lease."""
    import functools
    import subprocess
    import sys

    @functools.wraps(function)
    def run(*args, **kwargs):
        if os.environ.get("GSP_NATIVE_ISOLATED_CASE") == function.__name__:
            return function(*args, **kwargs)
        environment = dict(os.environ, GSP_NATIVE_ISOLATED_CASE=function.__name__)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                str(Path(__file__).resolve()) + "::" + function.__name__,
                "-q",
                "--import-mode=importlib",
                "--override-ini=addopts=",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    return run


def text(id="t", ordinal=0, string="gy −10", visible=True, **kw):
    return core.FigureTextV1(
        id,
        kw.get("z", 0),
        ordinal,
        visible,
        kw.get("anchor", (0.2, 0.6)),
        string,
        core.Markup.PLAIN,
        core.Font.DEJAVU_SANS_REGULAR,
        kw.get("size", 18),
        core.Horizontal.LEFT,
        core.Vertical.BASELINE,
        (0.0, 0.0, 0.0, 1.0),
    )


def image(id="im", ordinal=0, visible=True, origin=core.Origin.UPPER, x=10, y=20, pixels=None, z=0):
    if pixels is None:
        pixels = np.array(
            [[[255, 0, 0, 255], [0, 255, 0, 255]], [[0, 0, 255, 255], [255, 255, 0, 255]]],
            dtype=np.uint8,
        )
    return core.FigureImageV1(id, z, ordinal, visible, x, y, origin, pixels)


def comp(*items):
    return core.FigureCompositionV1(
        core.FigureProgramV1(
            "private", 0, core.FigureCanvasV1(240, 160, 100), (1, 1, 1, 1), tuple(items)
        ),
        None,
    )


def target(c, dpi=100):
    return core._resolve_target(c.program.canvas, dpi, 1.0)


def render(c, t=None, check=lambda: None, poison=lambda: None):
    return consumer.render_candidate(c, target(c) if t is None else t, check=check, poison=poison)


def save(name, png, e):
    (HERE / "receipts" / f"{name}.png").write_bytes(png)
    (HERE / "receipts" / f"{name}.json").write_text(json.dumps(e, indent=2) + "\n")


def test_image_real_uploads_orientation_hidden_empty():
    c = comp(
        image("upper", 0),
        image("hidden", 1, visible=False),
        image("lower", 2, origin=core.Origin.LOWER, x=-1, y=1),
        image("empty", 3, x=-1000),
    )
    assert consumer.can_render(c, target(c)) is True
    png, e = render(c)
    save("images", png, e)
    assert [r["outcome"] for r in e["items"]] == ["painted", "hidden", "painted", "empty-clip"]
    assert e["items"][0]["visible_edges"] == [10, 138, 12, 140]
    assert e["items"][2]["visible_edges"] == [0, 157, 1, 159]
    assert e["items"][0]["submitted_pointer_sha256"] == e["items"][0]["expected_upload_sha256"]
    a = np.array(Image.open(io.BytesIO(png)))
    assert tuple(a[138, 10]) == (255, 0, 0, 255)
    assert tuple(a[157, 0]) == (255, 255, 0, 255)
    assert tuple(a[158, 0]) == (0, 255, 0, 255)
    assert [r["serial_after"] - r["serial_before"] for r in e["submissions"]] == [1, 1]
    assert e["submissions"][0]["png_sha256"] == e["submissions"][1]["png_sha256"]
    assert not list((HERE / "receipts").glob("native-candidate-*"))


def test_text_real_metrics_dpi_glyphs():
    c = comp(text(), text("right", 1, string="-10", anchor=(0.7, 0.3)))
    c = replace(c, program=replace(c.program, canvas=core.FigureCanvasV1(300, 200, 100)))
    for dpi in [72, 144]:
        png, e = render(c, target(c, dpi))
        save("text-" + str(dpi), png, e)
        assert e["frame_ink"]["nonbackground_pixels"] > 0
        assert all(
            r["atlas"]["missing_glyph_count"] == 0 and r["atlas"]["glyph_count"] > 0
            for r in e["items"]
        )
        assert all(r["measurement"]["width_px"] > 0 for r in e["items"])
        assert e["items"][0]["physical_size_px"] == pytest.approx(18 * dpi / 72)


@_isolated
def test_all_readiness_rejections_do_not_call_native(monkeypatch):
    # No native function (not merely no context) is touched by readiness.
    n = consumer._runtime()

    def forbidden(*args):
        raise AssertionError("native function called during readiness")

    for name, _, _ in consumer._ABI_SIGNATURES:
        monkeypatch.setattr(n.raw, name, forbidden)
    c = comp(image())
    result = consumer.can_render(c, target(c))
    assert isinstance(result, consumer.NativeDiagnostic) and result.code in {
        "runtime.symbol",
        "runtime.authority",
    }


@pytest.mark.parametrize("count", [16, 17])
def test_item_ceiling(count):
    c = comp(*(image("i" + str(i), i) for i in range(count)))
    ready = consumer.can_render(c, target(c))
    assert (ready is True) == (count == 16)
    if count == 16:
        png, e = render(c)
        save("sixteen-images", png, e)
        assert len(e["items"]) == 16


@pytest.mark.parametrize("length", [1024, 1025])
def test_aggregate_utf8(length):
    parts = [text("a", 0, string="x" * 512), text("b", 1, string="x" * (length - 512))]
    c = comp(*parts)
    ready = consumer.can_render(c, target(c))
    assert (ready is True) == (length == 1024)


def test_multibyte_hidden_clipped_counted():
    c = comp(text(string="−" * 341), text("hidden", 1, string="−", visible=False))
    r = consumer.can_render(c, target(c))
    assert isinstance(r, consumer.NativeDiagnostic) and r.code == "budget.aggregate"


@pytest.mark.parametrize("pixels", [4_000_000, 4_000_001])
def test_original_pixel_ceiling_even_empty(pixels):
    # The prime excess is split to keep each side in the core's 8192 limit.
    items = [image(pixels=np.zeros((2000, 2000, 4), dtype="uint8"), x=-10000)]
    if pixels > 4_000_000:
        items.append(image("extra", 1, visible=False, pixels=np.zeros((1, 1, 4), dtype="uint8")))
    c = comp(*items)
    ready = consumer.can_render(c, target(c))
    assert (ready is True) == (pixels == 4_000_000)


def test_mixed_target_font_and_text_refusals(monkeypatch):
    c = comp(text(), image("im", 1))
    assert consumer.can_render(c, target(c)).code == "profile.mixed"
    c = comp(text())
    assert isinstance(
        consumer.can_render(c, replace(target(c), device_scale_x=2)), consumer.NativeDiagnostic
    )
    assert isinstance(
        consumer.can_render(comp(text(string="α")), target(c)), consumer.NativeDiagnostic
    )

    def missing():
        consumer._refuse("asset.font", "injected missing face", stage="readiness")

    monkeypatch.setattr(consumer, "_installed_assets", missing)
    assert isinstance(consumer.can_render(c, target(c)), consumer.NativeDiagnostic)


def test_check_failure_cleans_and_does_not_return(monkeypatch):
    c = comp(image())
    calls = []
    poison = []

    def check():
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("owner state changed")

    with pytest.raises(RuntimeError, match="owner state changed"):
        render(c, check=check, poison=lambda: poison.append(1))
    assert not poison
    assert not list((HERE / "receipts").glob("native-candidate-*"))
    assert render(c)[0].startswith(b"\x89PNG")


def test_caller_mutation_during_observation_refuses():
    c = comp(image())
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 3:
            object.__setattr__(c.program.items[0], "x_px", 11)

    with pytest.raises(consumer.NativeRefusal, match="graph.changed"):
        render(c, check=check)


def test_upload_failure_unwinds(monkeypatch):
    c = comp(image())
    original_ok = consumer._ok

    def reject(result, operation, item=None):
        if operation == "field upload":
            raise RuntimeError("injected upload rejection")
        return original_ok(result, operation, item)

    monkeypatch.setattr(consumer, "_ok", reject)
    with pytest.raises(RuntimeError, match="injected upload rejection"):
        render(c)


def test_noop_submission_is_not_second_frame(monkeypatch):
    c = comp(image())
    real = consumer._runtime()

    # Keep identity checks intact; inject at an owner-private runtime boundary after readiness.
    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        def dvz_view_render_once(self, view):
            return 0

    original_runtime = consumer._runtime
    calls = []

    def runtime():
        calls.append(1)
        return original_runtime() if len(calls) == 1 else Proxy()

    monkeypatch.setattr(consumer, "_runtime", runtime)
    with pytest.raises(consumer.NativeRefusal, match="frame.submission"):
        render(c)


def test_reentry_is_refused():
    c = comp(image())
    seen = []

    def check():
        if not seen:
            with pytest.raises(consumer.NativeRefusal, match="owner.busy"):
                render(c)
            seen.append(True)

    assert render(c, check=check)[0].startswith(b"\x89PNG") and seen


def test_uncertain_teardown_poison_once_and_quarantine(monkeypatch):
    c = comp(image())
    real = consumer._runtime()
    calls = []
    poison = []

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        def dvz_app_destroy(self, app):
            calls.append("app")
            raise RuntimeError("uncertain teardown")

    original = consumer._runtime
    hits = []

    def runtime():
        hits.append(1)
        return original() if len(hits) == 1 else Proxy()

    monkeypatch.setattr(consumer, "_runtime", runtime)
    with pytest.raises(RuntimeError, match="uncertain teardown"):
        render(c, poison=lambda: poison.append(1))
    assert poison == [1] and calls == ["app"]
    # Injection failed before native destruction; the test alone can dispose known-live handles.
    _, app, scene, keep = consumer._QUARANTINE.pop()
    real.dvz_app_destroy(app)
    real.dvz_scene_destroy(scene)


def test_target_restored_boolean_refused():
    c = comp(image())
    t = replace(target(c), device_scale_x=True)
    assert consumer.can_render(c, t).code == "target.mismatch"


@_isolated
def test_signature_type_tampering_refused(monkeypatch):
    n = consumer._runtime()
    original = n.raw.dvz_scene.argtypes
    n.raw.dvz_scene.argtypes = [C.c_int]
    try:
        assert consumer.can_render(comp(image()), target(comp(image()))).code in {
            "runtime.signature",
            "runtime.authority",
        }
    finally:
        n.raw.dvz_scene.argtypes = original


def test_owner_thread_check_precedes_allocation():
    c = comp(image())
    owner = threading.get_ident()
    observed = []

    def check():
        if threading.get_ident() != owner:
            raise RuntimeError("wrong owner thread")

    def worker():
        try:
            render(c, check=check)
        except RuntimeError as e:
            observed.append(str(e))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert len(observed) == 1
    assert observed[0] == "wrong owner thread" or "runtime.authority" in observed[0]


@pytest.mark.parametrize("alpha", [0, 128, 204])
def test_image_overlaps_ties_source_over(alpha):
    p = np.tile(np.array([0, 0, 255, alpha], dtype="uint8"), (8, 10, 1))
    q = np.tile(np.array([255, 0, 0, alpha], dtype="uint8"), (8, 10, 1))
    c = comp(image("blue", 0, pixels=p, x=-2, y=1), image("red", 1, pixels=q, x=2, y=3))
    png, e = render(c)
    save("overlap-" + str(alpha), png, e)
    assert e["resolved_image_frame_check"]["max_byte_error"] == 0
    assert [r["id"] for r in e["items"]] == ["blue", "red"]


def test_four_nonmatching_frames_refuse_and_cleanup(monkeypatch):
    c = comp(image())
    real = consumer._runtime()
    hits = []

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        def dvz_view_capture_png(self, view, path):
            result = real.dvz_view_capture_png(view, path)
            p = Path(path.decode())
            a = np.array(Image.open(p))
            a[0, 0, 0] = len(hits)
            Image.fromarray(a).save(p)
            hits.append(1)
            return result

    original = consumer._runtime
    calls = []

    def runtime():
        calls.append(1)
        return original() if len(calls) == 1 else Proxy()

    monkeypatch.setattr(consumer, "_runtime", runtime)
    with pytest.raises(consumer.NativeRefusal, match="frame.nonconvergent"):
        render(c)
    assert len(hits) == 4 and not list((HERE / "receipts").glob("native-candidate-*"))


def test_failed_atlas_admission_cleans(monkeypatch):
    c = comp(text())
    real = consumer._runtime()

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        def dvz_font_atlas_ensure_string(self, *args):
            return False

    original = consumer._runtime
    calls = []

    def runtime():
        calls.append(1)
        return original() if len(calls) == 1 else Proxy()

    monkeypatch.setattr(consumer, "_runtime", runtime)
    with pytest.raises(consumer.NativeRefusal, match="text.atlas"):
        render(c)


def test_constrained_device_refuses_before_upload(monkeypatch):
    c = comp(image())
    real = consumer._runtime()

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        def dvz_view_capabilities(self, view, caps):
            result = real.dvz_view_capabilities(view, caps)
            C.cast(
                caps, C.POINTER(real.DvzCapabilitySnapshot)
            ).contents.max_texture_dimension_2d = 1
            return result

    original = consumer._runtime
    calls = []

    def runtime():
        calls.append(1)
        return original() if len(calls) == 1 else Proxy()

    monkeypatch.setattr(consumer, "_runtime", runtime)
    with pytest.raises(consumer.NativeRefusal, match="device.target"):
        render(c)


def test_horizontal_alignment_and_measured_center():
    c = comp(
        *(
            replace(
                text("t" + str(i), i, string="gy", anchor=(x, 0.5)),
                horizontal=h,
                vertical=core.Vertical.CENTER,
            )
            for i, (x, h) in enumerate(
                [
                    (0.1, core.Horizontal.LEFT),
                    (0.5, core.Horizontal.CENTER),
                    (0.9, core.Horizontal.RIGHT),
                ]
            )
        )
    )
    png, e = render(c)
    save("text-align-center", png, e)
    a = np.array(Image.open(io.BytesIO(png)))
    bounds = []
    for i, (left, r) in enumerate([(0, 80), (80, 160), (160, 240)]):
        y, x = np.where(np.any(a[:, left:r, :3] < 128, axis=2))
        assert len(x)
        bounds.append(
            [int(x.min() + left), int(y.min()), int(x.max() + left + 1), int(y.max() + 1)]
        )
        row = e["items"][i]
        m = row["measurement"]
        expected = 80 + (m["box_ascent_px"] - m["box_descent_px"]) / 2
        assert abs(row["physical_anchor"][1] - expected) < 1e-8
        assert max(row["position_error_px"]) <= 1 / 64
    assert bounds[0][1::2] == bounds[1][1::2] == bounds[2][1::2]
    advance = e["items"][0]["measurement"]["width_px"]
    for i in [1, 2]:
        assert abs((bounds[i][0] - bounds[i - 1][0]) - (96 - advance / 2)) <= 1


@pytest.mark.parametrize("size", [1e-50, 1e-30, 1e-8])
def test_retained_text_collapse_refuses_without_minimum(size):
    c = comp(text(size=size))
    ready = consumer.can_render(c, target(c))
    assert isinstance(ready, consumer.NativeDiagnostic) and ready.code == "text.collapsed_length"
    with pytest.raises(consumer.NativeRefusal, match="text.collapsed_length"):
        render(c)


def test_loaded_core_function_identity_refused(monkeypatch):
    c = comp(image())
    t = target(c)
    monkeypatch.setattr(core, "_image_clip", lambda *args: None)
    result = consumer.can_render(c, t)
    assert isinstance(result, consumer.NativeDiagnostic) and result.code == "core.code_identity"


def _check_attributed(png, evidence):
    import base64

    pixels = np.array(Image.open(io.BytesIO(png)))
    occupied = np.zeros(pixels.shape[:2], dtype=bool)
    reconstructed = np.empty_like(pixels)
    reconstructed[:] = evidence["background_rgba8"]
    for row in evidence["items"]:
        if row["outcome"] == "hidden":
            continue
        left, t, r, b = row["item_ink_bbox"]
        h, w = row["item_ink_mask_shape"]
        assert [h, w] == [b - t, r - left]
        packed = base64.b64decode(row["item_ink_mask_b64"], validate=True)
        assert hashlib.sha256(packed).hexdigest() == row["item_ink_mask_sha256"]
        mask = (
            np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little", count=h * w)
            .reshape(h, w)
            .astype(bool)
        )
        assert int(mask.sum()) == row["item_ink_pixels"] > 0
        assert consumer._ink_bounds(mask) == [0, 0, w, h]
        assert not np.any(occupied[t:b, left:r] & mask)
        occupied[t:b, left:r] |= mask
        assert consumer._masked_hash(pixels[t:b, left:r], mask) == row["item_ink_sha256"]
        reconstructed[t:b, left:r][mask] = pixels[t:b, left:r][mask]
        for name in ["isolated_readback_sha256", "padded_readback_sha256"]:
            hashes = row[name]
            assert 2 <= len(hashes) <= 4 and hashes[-1] == hashes[-2]
        assert row["ink_observation"]["nonbackground_pixels"] == row["item_ink_pixels"]
        assert row["isolated_native"]["scratch_removed"] and row["padded_native"]["scratch_removed"]
        if row["witness_padding_px"] == 0:
            assert (
                row["padded_native"]["containment_mode"]
                == "original-target complete-support margin"
            )
            assert row["padded_native"]["target"] == evidence["target"]
            bounds = row["padded_support_bounds"]
            assert min(bounds[:2]) >= 2
            assert bounds[2] <= pixels.shape[1] - 2 and bounds[3] <= pixels.shape[0] - 2
    assert np.array_equal(reconstructed, pixels)
    proof = evidence["text_attribution"]
    assert proof["reconstructed_rgba_sha256"] == proof["observed_rgba_sha256"]
    assert proof["all_witness_apps_retired"] and proof["tolerance"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_review_offscreen_B_cannot_borrow_H(reverse):
    h = text("inside", 0, string="H", anchor=(0.94, 0.5), size=18)
    b = text("outside", 1, string="B", anchor=(1.007, 0.5), size=18)
    if reverse:
        h = replace(h, ordinal=1)
        b = replace(b, ordinal=0)
    items = (b, h) if reverse else (h, b)
    c = comp(*items)
    c = replace(c, program=replace(c.program, canvas=core.FigureCanvasV1(300, 200, 100)))
    with pytest.raises(consumer.NativeRefusal, match="text.own_ink_missing"):
        render(c)
    solo = replace(c, program=replace(c.program, items=(replace(h, ordinal=0),)))
    png, e = render(solo)
    save("review-H-" + str(reverse), png, e)
    _check_attributed(png, e)
    outside = replace(c, program=replace(c.program, items=(replace(b, ordinal=0),)))
    with pytest.raises(consumer.NativeRefusal, match="text.own_ink_missing"):
        render(outside)


def test_partly_clipped_text_is_refused():
    c = comp(text(string="H", anchor=(0.96, 0.5)))
    with pytest.raises(consumer.NativeRefusal, match="text.(clipped_ink|witness_extent)"):
        render(c)


def test_actual_overlap_refused():
    c = comp(text("a", 0, string="H"), text("b", 1, string="H"))
    with pytest.raises(consumer.NativeRefusal, match="text.ink_overlap"):
        render(c)


def test_repeated_disjoint_labels_with_intersecting_padded_regions():
    c = comp(
        text("a", 0, string="H", anchor=(0.4, 0.5)), text("b", 1, string="H", anchor=(0.49, 0.5))
    )
    png, e = render(c)
    save("disjoint-padded-overlap", png, e)
    _check_attributed(png, e)
    boxes = []
    for row in e["items"]:
        pad = row["witness_padding_px"]
        boxes.append([v - pad for v in row["padded_support_bounds"]])
    assert max(boxes[0][0], boxes[1][0]) < min(boxes[0][2], boxes[1][2])
    assert max(boxes[0][1], boxes[1][1]) < min(boxes[0][3], boxes[1][3])


def test_missing_own_item_only_in_combined_native_frame_refuses(monkeypatch):
    c = comp(
        text("a", 0, string="H", anchor=(0.3, 0.5)), text("b", 1, string="B", anchor=(0.6, 0.5))
    )
    real = consumer._render_frame

    def missing(composition, target, **kwargs):
        if len(composition.program.items) > 1:
            # Native fault injection: the composite executes only its first text. Each
            # independent witness still executes the actual requested item and geometry.
            composition = replace(
                composition,
                program=replace(composition.program, items=composition.program.items[:1]),
            )
        return real(composition, target, **kwargs)

    monkeypatch.setattr(consumer, "_render_frame", missing)
    with pytest.raises(consumer.NativeRefusal, match="text.frame_reconstruction"):
        render(c)


@pytest.mark.parametrize(
    "kind", ["whitespace", "zero-alpha", "same-background", "quantized-background"]
)
def test_unobservable_label_semantics_refuse_without_allocating(kind, monkeypatch):
    item = text()
    if kind == "whitespace":
        item = replace(item, text="   ")
    if kind == "zero-alpha":
        item = replace(item, rgba=(0, 0, 0, 0))
    if kind == "same-background":
        item = replace(item, rgba=(1, 1, 1, 1))
    if kind == "quantized-background":
        item = replace(item, rgba=(0.9999, 0.9999, 0.9999, 1))
    c = comp(item)
    monkeypatch.setattr(
        consumer, "_render_frame", lambda *a, **k: pytest.fail("native allocation path reached")
    )
    ready = consumer.can_render(c, target(c))
    assert isinstance(ready, consumer.NativeDiagnostic)
    with pytest.raises(consumer.NativeRefusal):
        render(c)


@pytest.mark.parametrize("dpi", [100, 150])
def test_two_ordinary_four_label_layouts(dpi):
    items = [
        text("unicode-caption", 0, string="Unicode minus:", anchor=(0.15, 0.6), size=20),
        replace(
            text("unicode-value", 1, string="−1", anchor=(0.85, 0.6), size=20),
            horizontal=core.Horizontal.RIGHT,
        ),
        text("ascii-caption", 2, string="ASCII hyphen:", anchor=(0.15, 0.3), size=20),
        replace(
            text("ascii-value", 3, string="-1", anchor=(0.85, 0.3), size=20),
            horizontal=core.Horizontal.RIGHT,
        ),
    ]
    c = comp(*items)
    c = replace(c, program=replace(c.program, canvas=core.FigureCanvasV1(400, 200, 100)))
    png, e = render(c, target(c, dpi))
    save("four-labels-" + str(dpi), png, e)
    _check_attributed(png, e)
    assert (
        len(e["items"]) == 4
        and e["target"]["width"] == 4 * dpi
        and e["target"]["height"] == 2 * dpi
    )
    assert e["text_attribution"]["budget"]["max_apps"] == 9


@pytest.mark.parametrize(
    "dimensions,count,code",
    [((4000, 2000), 4, "text.witness_work"), ((4200, 2100), 1, "text.witness_memory")],
)
def test_witness_work_and_retained_memory_bounded(dimensions, count, code):
    c = comp(*(text("t" + str(i), i) for i in range(count)))
    c = replace(c, program=replace(c.program, canvas=core.FigureCanvasV1(*dimensions, 100)))
    ready = consumer.can_render(c, target(c))
    assert isinstance(ready, consumer.NativeDiagnostic) and ready.code == code


def test_scratch_cleanup_uncertainty_poisons_once(monkeypatch):
    c = comp(text())
    real = consumer._cleanup_scratch
    poison = []

    def uncertain(temporary):
        real(temporary)
        raise RuntimeError("injected cleanup uncertainty")

    monkeypatch.setattr(consumer, "_cleanup_scratch", uncertain)
    with pytest.raises(RuntimeError, match="cleanup uncertainty"):
        render(c, poison=lambda: poison.append(1))
    assert poison == [1] and consumer._SCRATCH_QUARANTINE
    assert not list((HERE / "receipts").glob("native-candidate-*"))
    consumer._SCRATCH_QUARANTINE.clear()  # injected failure followed actual completed cleanup


def test_own_isolated_noop_cannot_use_another_label(monkeypatch):
    c = comp(text("a", 0, string="H"), text("b", 1, string="B", anchor=(0.6, 0.5)))
    real = consumer._text

    def omitted(n, scene, panel, item, target, keep, row):
        if item.id == "b":
            # Real native empty-string text has no glyph contribution; neighboring H exists
            # only in the eventual composite, never inside this item's isolated witness.
            item = replace(item, text=" ")
        return real(n, scene, panel, item, target, keep, row)

    monkeypatch.setattr(consumer, "_text", omitted)
    with pytest.raises(consumer.NativeRefusal, match="text.(own_ink_missing|collapsed_extent)"):
        render(c)


# Authored strict decoding and installed-resource adverse controls.
def _png(array, mode=0):
    import struct
    import zlib

    def chunk(kind, value):
        return (
            struct.pack(">I", len(value))
            + kind
            + value
            + struct.pack(">I", zlib.crc32(kind + value))
        )

    height, width, _ = array.shape
    raw = bytearray()
    previous = bytes(width * 4)
    for row in array.reshape(height, width * 4):
        source = bytes(row)
        raw.append(mode)
        for i, value in enumerate(source):
            a = source[i - 4] if i >= 4 else 0
            b = previous[i]
            c = previous[i - 4] if i >= 4 else 0
            if mode == 0:
                predictor = 0
            elif mode == 1:
                predictor = a
            elif mode == 2:
                predictor = b
            elif mode == 3:
                predictor = (a + b) // 2
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                predictor = a if pa <= pb and pa <= pc else b if pb <= pc else c
            raw.append((value - predictor) & 255)
        previous = source
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize("mode", range(5))
def test_decoder_exact_filters_owned_immutable(mode):
    c = comp(image())
    t = replace(target(c), framebuffer_width=4, framebuffer_height=3)
    a = np.arange(48, dtype=np.uint8).reshape(3, 4, 4)
    a[:, :, 3] = 255
    decoded = consumer.decode(_png(a, mode), t)
    assert np.array_equal(decoded, a) and decoded.flags.c_contiguous
    with pytest.raises(ValueError):
        decoded.setflags(write=True)
    a[:] = 0
    assert decoded[0, 0, 3] == 255


@pytest.mark.parametrize(
    "kind",
    ["signature", "crc", "truncated", "trailing", "shape", "alpha", "format", "compressed-excess"],
)
def test_decoder_refuses_malformed_before_comparison(kind):
    import struct
    import zlib

    c = comp(image())
    t = replace(target(c), framebuffer_width=4, framebuffer_height=3)
    a = np.zeros((3, 4, 4), dtype=np.uint8)
    a[:, :, 3] = 255
    data = _png(a)
    if kind == "signature":
        data = b"x" + data[1:]
    elif kind == "crc":
        data = data[:30] + bytes([data[30] ^ 1]) + data[31:]
    elif kind == "truncated":
        data = data[:-1]
    elif kind == "trailing":
        data += b"x"
    elif kind == "shape":
        t = replace(t, framebuffer_width=5)
    elif kind == "alpha":
        a[0, 0, 3] = 254
        data = _png(a)
    elif kind == "format":
        header = struct.pack(">IIBBBBB", 4, 3, 16, 6, 0, 0, 0)
        data = data[:16] + header + struct.pack(">I", zlib.crc32(b"IHDR" + header)) + data[33:]
    else:
        start = data.index(b"IDAT")
        payload = zlib.compress(bytes(10000))
        data = (
            data[: start - 4]
            + struct.pack(">I", len(payload))
            + b"IDAT"
            + payload
            + struct.pack(">I", zlib.crc32(b"IDAT" + payload))
            + data[-12:]
        )
    with pytest.raises(consumer.NativeRefusal, match="png."):
        consumer.decode(data, t)


@_isolated
def test_readiness_optional_dependency_missing_no_native(monkeypatch):
    original = consumer.metadata.distributions
    monkeypatch.setattr(
        consumer.metadata,
        "distributions",
        lambda *, name: [] if name == "Pillow" else original(name=name),
    )
    monkeypatch.setattr(consumer, "_ASSETS", None)
    monkeypatch.delitem(consumer._RECORDS, "Pillow", raising=False)
    c = comp(image())
    result = consumer.can_render(c, target(c))
    assert isinstance(result, consumer.NativeDiagnostic) and result.code == "asset.distribution"
    assert consumer.ready() is False


@_isolated
def test_regular_face_record_and_native_layout_snapshot(monkeypatch):
    assert consumer.regular_path().is_file() and consumer.ready() is True
    n = consumer._runtime()
    cls = n.types["DvzRect"]
    old = cls._fields_[0]
    cls._fields_[0] = (old[0], C.c_int)
    try:
        result = consumer.can_render(comp(image()), target(comp(image())))
        assert isinstance(result, consumer.NativeDiagnostic) and result.code in {
            "runtime.layout",
            "runtime.authority",
        }
    finally:
        cls._fields_[0] = old


@_isolated
def test_native_errcheck_refused_without_executing(monkeypatch):
    n = consumer._runtime()
    function = n.raw.dvz_scene

    def forbidden(*args):
        raise AssertionError("poison callback executed")

    function.errcheck = forbidden
    try:
        result = consumer.can_render(comp(image()), target(comp(image())))
        assert isinstance(result, consumer.NativeDiagnostic) and result.code in {
            "runtime.signature",
            "runtime.authority",
        }
    finally:
        del function.errcheck


@_isolated
def test_clone_maps_and_facade_are_immutable():
    n = consumer._runtime()
    with pytest.raises(TypeError):
        n.symbols["dvz_scene"] = lambda: None
    with pytest.raises(TypeError):
        n.types["DvzRect"] = object
    with pytest.raises(TypeError):
        n.originals["dvz_scene"] = None
    with pytest.raises(AttributeError):
        n.dvz_scene = lambda: None
    assert consumer.ready() is True


@_isolated
def test_clone_poison_during_allocated_frame_uses_private_teardown():
    c = comp(image())
    n = consumer._runtime()
    calls = []
    executed = []
    poison = []
    captured = n.dvz_app_destroy
    before = len(consumer._QUARANTINE)

    def forbidden(*args):
        executed.append(True)
        raise AssertionError("poisoned cached clone executed")

    def check():
        calls.append(True)
        if len(calls) == 2:
            captured.errcheck = forbidden

    try:
        with pytest.raises(consumer.NativeRefusal, match="runtime.clone"):
            render(c, check=check, poison=lambda: poison.append(True))
        assert len(calls) == 2 and not executed and not poison
        assert len(consumer._QUARANTINE) == before
    finally:
        del captured.errcheck
    assert consumer.ready() is True


@_isolated
def test_clone_signature_and_substitution_refused():
    n = consumer._runtime()
    function = n.dvz_scene
    original = function.argtypes
    function.argtypes = [C.c_int]
    try:
        result = consumer.can_render(comp(image()), target(comp(image())))
        assert isinstance(result, consumer.NativeDiagnostic) and result.code == "runtime.clone"
    finally:
        function.argtypes = original
    assert consumer.ready() is True
