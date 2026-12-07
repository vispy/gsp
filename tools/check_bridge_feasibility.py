"""Opt-in public-API probe; not a production bridge or session extension.

Run each native artifact in its own installed environment under the shared GPU
lease. Captures establish completed offscreen pixels, not OS presentation timing.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

BG = (20, 40, 80, 255)
TAGS = ((30, 80, 220, 255), (20, 210, 80, 255), (20, 210, 210, 255))
DOMAINS = ((-1, 1), (0, 2), (-1.5, 0.5))


def layers(width, height, generation, occlude=False):
    under = np.full((height, width, 4), BG, dtype=np.uint8)
    over = np.zeros_like(under)
    under[:12, :12] = (0, 200, 100, 255)
    under[-12:, :12] = (200, 100, 0, 255)
    under[round(height * 0.8) : round(height * 0.9), : round(width * 0.1)] = TAGS[generation]
    over[round(height * 0.04) : round(height * 0.12), round(width * 0.1) : round(width * 0.9)] = (
        255,
        200,
        0,
        128,
    )
    over[: round(height * 0.15), round(width * 0.9) :] = TAGS[generation]
    if occlude:
        over[
            round(height * 0.44) : round(height * 0.56), round(width * 0.53) : round(width * 0.62)
        ] = (220, 20, 180, 255)
    return under, over


def check_pixels(pixels, generation):
    height, width = pixels.shape[:2]
    np.testing.assert_allclose(pixels[5, 5, :3], (0, 200, 100), atol=1)
    np.testing.assert_allclose(pixels[-5, 5, :3], (200, 100, 0), atol=1)
    np.testing.assert_allclose(pixels[round(height * 0.08), width // 2, :3], (138, 120, 40), atol=2)
    np.testing.assert_allclose(
        pixels[round(height * 0.07), round(width * 0.95), :3], TAGS[generation][:3], atol=1
    )
    np.testing.assert_allclose(
        pixels[round(height * 0.85), round(width * 0.05), :3], TAGS[generation][:3], atol=1
    )
    red = (pixels[..., 0] > 170) & (pixels[..., 1] < 70) & (pixels[..., 2] < 70)
    rows, cols = np.nonzero(red)
    assert len(rows) > 40
    lo, hi = DOMAINS[generation]
    expected = ((0.2 + 0.6 * (0.25 - lo) / (hi - lo)) * width, height / 2)
    measured = (float(cols.mean()), float(rows.mean()))
    np.testing.assert_allclose(measured, expected, atol=1.5)
    return {
        "generation": generation,
        "centroid": measured,
        "expected": expected,
        "size": [width, height],
    }


class NativeProbe:
    def __init__(self):
        import datoviz as d

        self.d = d
        self.w, self.h, self.scale = 320, 240, 1.0
        self.uploads = 0
        self.frames = 0
        self.field_created = 0
        self.field_destroyed = 0
        self.callback_errors = []
        self.pending = None
        self.closed = False
        self.scene = d.dvz_scene()
        self.figure = d.dvz_figure(self.scene, self.w, self.h, 0)
        d.dvz_figure_set_color_pipeline(self.figure, d.DVZ_COLOR_PIPELINE_LEGACY_SRGB_BLEND)
        self.under_panel = d.dvz_panel_full(self.figure)
        desc = d.dvz_panel_desc()
        desc.x, desc.y, desc.width, desc.height = 0.2, 0.25, 0.6, 0.5
        self.data_panel = d.dvz_panel(self.figure, desc)
        self.over_panel = d.dvz_panel_full(self.figure)
        for p in (self.under_panel, self.data_panel, self.over_panel):
            d.dvz_panel_clear_background(p)
        self.set_domain(0)
        self.point = d.dvz_point(self.scene, 0)
        self.original_set_data = d.dvz_visual_set_data
        point_address = ctypes.cast(self.point, ctypes.c_void_p).value

        def counted_set_data(visual, name, data, item_count=None):
            if ctypes.cast(visual, ctypes.c_void_p).value == point_address:
                self.uploads += 1
            return self.original_set_data(visual, name, data, item_count=item_count)

        d.dvz_visual_set_data = counted_set_data
        d.dvz_point_set_style(self.point, None)
        for name, value in (
            ("position", np.array([[0.25, 0, 0]], np.float32)),
            ("color", np.array([[230, 20, 20, 255]], np.uint8)),
            ("diameter_px", np.array([16], np.float32)),
        ):
            assert d.dvz_visual_set_data(self.point, name, value) == 0
        d.dvz_visual_set_depth_test(self.point, False)
        attach = d.dvz_visual_attach_desc()
        attach.coord_space = d.DVZ_VISUAL_COORD_DATA
        assert d.dvz_panel_add_visual(self.data_panel, self.point, attach) == 0
        self.visuals = []
        self.fields = []
        for panel, array in zip(
            (self.under_panel, self.over_panel), layers(self.w, self.h, 0), strict=True
        ):
            visual = d.dvz_image(self.scene, 0)
            self.visuals.append(visual)
            self.fields.append(self.new_field(array))
            self.image_geometry(visual)
            d.dvz_visual_set_alpha_mode(visual, d.DVZ_ALPHA_BLENDED)
            d.dvz_visual_set_depth_test(visual, False)
            assert d.dvz_visual_set_field(visual, b"field", self.fields[-1]) == 0
            attach = d.dvz_visual_attach_desc()
            attach.coord_space = d.DVZ_VISUAL_COORD_VIEW
            assert d.dvz_panel_add_visual(panel, visual, attach) == 0
        self.app = d.dvz_app(self.scene)
        self.view = d.dvz_view_offscreen(self.app, self.figure, self.w, self.h)
        self.router = d.dvz_view_input(self.view)

        @d.DvzInputCallback
        def on_input(_router, event, _user):
            if int(event.contents.type) == int(d.DVZ_INPUT_EVENT_POINTER):
                try:
                    assert self.pending is not None
                    generation, fail = self.pending
                    self.prepare(generation, fail)
                except RuntimeError as error:
                    self.callback_errors.append(str(error))

        @d.DvzViewFrameCallback
        def on_frame(_view, _user):
            self.frames += 1
            if self.pending == "post-frame":
                self.pending = None
                self.prepare(2, False)

        self.input_callback, self.frame_callback = on_input, on_frame
        self.subscription = d.dvz_input_subscribe_event(self.router, on_input, None)
        assert self.subscription
        assert d.dvz_view_set_frame_callback(self.view, on_frame, None) == 0
        self.initial_fields = self.field_ids()
        self.initial_point = ctypes.cast(self.point, ctypes.c_void_p).value

    def new_field(self, array):
        field = self.d.dvz_sampled_field_from_array(
            self.scene, array, color_role=self.d.DVZ_COLOR_ROLE_SRGB_COLOR
        )
        self.field_created += 1
        return field

    def image_geometry(self, visual):
        for name, data in (
            ("position_px", [[0, 0, 0]]),
            ("extent_px", [[self.w, self.h]]),
            ("anchor", [[-1, -1]]),
        ):
            assert self.d.dvz_visual_set_data(visual, name, np.array(data, np.float32)) == 0

    def field_ids(self):
        return [ctypes.cast(field, ctypes.c_void_p).value for field in self.fields]

    def set_domain(self, generation):
        desc = self.d.dvz_panel_view2d_desc()
        desc.padding = 0
        desc.domain_x[:] = DOMAINS[generation]
        desc.domain_y[:] = (-1, 1)
        desc.has_domain_x = desc.has_domain_y = True
        assert self.d.dvz_panel_set_view2d(self.data_panel, desc) == 0

    def update_field(self, field, array):
        payload = self.d.dvz_field_data_view()
        payload.data = ctypes.c_void_p(array.ctypes.data)
        payload.bytes_per_row = array.shape[1] * 4
        payload.rows_per_image = array.shape[0]
        assert self.d.dvz_sampled_field_set_data(field, payload) == 0

    def update(self, generation, occlude=False):
        width, height = round(self.w * self.scale), round(self.h * self.scale)
        for field, array in zip(
            self.fields, layers(width, height, generation, occlude), strict=True
        ):
            self.update_field(field, array)

    def prepare(self, generation, fail):
        d = self.d
        assert d.dvz_view_set_render_enabled(self.view, False) == 0
        self.set_domain(generation)
        width, height = round(self.w * self.scale), round(self.h * self.scale)
        arrays = layers(width, height, generation)
        self.update_field(self.fields[0], arrays[0])
        if fail:
            raise RuntimeError("injected preparation failure; view stays suspended")
        self.update_field(self.fields[1], arrays[1])
        assert d.dvz_view_set_render_enabled(self.view, True) == 0
        d.dvz_view_request_frame(self.view)

    def emit(self, generation, fail=False):
        errors_before = len(self.callback_errors)
        self.pending = (generation, fail)
        e = self.d.DvzPointerEvent()
        e.type = self.d.DVZ_POINTER_EVENT_MOVE
        e.pos[:] = (120, 100)
        e.window_size[:] = (self.w, self.h)
        e.content_scale = self.scale
        self.d.dvz_input_emit_pointer(self.router, e)
        assert len(self.callback_errors) == errors_before + int(fail)
        self.pending = None

    def render(self):
        assert self.d.dvz_view_render_once(self.view) == self.d.DVZ_CANVAS_FRAME_READY
        return self.d.dvz_view_capture_rgba(self.view)

    def resize(self, scale):
        d = self.d
        assert d.dvz_view_set_render_enabled(self.view, False) == 0
        self.w, self.h, self.scale = 400, 300, scale
        assert d.dvz_view_resize_scaled(self.view, self.w, self.h, scale) == 0
        old = self.fields
        self.fields = []
        width, height = round(self.w * scale), round(self.h * scale)
        for visual, array in zip(self.visuals, layers(width, height, 2), strict=True):
            field = self.new_field(array)
            self.fields.append(field)
            self.image_geometry(visual)
            assert d.dvz_visual_set_field(visual, b"field", field) == 0
        assert d.dvz_view_set_render_enabled(self.view, True) == 0
        pixels = self.render()
        # Completed capture proves no prior frame still needs the old fields.
        for field in old:
            d.dvz_sampled_field_destroy(field)
            self.field_destroyed += 1
        assert ctypes.cast(self.point, ctypes.c_void_p).value == self.initial_point
        return pixels

    def assert_data_unchanged(self):
        assert self.uploads == 3
        assert ctypes.cast(self.point, ctypes.c_void_p).value == self.initial_point

    def close(self):
        if self.closed:
            return
        self.d.dvz_visual_set_data = self.original_set_data
        self.d.dvz_input_unsubscribe(self.router, self.subscription)
        self.d.dvz_app_destroy(self.app)
        self.d.dvz_scene_destroy(self.scene)
        self.closed = True


class MatplotlibProbe:
    def __init__(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        self.w, self.h, self.scale = 320, 240, 1.0
        self.uploads, self.frames = 3, 0
        self.field_created, self.field_destroyed = 2, 0
        self.callback_errors = []
        self.pending = None
        self.figure = Figure(figsize=(3.2, 2.4), dpi=100)
        self.canvas = FigureCanvasAgg(self.figure)
        under, over = layers(self.w, self.h, 0)
        self.images = [
            self.figure.figimage(under, origin="upper", zorder=-10),
            self.figure.figimage(over, origin="upper", zorder=10),
        ]
        self.axes = self.figure.add_axes((0.2, 0.25, 0.6, 0.5), facecolor="none")
        self.axes.set_axis_off()
        self.axes.set_ylim(-1, 1)
        self.set_domain(0)
        self.point = self.axes.scatter(
            [0.25],
            [0],
            color=[(230 / 255, 20 / 255, 20 / 255)],
            s=(16 * 72 / 100) ** 2,
            linewidths=0,
        )
        self.initial_fields = self.field_ids()
        self.initial_point = id(self.point)
        self.initial_values = (
            self.point.get_offsets().copy(),
            self.point.get_facecolors().copy(),
            self.point.get_sizes().copy(),
        )
        self.suspended = False

        def on_input(_event):
            generation, fail = self.pending
            try:
                self.prepare(generation, fail)
            except RuntimeError as error:
                self.callback_errors.append(str(error))

        def on_frame(_event):
            self.frames += 1
            if self.pending == "post-frame":
                self.pending = None
                self.prepare(2, False)

        self.callbacks = [
            self.canvas.mpl_connect("scroll_event", on_input),
            self.canvas.mpl_connect("draw_event", on_frame),
        ]

    def set_domain(self, generation):
        self.axes.set_xlim(*DOMAINS[generation])

    def field_ids(self):
        return [id(image) for image in self.images]

    def update(self, generation, occlude=False):
        width, height = round(self.w * self.scale), round(self.h * self.scale)
        for image, array in zip(
            self.images, layers(width, height, generation, occlude), strict=True
        ):
            image.set_data(array)

    def prepare(self, generation, fail):
        self.suspended = True
        self.set_domain(generation)
        width, height = round(self.w * self.scale), round(self.h * self.scale)
        arrays = layers(width, height, generation)
        self.images[0].set_data(arrays[0])
        if fail:
            raise RuntimeError("injected preparation failure; view stays suspended")
        self.images[1].set_data(arrays[1])
        self.suspended = False

    def emit(self, generation, fail=False):
        from matplotlib.backend_bases import MouseEvent

        errors_before = len(self.callback_errors)
        self.pending = (generation, fail)
        self.canvas.callbacks.process(
            "scroll_event", MouseEvent("scroll_event", self.canvas, 120, 100, step=1)
        )
        assert len(self.callback_errors) == errors_before + int(fail)
        self.pending = None

    def render(self):
        if not self.suspended:
            self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba()).copy()

    def resize(self, scale):
        self.w, self.h, self.scale = 400, 300, scale
        self.figure.set_dpi(100 * scale)
        self.figure.set_size_inches(self.w / 100, self.h / 100)
        self.update(2)
        assert id(self.point) == self.initial_point
        return self.render()

    def assert_data_unchanged(self):
        assert id(self.point) == self.initial_point
        current = (self.point.get_offsets(), self.point.get_facecolors(), self.point.get_sizes())
        for before, after in zip(self.initial_values, current, strict=True):
            np.testing.assert_array_equal(before, after)

    def close(self):
        for cid in self.callbacks:
            self.canvas.mpl_disconnect(cid)
        self.figure.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("matplotlib", "datoviz"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Use a new/empty output directory to preserve previous evidence")
    output.mkdir(parents=True, exist_ok=True)
    probe = NativeProbe() if args.backend == "datoviz" else MatplotlibProbe()
    report = {"backend": args.backend, "python": sys.executable, "checks": []}
    try:
        before = probe.render()
        report["checks"].append(check_pixels(before, 0))
        Image.fromarray(before).save(output / "00-initial.png")
        probe.assert_data_unchanged()
        probe.update(0, occlude=True)
        cover = probe.render()
        np.testing.assert_allclose(cover[120, 184, :3], (220, 20, 180), atol=2)
        probe.update(0)
        before = probe.render()
        probe.emit(1, fail=True)
        count = probe.frames
        failed = probe.render()
        assert probe.frames == count
        np.testing.assert_array_equal(failed, before)
        probe.emit(1)
        moved = probe.render()
        report["checks"].append(check_pixels(moved, 1))
        Image.fromarray(moved).save(output / "01-coherent-navigation.png")
        assert probe.field_ids() == probe.initial_fields
        probe.assert_data_unchanged()
        probe.pending = "post-frame"
        first = probe.render()
        report["checks"].append(check_pixels(first, 1))
        second = probe.render()
        report["checks"].append(check_pixels(second, 2))
        report["post_frame_callback_lag"] = 1
        report["failed_preparation_suppressed_draw"] = True
        resized = probe.resize(1.0)
        report["checks"].append(check_pixels(resized, 2))
        Image.fromarray(resized).save(output / "02-resize.png")
        scaled = probe.resize(1.25)
        report["checks"].append(check_pixels(scaled, 2))
        assert scaled.shape[:2] == (375, 500)
        Image.fromarray(scaled).save(output / "03-fractional-scale.png")
        probe.assert_data_unchanged()
        report.update(
            status="pass",
            retained_source_data_unchanged=True,
            retained_same_shape_layer_identity=True,
            callback_failures=probe.callback_errors,
            completed_offscreen_frames=probe.frames,
            field_created=probe.field_created,
            field_destroyed=probe.field_destroyed,
            scope="public API feasibility; not a production GSP contract or physical window presentation claim",
        )
        if args.backend == "datoviz":
            import datoviz._ctypes as ct

            report["native_facade_data_attribute_calls"] = probe.uploads
            report["counter_scope"] = "Python facade calls, not physical Vulkan transfer counts"
            library = Path(ct.dvz._name).resolve()
            assert library.is_relative_to(Path(sys.prefix).resolve())
            report["native"] = {
                "version": probe.d.dvz_version().decode(),
                "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            }
    finally:
        probe.close()
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
