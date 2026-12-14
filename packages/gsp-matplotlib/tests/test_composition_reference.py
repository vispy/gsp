import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from gsp.protocol import figure_composition as fc

from gsp._composition.evidence import digest
from gsp._composition.session import _profile, _Bindings
from gsp_matplotlib.figure_composition import MatplotlibFigureCompositionSession


def text(
    name="glyph",
    value="Ag −1",
    ordinal=0,
    x=0.5,
    y=0.5,
    ha="center",
    va="baseline",
    visible=True,
):
    return fc.FigureTextV1(
        name,
        0.0,
        ordinal,
        visible,
        (x, y),
        value,
        fc.Markup.PLAIN,
        fc.Font.DEJAVU_SANS_REGULAR,
        15.0,
        fc.Horizontal(ha),
        fc.Vertical(va),
        (0.0, 0.0, 0.0, 1.0),
    )


def image(name="texture", ordinal=0, x=10, y=20, origin="upper", visible=True, raw=None):
    if raw is None:
        raw = np.arange(80, dtype=np.uint8).reshape((4, 5, 4))
    return fc.FigureImageV1(name, 0.0, ordinal, visible, x, y, fc.Origin(origin), raw)


def make(*items, rev=0):
    return fc.FigureCompositionV1(
        fc.FigureProgramV1(
            "proof", rev, fc.FigureCanvasV1(480, 240, 100), (1.0, 1.0, 1.0, 1.0), items
        ),
        None,
    )


def paint(s, data, prior=None, dpi=100, scale=1):
    return s.render_composition(data, expected_revision=prior, output_dpi=dpi, device_scale=scale)


@pytest.mark.parametrize("role", ["left", "center", "right"])
@pytest.mark.parametrize("align", ["center", "baseline"])
@pytest.mark.parametrize("dpi", [100, 150])
def test_text(role, align, dpi):
    s = MatplotlibFigureCompositionSession()
    png = paint(s, make(text(ha=role, va=align)), dpi=dpi)
    row = json.loads(s._record.evidence)["observed"]["items"][0]
    assert row["advance"] > 0 and row["ink"][0] < row["ink"][2]
    assert row["ha"] == role and row["va"] == align
    if align == "baseline":
        assert row["baseline"][1] == 1.2 * dpi
    assert s.capture() == png and s._reads == 1
    s.close()
    s.close()


@pytest.mark.parametrize("origin", ["upper", "lower"])
@pytest.mark.parametrize(
    "x,y",
    [
        (11, 23),
        (-2, 1),
        (478, 220),
        (-1, -1),
        (20, 238),
        (480, 10),
        (-999, 0),
        (0, 240),
        (0, -999),
    ],
)
def test_images(origin, x, y):
    s = MatplotlibFigureCompositionSession()
    paint(
        s,
        make(
            image(origin=origin, x=x, y=y),
            image("second", 1, 22, 44),
            image("hidden", 2, visible=False),
        ),
    )
    rows = json.loads(s._record.evidence)["observed"]["items"]
    assert rows[-1]["outcome"] == "hidden"
    assert (rows[0]["outcome"] == "empty-clip") == (
        x >= 480 or x + 5 <= 0 or y >= 240 or y + 4 <= 0
    )


def test_replacement():
    s = MatplotlibFigureCompositionSession()
    a = make(text())
    for bad in (False, 0, 1, -1):
        with pytest.raises(ValueError):
            paint(s, a, bad)
    with pytest.raises(TypeError):
        s.render_composition(a, output_dpi=100, device_scale=1)
    original = paint(s, a)
    old = s._record
    b = make(image(), rev=1)
    for bad in (False, None, 1, 1.0):
        with pytest.raises(ValueError):
            paint(s, b, bad)
        assert s._record is old and s.capture() == original
    assert paint(s, b, 0, 150) != original
    assert paint(s, make(text(), rev=2), 1) == original
    assert s._record.generation == 2
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError):
            pool.submit(s.capture).result()
        with pytest.raises(ValueError):
            pool.submit(s.close).result()
    s.close()
    with pytest.raises(ValueError):
        s.capture()


@pytest.mark.parametrize(
    "bad", ["source", "target", "duplicate", "scope", "poison", "truncated", "affinity"]
)
def test_failed_stage(monkeypatch, bad):
    from gsp_matplotlib import _composition_reference as ref

    s = MatplotlibFigureCompositionSession()
    original = paint(s, make(image()))
    old = s._record
    new = make(text(), rev=1)
    draw = ref.render_candidate

    def changed(c, t, *, check, poison):
        png, obs = draw(c, t, check=check, poison=poison)
        if bad == "source":
            object.__setattr__(new.program.items[0], "text", "mutated")
        elif bad == "target":
            object.__setattr__(t, "framebuffer_width", 10)
        elif bad == "duplicate":
            obs["items"].append(obs["items"][0])
        elif bad == "scope":
            del obs["items"]
        elif bad == "poison":
            poison()
        elif bad == "truncated":
            png = b"x"
        else:
            s.close()
        return png, obs

    monkeypatch.setattr(ref, "render_candidate", changed)
    # Exercise downstream guards even when the fault is in the pinned renderer itself.
    s._bindings = s._bound = _Bindings(ref, "reference")
    with pytest.raises((KeyError, ValueError, OSError)):
        paint(s, new, 0)
    assert s._record is old
    if bad != "poison":
        assert s.capture() == original
    else:
        with pytest.raises(ValueError):
            s.capture()
    s.close()
    s.close()


def test_budgets():
    assert _profile(make(*(text("n" + str(i), "a", i) for i in range(16))))
    with pytest.raises(ValueError):
        _profile(make(*(text("n" + str(i), "a", i) for i in range(17))))
    assert _profile(make(text(value="−" * 341 + "a")))
    with pytest.raises(ValueError):
        _profile(make(text(value="−" * 341 + "a"), text("hidden", "x", 1, visible=False)))
    data = np.zeros((2000, 2000, 4), dtype=np.uint8)
    a = image(raw=data)
    assert _profile(make(a))
    with pytest.raises(ValueError):
        _profile(make(a, image("hidden", 1, visible=False, raw=data[:1, :1])))
    with pytest.raises(ValueError):
        _profile(make(a, text("second", "x", 1)))
    assert digest(None) != digest(0.0) != digest(0) != digest(False)


@pytest.mark.parametrize("bad", ["outside-neighbor", "overlap", "same-background"])
def test_unattributable_reference_ink(bad):
    from dataclasses import replace

    a = text("h", "H", x=0.94, ha="left")
    b = text("b", "B", ordinal=1, x=1.007 if bad == "outside-neighbor" else 0.94, ha="left")
    if bad == "same-background":
        b = replace(b, rgba=(1.0, 1.0, 1.0, 1.0), anchor=(0.1, 0.2))
    s = MatplotlibFigureCompositionSession()
    with pytest.raises(ValueError):
        paint(s, make(a, b))
    assert s._record is None


@pytest.mark.parametrize(
    "key",
    [
        "item_ink_pixels",
        "item_ink_bbox",
        "item_ink_sha256",
        "item_ink_mask_b64",
        "item_ink_mask_sha256",
        "item_ink_mask_shape",
    ],
)
def test_mutated_reference_witness(key, monkeypatch):
    from gsp_matplotlib import _composition_reference as ref

    s = MatplotlibFigureCompositionSession()
    real = ref.render_candidate

    def changed(*args, **kwargs):
        png, proof = real(*args, **kwargs)
        proof["items"][0][key] = None
        return png, proof

    monkeypatch.setattr(ref, "render_candidate", changed)
    # Exercise downstream guards even when the fault is in the pinned renderer itself.
    s._bindings = s._bound = _Bindings(ref, "reference")
    with pytest.raises(ValueError):
        paint(s, make(text()))
    assert s._record is None


def test_provider_identity_and_observation(monkeypatch):
    from gsp_matplotlib import _composition_reference as ref

    with MatplotlibFigureCompositionSession() as session:
        assert len(session.supported_extensions) == 4
        png = paint(session, make(text()))
        assert (
            json.loads(session._observation())["png"]
            == __import__("hashlib").sha256(png).hexdigest()
        )
        with ThreadPoolExecutor(1) as pool, pytest.raises(ValueError):
            pool.submit(session._observation).result()
        with monkeypatch.context() as change:
            change.setattr(ref, "render_candidate", lambda *a, **kw: None)
            with pytest.raises(ValueError, match="changed operation render_candidate"):
                paint(session, make(text(), rev=1), 0)
        assert session.capture() == png


def test_replacement_provider_refused_before_dispatch():
    session = MatplotlibFigureCompositionSession()
    original = paint(session, make(image()))
    bound = session._bindings
    calls = []

    class Changed:
        def verify(self):
            calls.append("replacement")

    session._bindings = Changed()
    with pytest.raises(ValueError):
        session.capture()
    with pytest.raises(ValueError):
        paint(session, make(text(), rev=1), 0)
    assert calls == []
    session._bindings = bound
    assert session.capture() == original
    session.close()
