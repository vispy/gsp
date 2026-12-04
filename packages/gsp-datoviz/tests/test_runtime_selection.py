from __future__ import annotations

import sys

from gsp_datoviz.v04_import import bootstrap_datoviz_v04_source


def test_sibling_checkout_cannot_override_installed_runtime(tmp_path, monkeypatch):
    source = tmp_path / "datoviz"
    (source / "datoviz").mkdir(parents=True)
    (source / "datoviz" / "__init__.py").touch()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("GSP_DATOVIZ_SOURCE", raising=False)
    before = list(sys.path)

    assert bootstrap_datoviz_v04_source() is None
    assert sys.path == before

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("GSP_DATOVIZ_SOURCE", str(source))
    assert bootstrap_datoviz_v04_source() == source
    assert sys.path[0] == str(source)
