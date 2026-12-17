"""Local assets, optional private paper, and CSP-friendly static MkDocs output."""

import hashlib
import os
import re
import shutil
from pathlib import Path

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parent


def on_files(files, config, **kwargs):
    if not (Path(config["docs_dir"]) / "examples.md").exists():
        home = (Path(config["docs_dir"]) / "index.md").read_text()
        example = home.split("## Inspect a scene, then render it", 1)[1].split(
            "## Choose your next step", 1
        )[0]
        files.append(
            File.generated(
                config,
                "examples.md",
                content="# Inspect a scene, then render it\n"
                + example.replace('src="assets/', 'src="../assets/'),
            )
        )
    # The paper is private campaign material: never include it implicitly.
    paper = os.environ.get("GSP_PRIVATE_WHITEPAPER")
    if paper:
        source = Path(paper).resolve(strict=True)
        if source.suffix.lower() != ".pdf":
            raise ValueError("GSP_PRIVATE_WHITEPAPER must identify a PDF")
        files.append(
            File.generated(config, "assets/gsp-whitepaper.pdf", content=source.read_bytes())
        )
    return files


def on_config(config, **kwargs):
    if os.environ.get("GSP_PRIVATE_WHITEPAPER"):
        config["nav"].insert(-1, {"Whitepaper": "assets/gsp-whitepaper.pdf"})
    # New editorial chapters may land independently, without breaking the old URLs.
    docs = Path(config["docs_dir"])
    groups = {
        "User guide": [
            ("User guide", "user-guide.md"),
            ("Protocol and backends", "protocol-and-backends.md"),
            ("Retained 2D updates", "retained-2d-updates.md"),
            ("Path rendering", "path-rendering.md"),
        ],
        "Concepts": [("Concepts", "concepts.md")],
        "Developer guide": [
            ("Developer guide", "developer-guide.md"),
            ("Release readiness", "release-readiness.md"),
            ("Datoviz RC4 requests", "datoviz-rc4-requests.md"),
        ],
        "Reference": [("Reference", "reference.md")],
    }
    chapters = []
    for label, entries in groups.items():
        present = [{name: path} for name, path in entries if (docs / path).exists()]
        if present:
            chapters.append({label: present})
    config["nav"][1] = {"Docs": chapters}
    if (docs / "examples.md").exists():
        config["nav"][2] = {"Examples": "examples.md"}
    return config


def on_post_build(config, **kwargs):
    site = Path(config["site_dir"])
    shutil.copytree(ROOT / "overrides/assets/fonts", site / "assets/fonts", dirs_exist_ok=True)
    # Material has small initialization scripts. Externalize every inline block,
    # including JSON config: its loader reads textContent synchronously.
    script = re.compile(r"<script\b(?P<attrs>[^>]*)>(?P<code>[\s\S]*?)</script>", re.I)
    for path in site.rglob("*.html"):

        def externalize(match):
            attrs, code = match["attrs"], match["code"]
            if re.search(r"\bsrc\s*=", attrs):
                return match[0]
            if re.search(r"\btype=[\"']application/json[\"']", attrs):
                # Inert configuration data is not executable JavaScript.
                return match[0]
            name = "bootstrap-" + hashlib.sha256(code.encode()).hexdigest()[:20] + ".js"
            (site / "assets" / name).write_text(code)
            relative = os.path.relpath(site / "assets" / name, path.parent).replace(os.sep, "/")
            return f'<script{attrs} src="{relative}"></script>'

        html = path.read_text().replace(' data-md-component="source"', "")
        path.write_text(script.sub(externalize, html))
