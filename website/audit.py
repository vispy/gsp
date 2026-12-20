"""Check local built links/anchors, executable scripts, and registry coverage."""

import argparse
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.links, self.inline = set(), [], 0
        self.identifiers = set()
        self.code = None
        self.in_article = False
        self.duplicate_ids = []
        self.feed(path.read_text())

    def handle_data(self, data):
        if self.code is not None:
            self.code.append(data)

    def handle_endtag(self, tag):
        if tag == "code" and self.code is not None:
            self.identifiers.add("".join(self.code))
            self.code = None
        if tag == "article":
            self.in_article = False

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.in_article = True
        if tag == "code" and self.in_article:
            self.code = []
        values = dict(attrs)
        if values.get("id"):
            if values["id"] in self.ids:
                self.duplicate_ids.append(values["id"])
            self.ids.add(values["id"])
        for attr in ("href", "src"):
            if values.get(attr):
                self.links.append(values[attr])
        if tag == "script" and "src" not in values and values.get("type") != "application/json":
            self.inline += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.site.resolve()
    pages = {p: Page(p) for p in root.rglob("*.html")}
    failures = []
    for path, page in pages.items():
        for duplicate in page.duplicate_ids:
            failures.append([str(path.relative_to(root)), duplicate, "duplicate ID"])
        for href in page.links:
            url = urlsplit(href)
            if url.scheme or url.netloc or url.path.startswith("/"):
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= "index.html"
            if not target.is_file():
                failures.append([str(path.relative_to(root)), href, "missing file"])
            elif (
                url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids
            ):
                failures.append([str(path.relative_to(root)), href, "missing anchor"])
        if page.inline:
            failures.append([str(path.relative_to(root)), "script", "inline executable JavaScript"])
    repo = Path(__file__).resolve().parents[1]
    requirements = json.loads((repo / "specs/requirements/requirements.json").read_text())[
        "requirements"
    ]
    accepted = [row for row in requirements if row["status"] == "accepted"]
    absent = [
        row["id"] for row in accepted if row["id"] not in (repo / row["destination"]).read_text()
    ]
    # Source checks alone miss omitted chapters and IDs left only in comments.
    articles = {
        (Path("docs") / path.parent.relative_to(root).with_suffix(".md")).as_posix(): page.identifiers
        for path, page in pages.items()
        if path.name == "index.html" and path.parent != root
    }
    for row in accepted:
        if row["id"] not in articles.get(row["destination"], set()):
            failures.append([row["destination"], row["id"], "missing rendered requirement"])
    registry = json.loads((repo / "specs/requirements/registries.json").read_text())
    chapter = "docs/specification/registries.md"
    for group, identifiers in registry.items():
        if group == "schema":
            continue
        for identifier in identifiers:
            label = identifier + ".*" if group == "diagnostic_namespaces" else identifier
            if label not in articles.get(chapter, set()):
                failures.append([chapter, label, "missing rendered identifier"])
    result = {
        "pages": len(pages),
        "links": sum(len(p.links) for p in pages.values()),
        "failures": failures,
        "accepted_requirements": len(accepted),
        "requirements_not_named_in_destination": absent,
        "chapter_counts": dict(sorted(Counter(row["destination"] for row in accepted).items())),
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    return bool(failures or absent)


if __name__ == "__main__":
    raise SystemExit(main())
