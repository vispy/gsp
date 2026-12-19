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
        self.duplicate_ids = []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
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
