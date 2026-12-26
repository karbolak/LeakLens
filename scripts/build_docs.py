"""Regenerate the offline check browser."""

import argparse
from html import escape
from pathlib import Path

from leaklens import catalog
from leaklens.scanner import RULES, source_catalog


def build():
    records = catalog() | source_catalog()
    cards = []
    for code, item in sorted(records.items()):
        category = item["category"]
        required = (
            ", ".join(item["requires"])
            or "Standard audit, subject to schema and sample size"
        )
        links = " · ".join(
            f'<a href="{escape(url)}">Reference {i}</a>'
            for i, url in enumerate(item["sources"], 1)
        )
        if not links:
            links = (
                '<a href="../ROADMAP.md">Research plan</a>'
                if category == "Source"
                else '<a href="../CHECKS.md">Design notes</a>'
            )
        cards.append(f"""<details id="{code}" data-category="{category}"><summary><code>{code}</code>
<span>{escape(item["description"])}</span><small>{category}</small></summary><div>
<p><b>Inputs</b> &nbsp; {escape(required)}</p><p><b>Priority</b> &nbsp; {escape(item["severity"])}</p>
<p><b>Next step</b> &nbsp; {escape(item["action"])}</p>{links} · <a href="#{code}">Permalink</a></div></details>""")
    options = "".join(
        f"<option>{category}</option>"
        for category in sorted({r["category"] for r in records.values()})
    )
    template = (
        Path("docs/template.html")
        .read_text(encoding="utf8")
        .replace("%%SOURCE_COUNT%%", str(len(RULES)))
    )
    return {
        "docs/index.html": template.replace("%%OPTIONS%%", options).replace(
            "%%CARDS%%", "\n".join(cards)
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for file, content in build().items():
        if args.check:
            if Path(file).read_text(encoding="utf8") != content:
                raise SystemExit(f"Stale {file}. Run python scripts/build_docs.py")
        else:
            Path(file).write_text(content, encoding="utf8")
