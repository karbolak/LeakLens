"""Scan paired source snippets without importing or executing them."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from leaklens import scan

BASE = Path(__file__).parent


def measure(cases, root):
    rows = []
    for title, expected, positive, negative in cases:
        for risky, text in [(True, positive), (False, negative)]:
            if isinstance(text, list):
                path = root / "workflow.ipynb"
                path.write_text(
                    json.dumps(
                        {
                            "cells": [
                                {
                                    "cell_type": "code",
                                    "source": src,
                                    "execution_count": num,
                                }
                                for num, src in text
                            ]
                        }
                    )
                )
            else:
                path = root / "workflow.py"
                path.write_text(text, encoding="utf8")
            result = scan(path)
            if result["skipped"]:
                raise ValueError(f"Unscannable case: {title}")
            predicted = sorted({f["code"] for f in result["findings"]})
            rows.append(
                dict(
                    case=title,
                    expected=[expected] if risky else [],
                    predicted=predicted,
                )
            )
    tp = sum(len(set(row["expected"]) & set(row["predicted"])) for row in rows)
    fp = sum(len(set(row["predicted"]) - set(row["expected"])) for row in rows)
    fn = sum(len(set(row["expected"]) - set(row["predicted"])) for row in rows)
    return dict(
        pairs=len(cases),
        true_positives=tp,
        false_positives=fp,
        missed=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        corrected_flagged=sum(
            not row["expected"] and bool(row["predicted"]) for row in rows
        ),
        cases=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail when measurements differ from recorded results",
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        report = {
            group: measure(json.loads((BASE / file).read_text()), Path(tmp))
            for group, file in [
                ("development", "scanner_cases.json"),
                ("challenge", "challenge.json"),
            ]
        }
    path = BASE / "results.json"
    text = json.dumps(report, indent=2) + "\n"
    if args.check:
        if path.read_text() != text:
            raise SystemExit(
                "Results changed. Inspect the cases before refreshing benchmarks/results.json."
            )
    else:
        path.write_text(text)
    for name, metrics in report.items():
        print(name, {k: v for k, v in metrics.items() if k != "cases"})
        for row in metrics["cases"]:
            if row["expected"] != row["predicted"]:
                print(row)


if __name__ == "__main__":
    main()
