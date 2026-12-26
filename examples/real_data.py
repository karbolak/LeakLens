"""Profile natural alerts and sensitivity to a single deliberately copied row."""

import csv
import sys

import pandas as pd
from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.model_selection import train_test_split

from leaklens import audit


def run(name, loader, task):
    data = loader(as_frame=True).frame
    for seed in range(5):
        a, b = train_test_split(
            data,
            test_size=0.25,
            random_state=seed,
            stratify=data.target if task == "classification" else None,
        )
        opts = dict(target="target", task=task, probes=True)
        baseline = audit(a, b, **opts)
        modified = pd.concat([a.iloc[[0]], b.iloc[1:]], ignore_index=True)
        after = audit(a, modified, target="target", task=task)
        caught = any(f.code == "exact" and 0 in f.positions for f in after.findings)
        yield [
            name,
            seed,
            len(a),
            len(b),
            len(baseline.checked),
            baseline.failed(),
            caught,
            " ".join(sorted({f.code for f in baseline.findings})),
        ]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "dataset",
            "seed",
            "train",
            "test",
            "checks",
            "critical_before",
            "injected_row_found",
            "observed_before",
        ]
    )
    for args in [
        ("iris", load_iris, "classification"),
        ("wine", load_wine, "classification"),
        ("diabetes", load_diabetes, "regression"),
    ]:
        out.writerows(run(*args))
