"""Controlled split-level detection experiment, printed as CSV."""

from time import perf_counter

import numpy as np
import pandas as pd

from leaklens import audit


def run(seed, code, k, dims):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(2, 200, dims))
    if code == "exact":
        y[:k] = x[:k]
    elif code == "near":
        y[:k] = x[:k] + rng.normal(0, 0.01, (k, dims))
    a, b = (pd.DataFrame(m, columns=[f"x{i}" for i in range(dims)]) for m in (x, y))
    a["subject"] = np.arange(200)
    b["subject"] = np.arange(200, 400)
    if code == "group_overlap":
        b.iloc[:k, -1] = np.arange(k)
    t = perf_counter()
    r = audit(a, b, group="subject", near=0.015)
    return any(f.code == code for f in r.findings), perf_counter() - t


if __name__ == "__main__":
    print(
        "detector,features,injected_rows,positive_splits,negative_splits,precision,recall,false_positive_rate,mean_ms"
    )
    for code, d in [("exact", 6), ("group_overlap", 6), ("near", 6), ("near", 2)]:
        for k in (1, 10, 40):
            positive = [run(i, code, k, d) for i in range(10)]
            negative = [run(i + 100, code, 0, d) for i in range(10)]
            tp = sum(hit for hit, _ in positive)
            fp = sum(hit for hit, _ in negative)
            print(
                code,
                d,
                k,
                10,
                10,
                round(tp / (tp + fp), 3) if tp + fp else "",
                tp / 10,
                fp / 10,
                round(50 * sum(t for _, t in positive + negative), 2),
                sep=",",
            )
