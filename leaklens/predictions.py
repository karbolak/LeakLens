"""Diagnostics for held-out binary probabilities."""

import numpy as np
import pandas as pd


def predictions(r, a, b, target, probability, slices):
    if (
        target not in b
        or not a[target].dropna().isin([0, 1]).all()
        or not b[target].dropna().isin([0, 1]).all()
        or not a[target].count()
    ):
        raise ValueError(
            "Provide observed 0/1 targets in train and a 0/1 target column in test"
        )
    p = pd.to_numeric(b[probability], errors="coerce").to_numpy(float, na_value=np.nan)
    valid = np.isfinite(p) & (p >= 0) & (p <= 1)

    def flag(code, mask, desc, action, evidence="", level="warning"):
        r.check(code, mask, desc, action, probability, "test", level, evidence)

    flag(
        "invalid_probability",
        ~valid,
        "Invalid binary probability",
        "Provide finite probabilities between zero and one.",
        level="critical",
    )
    y = b[target].to_numpy(float, na_value=np.nan)
    ok = valid & np.isfinite(y)
    if not ok.any():
        r.notes.append("No valid labelled predictions. Performance checks skipped.")
        return
    pred = p >= 0.5
    errors = pred != y
    flag(
        "confident_error",
        ok & errors & ((p >= 0.95) | (p <= 0.05)),
        "High-confidence disagreement",
        "Review annotations and feature availability. Retain the original label until adjudicated.",
    )
    flag(
        "prediction_collapse",
        ok.sum() >= 20 and np.unique(pred[ok]).size == 1,
        "Only one decision at threshold 0.5",
        "Check thresholds, class skew and score scaling.",
    )
    loss = np.mean((p[ok] - y[ok]) ** 2)
    base = np.mean((float(a[target].mean()) - y[ok]) ** 2)
    bins = np.minimum((p[ok] * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=p[ok] - y[ok])).sum() / ok.sum()
    r.metrics.update(
        brier=float(loss),
        prevalence_brier=float(base),
        ece=float(ece),
        scored=int(ok.sum()),
    )
    if ok.sum() >= 30:
        flag(
            "calibration_gap",
            ece >= 0.1,
            "Large ten-bin calibration error",
            "Inspect reliability curves and calibrate on separate validation data.",
            f"ECE {ece:.3f}",
        )
        flag(
            "baseline_loss",
            loss > base,
            "Brier loss worse than training prevalence",
            "Check class order and compare with a constant prediction.",
            f"{loss:.3f} vs {base:.3f}",
        )
    else:
        r.notes.append(
            "Fewer than 30 scored examples. Calibration and baseline alerts skipped."
        )
    for c in slices:
        s = b[c]
        r.check(
            "missing_slice",
            s.isna(),
            "Unknown subgroup",
            "Check who is missing from subgroup comparisons.",
            c,
            "test",
        )
        counts = s[ok].value_counts()
        r.check(
            "small_slice",
            s.notna() & s.astype(object).map(counts).fillna(0).lt(20),
            "Group has fewer than 20 scored examples",
            "Collect more examples and report uncertainty.",
            c,
            "test",
        )
        for code, mask, value, label in [
            ("accuracy_gap", ok, ~errors, "accuracy"),
            ("selection_gap", ok, pred, "selection rate"),
            ("recall_gap", ok & (y == 1), pred, "recall"),
            ("false_positive_gap", ok & (y == 0), pred, "false positive rate"),
        ]:
            rates = (
                pd.Series(value[mask]).groupby(s[mask].to_numpy()).agg(["mean", "size"])
            )
            means = rates.loc[rates["size"] >= 20, "mean"]
            if len(means) >= 2:
                gap = means.max() - means.min()
                r.metrics[f"{c}.{code}"] = float(gap)
                r.check(
                    code,
                    gap >= 0.2,
                    f"Subgroup {label} differs",
                    "Check denominator support, selection effects and uncertainty before acting.",
                    c,
                    "test",
                    evidence=f"Range {means.min():.1%} to {means.max():.1%}",
                )
            else:
                r.notes.append(
                    f"{c} / {label} needs two groups with at least 20 eligible rows each."
                )
