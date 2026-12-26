"""Descriptive screens. Thresholds are triage defaults, not statistical tests."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance


def num(x):
    return pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)


def finite(x):
    return x.to_numpy(dtype=float, na_value=np.nan)


def inspect_column(r, s, scope):
    def flag(code, mask, desc, action):
        r.check(code, mask, desc, action, s.name, scope, "info")

    counts = s.value_counts()
    if s.count() >= 30 and s.nunique() > 1:
        flag(
            "dominant_value",
            counts.max() / s.count() >= 0.98,
            "One value covers at least 98% of observations",
            "Check fallback defaults and ablate near constants.",
        )
    if num(s):
        x = finite(s)
        vals = x[np.isfinite(x)]
        if len(vals) >= 30:
            lo, hi = np.percentile(vals, [25, 75])
            margin = 3 * (hi - lo)
            if margin > 0:
                flag(
                    "extreme_value",
                    np.isfinite(x) & ((x < lo - margin) | (x > hi + margin)),
                    "Beyond the three-IQR outer fences",
                    "Verify units and heavy tails before clipping.",
                )
        return
    t = s.astype("string").fillna("")
    stripped = t.str.strip()
    flag(
        "null_token",
        stripped.str.casefold().isin(
            ["none", "null", "nan", "n/a", "na", "<na>", "?", "missing", "undefined"]
        ),
        "Possible textual null token",
        "Define domain-specific missing markers on import.",
    )
    flag(
        "padding",
        t != stripped,
        "Leading or trailing whitespace",
        "Trim nonsemantic padding before joins.",
    )
    flag(
        "control_char",
        t.str.contains(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]"),
        "Hidden control or zero-width characters",
        "Inspect encoding and clean unintended controls.",
    )
    flag(
        "unicode_variant",
        t != t.str.normalize("NFKC"),
        "Compatibility normalization changes text",
        "Review Unicode normalization for lookup keys.",
    )
    parsed = pd.to_numeric(stripped, errors="coerce").notna()
    flag(
        "mixed_numeric",
        parsed.any() & ~parsed & stripped.ne(""),
        "Numeric and nonnumeric strings coexist",
        "Check decimal conventions and enforce a declared type.",
    )
    if s.count() >= 30 and s.nunique() <= s.count() / 2:
        flag(
            "minority_category",
            s.isin(counts[counts == 1].index),
            "Singleton categories",
            "Inspect typos and handle rare levels in each training fold.",
        )


def changes(r, x, y):
    if min(x.count(), y.count()) < 30:
        return

    def flag(code, condition, desc, fix, value):
        r.check(code, condition, desc, fix, x.name, evidence=f"{value:.3g}")

    if num(x) and num(y):
        a, b = finite(x), finite(y)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if min(len(a), len(b)) >= 30 and a.std() > 0:
            ratio = b.std() / a.std()
            flag(
                "scale_shift",
                ratio >= 3 or ratio <= 1 / 3,
                "Test/train standard deviation ratio changed",
                "Check unit conversion and clipping.",
                ratio,
            )
            distance = wasserstein_distance(a, b) / a.std()
            flag(
                "wasserstein",
                distance >= 0.75,
                "Transport distance exceeds training scale threshold",
                "Compare feature quantiles by source.",
                distance,
            )
    elif not num(x) and not num(y):
        a, b = x.astype("string").dropna(), y.astype("string").dropna()
        distinct = a.nunique(), b.nunique()
        factor = distinct[1] / distinct[0]
        if max(len(a), len(b)) <= 2 * min(len(a), len(b)):
            flag(
                "cardinality_shift",
                factor >= 3 or factor <= 1 / 3,
                "Distinct count changed at least threefold",
                "Inspect category merging and key granularity.",
                factor,
            )
        width = (1 + b.str.len().median()) / (1 + a.str.len().median())
        flag(
            "length_shift",
            width >= 3 or width <= 1 / 3,
            "Median text width changed substantially",
            "Check truncation and serialization.",
            width,
        )
        if max(distinct) <= 50:
            left, right = a.value_counts().align(b.value_counts(), fill_value=0)
            js = jensenshannon(left.to_numpy(float), right.to_numpy(float), base=2)
            flag(
                "js_distance",
                js >= 0.35,
                "Category Jensen-Shannon distance is high",
                "Review changes to the category mix.",
                js,
            )
        if distinct[0] <= 50:
            r.check(
                "lost_category",
                x.notna() & ~x.isin(y),
                "Training categories missing in test",
                "Check whether key segments are evaluated.",
                x.name,
                "train",
                "info",
            )


def screen(r, a, b, target, classification, groups, timestamp):
    cols = r.features
    for scope, df in [("train", a), ("test", b)]:
        for c in cols:
            inspect_column(r, df[c], scope)
        if target and target in df:
            y = df[target]
            if num(y):
                r.check(
                    "nonfinite_label",
                    np.isinf(finite(y)),
                    "Infinite outcome",
                    "Correct invalid label arithmetic before scoring.",
                    target,
                    scope,
                    "critical",
                )
            if y.nunique() > 1:
                identifiers = pd.Series(
                    pd.factorize(pd.MultiIndex.from_frame(df[cols]))[0]
                )
                r.check(
                    "within_conflict",
                    y.groupby(identifiers).transform("nunique") > 1,
                    "Different outcomes for identical inputs",
                    "Review annotation history and omitted context.",
                    target,
                    scope,
                )
        if timestamp:
            t = pd.to_datetime(df[timestamp], format="mixed", utc=True, errors="coerce")
            r.check(
                "time_reversal",
                t.dropna().diff().reindex(t.index) < pd.Timedelta(0),
                "Time decreases in row order",
                "Sort before positional time validation.",
                timestamp,
                scope,
                "info",
            )
            r.check(
                "repeated_time",
                t.notna() & t.duplicated(),
                "Tied timestamps",
                "Keep tied events together in chronological splits.",
                timestamp,
                scope,
                "info",
            )
            r.check(
                "irregular_time",
                t.dropna().drop_duplicates().sort_values().diff().nunique() > 1,
                "Uneven intervals between distinct timestamps",
                "Use duration-based windows for comparable horizons.",
                timestamp,
                scope,
                "info",
            )
        for c in groups:
            if len(df) >= 20:
                r.check(
                    "group_dominance",
                    df[c].value_counts().max() >= len(df) * 0.5,
                    "One entity contributes at least half the rows",
                    "Compare macro averages across entities.",
                    c,
                    scope,
                )
            if scope == "train" and classification:
                r.check(
                    "class_group_support",
                    bool((df.groupby(target, observed=True)[c].nunique() < 2).any()),
                    "A class has fewer than two known groups",
                    "Acquire independent groups before grouped evaluation.",
                    c,
                    scope,
                )
    if target and target in b:
        x, y = a[target], b[target]
        r.check(
            "label_type",
            num(x) != num(y),
            "Numeric and nonnumeric label representations differ",
            "Align label codecs before evaluation.",
            target,
        )
        if not classification and num(x) and num(y):
            u, v = finite(x), finite(y)
            u, v = u[np.isfinite(u)], v[np.isfinite(v)]
            if min(len(u), len(v)) >= 30:
                d = ks_2samp(u, v, method="asymp").statistic
                r.check(
                    "regression_shift",
                    d >= 0.3,
                    "Regression label distribution changed",
                    "Inspect error by target quantile.",
                    target,
                    evidence=f"KS {d:.3f}",
                )
    numeric = []
    for c in cols:
        changes(r, a[c], b[c])
        if num(a[c]) and num(b[c]):
            numeric.append(c)
            if target and num(a[target]):
                pair = a[[c, target]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(pair) >= 30 and pair.nunique().min() >= 5:
                    rho = pair.corr(method="spearman").iloc[0, 1]
                    r.check(
                        "rank_proxy",
                        abs(rho) >= 0.99,
                        "Almost monotonic target relationship",
                        "Check whether the feature ranks or transforms labels.",
                        c,
                        "train",
                        evidence=f"Spearman {rho:.3f}",
                    )
    if len(numeric) > 64:
        r.notes.append(
            "Pair correlations limited to first 64 numeric features. Use features to select others."
        )
    if len(a) >= 30 and len(numeric) > 1:
        numeric = numeric[:64]
        train, test = (
            df[numeric].replace([np.inf, -np.inf], np.nan).corr(min_periods=30)
            for df in (a, b)
        )
        for c, d in combinations(numeric, 2):
            x, y = train.at[c, d], test.at[c, d]
            if np.isfinite(x):
                r.check(
                    "redundant_numeric",
                    abs(x) >= 0.995,
                    "Nearly linear feature pair",
                    "Ablate redundant channels and check conditioning.",
                    f"{c}, {d}",
                    "train",
                    "info",
                    f"r {x:.3f}",
                )
                if np.isfinite(y):
                    r.check(
                        "dependency_shift",
                        abs(x - y) >= 0.7,
                        "Pairwise correlation changed sharply",
                        "Inspect alignment, joins and unit signs.",
                        f"{c}, {d}",
                        evidence=f"{x:.3f} → {y:.3f}",
                    )
