from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .calibration import NearProfile, nearest
from .policy import apply_policy, options
from .predictions import predictions
from .report import LEVELS, Report
from .screens import screen


def frame(data):
    if isinstance(data, (str, Path)):
        data = pd.read_csv(data)
    if (
        not isinstance(data, pd.DataFrame)
        or data.empty
        or not data.columns.is_unique
        or not all(isinstance(c, str) and c for c in data)
    ):
        raise ValueError("Provide nonempty frames with unique string columns")
    return data.reset_index(drop=True)


def numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def floats(s):
    return s.to_numpy(dtype=float, na_value=np.nan)


def keys(df):
    return list(
        df.astype(object).where(df.notna(), None).itertuples(index=False, name=None)
    )


def overlap(r, a, b, cols, target, near, partial):
    left, right = keys(a[cols]), keys(b[cols])
    known = {k: i for i, k in enumerate(left)}
    matched = np.array([k in known for k in right])
    pairs = [(known[right[j]], int(j)) for j in np.flatnonzero(matched)[:5]]
    r.check(
        "partial_match" if partial else "exact",
        matched,
        "Match on shared features only"
        if partial
        else "Identical feature vectors across splits",
        "Review sample provenance. Split duplicate families together if they share a source.",
        scope="test",
        pairs=pairs,
    )
    for split, df in [("train", a), ("test", b)]:
        r.check(
            split + "_duplicates",
            df[cols].duplicated(),
            "Repeated feature vectors within split",
            "Check sampling weights and accidental repeated imports.",
            scope=split,
        )
    if target and target in b:
        labels = {}
        for k, y in zip(left, a[target], strict=True):
            if pd.notna(y):
                labels.setdefault(k, set()).add(y)
        r.check(
            "conflict",
            [
                k in labels and pd.notna(y) and labels[k] != {y}
                for k, y in zip(right, b[target], strict=True)
            ],
            "Matching features have different labels",
            "Check annotation consistency and missing explanatory features.",
            target,
            "test",
        )
    text = [c for c in cols if not numeric(a[c]) and not numeric(b[c])]
    if text:

        def normalized(df):
            return keys(
                df[cols].assign(
                    **{
                        c: df[c]
                        .astype("string")
                        .str.normalize("NFKC")
                        .str.casefold()
                        .str.split()
                        .str.join(" ")
                        for c in text
                    }
                )
            )

        canon = set(normalized(a))
        r.check(
            "normalized",
            ~matched & np.array([k in canon for k in normalized(b)]),
            "Feature rows match after text normalization",
            "Canonicalize whitespace, Unicode and case before deduplication.",
            scope="test",
        )
    if near is None:
        r.notes.append(
            "Numeric near matches disabled. Set near to an RMS distance in training standard deviations."
        )
        return
    r.notes.append(
        "Calibrate near on clean splits. Dense or low-dimensional data often contain close neighbours by chance."
    )
    if not all(numeric(a[c]) and numeric(b[c]) for c in cols):
        raise ValueError("near needs numeric features only. Select them with features.")
    x, y = map(lambda d: d[cols].to_numpy(dtype=float, na_value=np.nan), (a, b))
    if isinstance(near, NearProfile):
        near = near.apply(r, x, y, partial)
    n, m = (np.isfinite(data).all(axis=1).sum() for data in (x, y))
    r.notes.append(
        f"Near search used {n} train and {m} test rows with finite features."
    )
    if n and m:
        dist, positions = nearest(x, y)
        mask = ~matched & (dist <= near) & (dist > 0)
        hits = np.flatnonzero(mask)
        closest = hits[np.argsort(dist[hits], kind="stable")[:5]]
        pairs = [(int(positions[j]), int(j)) for j in closest]
        if len(closest):
            r.metrics["near_min_distance"] = float(dist[closest[0]])
        r.check(
            "near",
            mask,
            "Nearby numeric vectors across splits",
            "Inspect nearest neighbours and group related measurements before splitting.",
            scope="test",
            evidence=f"RMS threshold {near}",
            pairs=pairs,
        )


def temporal(r, a, b, timestamp, label_time, gap, available_at):
    def parse(df, c, scope):
        t = pd.to_datetime(df[c], format="mixed", utc=True, errors="coerce")
        r.check(
            "invalid_time",
            t.isna(),
            "Missing or invalid times",
            "Supply ISO timestamps with explicit offsets.",
            c,
            scope,
        )
        return t

    x = parse(a, timestamp, "train")
    y = parse(b, timestamp, "test")
    for c in available_at:
        for scope, df, t in [("train", a, x), ("test", b, y)]:
            r.check(
                "future_feature",
                parse(df, c, scope) > t,
                "Feature recorded after prediction",
                "Use point-in-time joins and enforce availability cutoffs.",
                c,
                scope,
                "critical",
            )
    cutoff = y.min()
    if pd.isna(cutoff):
        r.notes.append("No valid test time. Temporal ordering unavailable.")
        return
    r.check(
        "time_overlap",
        x >= cutoff,
        "Training samples at or after first test prediction",
        "Split chronologically and keep equal timestamps together.",
        timestamp,
        "train",
        "critical",
    )
    if gap:
        r.check(
            "embargo",
            (x < cutoff) & (x >= cutoff - gap),
            "Training rows inside requested gap",
            "Purge rows within the lookback or forecast horizon.",
            timestamp,
            "train",
            "critical",
        )
    if label_time:
        end = parse(a, label_time, "train")
        r.check(
            "label_window",
            end >= cutoff,
            "Training outcomes unavailable before test starts",
            "Use only labels known before the holdout begins.",
            label_time,
            "train",
            "critical",
        )
        r.check(
            "early_label",
            end < x,
            "Outcome timestamp precedes prediction",
            "Verify temporal joins and definition of label time.",
            label_time,
            "train",
        )


def distribution(r, c, x, y):
    delta = abs(x.isna().mean() - y.isna().mean())
    r.check(
        "missing_shift",
        delta >= 0.2,
        "Missingness differs by at least 20 percentage points",
        "Compare collection and imputation pipelines.",
        c,
        evidence=f"gap {delta:.1%}",
    )
    if numeric(x) and numeric(y):
        u, v = floats(x), floats(y)
        u, v = u[np.isfinite(u)], v[np.isfinite(v)]
        if len(u) and len(v):
            outside = (floats(y) < u.min()) | (floats(y) > u.max())
            r.check(
                "out_of_range",
                outside.mean() >= 0.1,
                "At least 10% of test values outside train range",
                "Check units and test extrapolation behaviour.",
                c,
                "test",
                "info",
                f"{outside.sum()} rows",
            )
            if min(len(u), len(v)) >= 30:
                d = ks_2samp(u, v, method="asymp").statistic
                r.check(
                    "numeric_shift",
                    d >= 0.3,
                    "Numeric distributions differ",
                    "Compare quantiles and evaluate performance by cohort.",
                    c,
                    evidence=f"KS distance {d:.3f}",
                )
    elif not numeric(x) and not numeric(y):
        r.check(
            "unseen",
            y.notna() & ~y.isin(x),
            "Categories absent from training",
            "Handle unknown values in the fitted encoder.",
            c,
            "test",
            "info",
        )
        if min(x.count(), y.count()) >= 30 and x.nunique() <= 50:
            tv = (
                x.value_counts(normalize=True)
                .sub(y.value_counts(normalize=True), fill_value=0)
                .abs()
                .sum()
                / 2
            )
            r.check(
                "category_shift",
                tv >= 0.3,
                "Category proportions differ",
                "Inspect split selection and cohort representation.",
                c,
                evidence=f"Total variation {tv:.3f}",
            )


def proxies(r, c, x, y):
    valid = x.notna() & y.notna()
    u, v = x[valid], y[valid]
    if y.count() >= 20 and y.nunique() == 2:
        mask = x.isna()[y.notna()]
        r.check(
            "missing_proxy",
            mask.nunique() == 2 and y[y.notna()].groupby(mask).nunique().max() == 1,
            "Missingness determines the label",
            "Inspect outcome-dependent collection before imputing.",
            c,
            "train",
        )

    if v.nunique() < 2:
        return
    same = (u.astype(object) == v.astype(object)).all()
    r.check(
        "target_copy",
        same and len(u) >= 3,
        "Feature equals target on observed pairs",
        "Remove label copies and audit upstream joins.",
        c,
        "train",
        evidence=f"{len(u)} pairs",
    )
    if len(u) >= 20 and not same:
        if numeric(u) and numeric(v) and u.nunique() > 1:
            p = pd.Series(floats(u)).replace([np.inf, -np.inf], np.nan)
            q = pd.Series(floats(v)).replace([np.inf, -np.inf], np.nan)
            if (p.notna() & q.notna()).sum() >= 20 and p.std() > 0 and q.std() > 0:
                corr = p.corr(q)
                r.check(
                    "correlation",
                    abs(corr) >= 0.98,
                    "Nearly linear relationship with target",
                    "Check for transformed labels and run an ablation.",
                    c,
                    "train",
                    evidence=f"Pearson r {corr:.4f}",
                )
        if 1 < u.nunique() <= len(u) / 5:
            groups = v.groupby(u, observed=True)
            r.check(
                "mapping",
                groups.size().min() >= 3 and groups.nunique().max() == 1,
                "Repeated values determine the label",
                "Verify availability at prediction time. Fit target encoders out of fold.",
                c,
                "train",
            )


def quality(r, df, cols, scope):
    seen = {}
    for c in cols:
        s = df[c]

        def check(code, condition, desc, fix, severity="warning", c=c):
            r.check(code, condition, desc, fix, c, scope, severity)

        check(
            "empty_column",
            s.isna().all(),
            "Entire column missing",
            "Repair the export or drop the feature.",
        )
        check(
            "constant",
            s.nunique() == 1,
            "Single observed value",
            "Review variance and any informative missingness.",
            "info",
        )
        check(
            "sparse",
            0.5 <= s.isna().mean() < 1,
            "At least half missing",
            "Inspect how this field is collected.",
        )
        if numeric(s):
            check(
                "infinite",
                np.isinf(floats(s)),
                "Infinite values",
                "Guard division and log transforms.",
            )
        else:
            canonical = s.astype("string").str.strip().str.casefold()
            check(
                "category_alias",
                canonical.nunique() < s.nunique(),
                "Category spelling differs by case or padding",
                "Check category semantics before trimming and folding case.",
                "info",
            )
            check(
                "blank",
                s.astype("string").str.strip().eq("").fillna(False),
                "Whitespace or empty strings",
                "Standardise missing value markers.",
                "info",
            )
        if scope == "train":
            h = int(pd.util.hash_pandas_object(s, index=False).sum())
            r.checked.add("duplicate_column")
            if h in seen:
                check(
                    "duplicate_column",
                    s.equals(df[seen[h]]),
                    "Identical to " + seen[h],
                    "Remove redundant features.",
                    "info",
                )
            else:
                seen[h] = c
            check(
                "identifier",
                len(s) >= 20
                and s.nunique() == len(s)
                and (c.lower().endswith("id") or not numeric(s)),
                "Possible row identifier",
                "Exclude raw keys and split by entity.",
                "info",
            )
    r.check(
        "empty_row",
        df[cols].isna().all(axis=1),
        "All features missing",
        "Review failed joins and remove unusable records.",
        scope=scope,
    )


def names(value):
    return [value] if isinstance(value, str) else list(value or [])


def audit(
    train,
    test,
    *,
    target=None,
    group=None,
    timestamp=None,
    label_time=None,
    available_at=None,
    sample_id=None,
    gap=None,
    features=None,
    exclude=(),
    near=None,
    task="auto",
    policy=None,
    preset="standard",
    probes=False,
    text=None,
    probability=None,
    slices=None,
):
    """Compare two DataFrames or CSV paths. Each group column must be disjoint independently."""
    from .planning import PRESETS

    if preset not in PRESETS:
        raise ValueError("Unknown preset")
    inputs = dict(group=group, timestamp=timestamp, target=target, policy=policy)
    for role in PRESETS[preset][1]:
        if not inputs[role]:
            raise ValueError(f"{preset} requires {role}")
    if preset in ("research", "competition"):
        probes = True
    a, b = frame(train), frame(test)
    groups = names(group)
    policy = {} if policy is None else policy
    options(policy, "columns keys rows ordered sums references weight geo lineage")
    if "weight" in policy and not isinstance(policy["weight"], str):
        raise ValueError("Provide one weight column name")
    available_at = names(available_at)
    required = groups + available_at + names(sample_id) + names(policy.get("weight"))
    roles = (
        required
        + [c for c in (target, timestamp, label_time) if c is not None]
        + names(exclude)
    )
    if len(set(roles)) != len(roles) or not set(roles) <= set(a):
        raise ValueError("Role columns must be distinct and present in train")
    if not set(required + ([timestamp] if timestamp else [])) <= set(b):
        raise ValueError("Missing test group or timestamp")
    if (gap is not None or label_time or available_at) and not timestamp:
        raise ValueError("Specify timestamp for temporal checks")
    slices = names(slices)
    logs = slices + names(probability)
    if logs and (
        not probability
        or not target
        or task == "regression"
        or len(set(logs)) != len(logs)
        or set(logs) & set(roles)
        or not set(logs) <= set(b)
    ):
        raise ValueError(
            "Provide unique test probability and slice columns with a binary target"
        )
    roles += logs
    gap = pd.Timedelta(gap) if gap is not None else pd.Timedelta(0)
    if (
        pd.isna(gap)
        or gap < pd.Timedelta(0)
        or (
            near is not None
            and not isinstance(near, NearProfile)
            and (not np.isfinite(near) or near < 0)
        )
    ):
        raise ValueError("Invalid gap or near threshold")
    if task not in ("auto", "classification", "regression"):
        raise ValueError("Unknown task")
    wanted = (
        names(features) if features is not None else [c for c in a if c not in roles]
    )
    if (
        set(wanted) & set(roles)
        or not set(wanted) <= set(a)
        or len(set(wanted)) != len(wanted)
    ):
        raise ValueError("Check feature names and roles")
    cols = [c for c in wanted if c in b]
    if not cols:
        raise ValueError("No shared features")
    r = Report(len(a), len(b), cols, fail_on=PRESETS[preset][0])
    for c in wanted:
        r.check(
            "missing_feature",
            c not in b,
            "Training feature missing in test",
            "Align feature schemas before evaluation.",
            c,
            "test",
            "critical",
        )
    if features is None:
        for c in b:
            r.check(
                "extra_feature",
                c not in a and c not in logs,
                "Test-only column",
                "Use the same fitted feature pipeline.",
                c,
                "test",
            )
    r.check(
        "order",
        cols != [c for c in b if c in cols],
        "Feature order differs",
        "Select by column name before converting to arrays.",
    )
    for scope, df in [("train", a), ("test", b)]:
        quality(r, df, cols, scope)
        if sample_id:
            ids = df[sample_id]
            r.check(
                "missing_id",
                ids.isna(),
                "Missing sample ID",
                "Repair missing keys before linking records.",
                sample_id,
                scope,
            )
            r.check(
                "duplicate_id",
                ids.notna() & ids.duplicated(),
                "Repeated sample ID",
                "Check join cardinality and sample granularity.",
                sample_id,
                scope,
                "critical",
            )
        for g in groups:
            r.check(
                "missing_group",
                df[g].isna(),
                "Unknown group membership",
                "Resolve missing identities before splitting.",
                g,
                scope,
            )
        if target and target in df:
            r.check(
                "missing_target",
                df[target].isna(),
                "Labels missing",
                "Exclude unlabelled rows from supervised scoring.",
                target,
                scope,
            )
            r.check(
                "single_target",
                df[target].nunique() < 2,
                "Insufficient target variation",
                "Inspect labels and split composition.",
                target,
                scope,
            )
    for g in groups:
        r.check(
            "group_overlap",
            b[g].notna() & b[g].isin(a[g]),
            "Shared entities across splits",
            "Use GroupShuffleSplit or GroupKFold for unseen-entity evaluation.",
            g,
            "test",
            "critical",
        )
    if sample_id:
        r.check(
            "id_overlap",
            b[sample_id].notna() & b[sample_id].isin(a[sample_id]),
            "Sample IDs repeated across splits",
            "Rebuild partitions using unique sample keys.",
            sample_id,
            "test",
            "critical",
        )
    if not groups:
        r.notes.append(
            "Entity isolation unchecked. Supply group for repeated subjects."
        )
    if timestamp:
        temporal(r, a, b, timestamp, label_time, gap, available_at)
    else:
        r.notes.append(
            "Chronology unchecked. Supply timestamp for prospective evaluation."
        )
    if target:
        y = a[target]
        if target not in b:
            r.notes.append("Unlabelled test split. Test label checks skipped.")
        classification = task == "classification" or (
            task == "auto"
            and (not numeric(y) or y.nunique() <= min(20, max(2, len(y) // 5)))
        )
        if classification:
            counts = y.value_counts().loc[lambda s: s > 0]
            r.check(
                "imbalance",
                len(counts) > 1 and counts.max() / counts.sum() >= 0.9,
                "One class dominates training",
                "Report per-class recall and compare a majority baseline.",
                target,
                "train",
            )
            r.check(
                "rare_class",
                bool((counts < 5).any()),
                "Fewer than five training examples for a class",
                "Check fold support before stratifying.",
                target,
                "train",
                "info",
            )
            if target in b:
                z = b[target]
                if min(y.count(), z.count()) >= 30:
                    tv = (
                        y.value_counts(normalize=True)
                        .sub(z.value_counts(normalize=True), fill_value=0)
                        .abs()
                        .sum()
                        / 2
                    )
                    r.check(
                        "label_shift",
                        tv >= 0.2,
                        "Class proportions differ",
                        "Inspect sampling and report class-conditional metrics.",
                        target,
                        evidence=f"Total variation {tv:.3f}",
                    )
                r.check(
                    "new_class",
                    z.notna() & ~z.isin(y),
                    "Untrained classes in evaluation",
                    "Review label vocabulary and split coverage.",
                    target,
                    "test",
                    "critical",
                )
                r.check(
                    "absent_class",
                    y.notna() & ~y.isin(z),
                    "Training classes absent from evaluation",
                    "Ensure holdout supports class-specific metrics.",
                    target,
                    "train",
                )
    else:
        r.notes.append(
            "Target checks disabled. Supply target to exclude labels from matching."
        )
    overlap(r, a, b, cols, target, near, len(cols) != len(wanted))
    for c in cols:
        r.check(
            "type_change",
            numeric(a[c]) != numeric(b[c]),
            "Numeric type differs across splits",
            "Declare a common schema when loading.",
            c,
        )
        if preset == "quick":
            continue
        distribution(r, c, a[c], b[c])
        if target:
            proxies(r, c, a[c], a[target])
    if preset == "quick":
        r.notes.append("Quick mode skips drift, proxies and extended screens.")
    else:
        screen(r, a, b, target, classification if target else False, groups, timestamp)
    apply_policy(r, a, b, policy, sample_id)
    if probability:
        predictions(r, a, b, target, probability, slices)
    if probes or text:
        from .probes import probe

        probe(r, a, b, target, classification if target else False, names(text), probes)
    if groups and timestamp:
        for finding in r.findings:
            if finding.code in ("group_overlap", "time_overlap"):
                finding.action = "Choose a chronological cutoff. Evaluate only later entities absent from training. Recheck class support and label availability."
    r.findings.sort(key=lambda f: LEVELS.index(f.severity))
    return r
