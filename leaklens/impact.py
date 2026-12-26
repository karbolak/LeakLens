"""Re-fit an explicitly supplied classifier on alternative evaluation partitions."""

import numpy as np

from .core import keys, names
from .experiments import design
from .inference import paired_inference, validate_inference


def impact(
    model,
    data,
    *,
    target,
    group=None,
    timestamp=None,
    ablate=(),
    features=None,
    test_size=0.25,
    seed=42,
    joint=False,
    deduplicate=False,
    bootstrap=0,
    confidence=0.95,
    permutations=0,
    block_size=None,
):
    """Compare balanced accuracy across splits. Input estimator is cloned for every fit."""
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    if joint and not (group and timestamp):
        raise ValueError("joint needs group and timestamp")
    df, cols = design(data, target, features, group, timestamp, sort=False)
    drop = names(ablate)
    validate_inference(bootstrap, confidence, permutations, block_size, drop, timestamp)
    keep = [c for c in cols if c not in drop]
    if not keep or not set(drop) <= set(cols) or not 0 < test_size < 1:
        raise ValueError(
            "Select valid predictors, retain at least one, and choose a test fraction in (0,1)"
        )
    y = df[target]
    if y.nunique() < 2:
        raise ValueError("Need at least two classes")
    idx = np.arange(len(df))
    splits = {
        "random": train_test_split(
            idx, test_size=test_size, stratify=y, random_state=seed
        )
    }
    if deduplicate:
        vectors = keys(df[cols])
        train, test = splits["random"]
        held = {vectors[i] for i in test}
        retained = [i for i in train if vectors[i] not in held]
        splits["deduplicated"] = np.asarray(retained, dtype=int), test
    if group and df[group].nunique() > 1:
        splits["group"] = next(
            GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(
                df, y, df[group]
            )
        )
    if timestamp:
        time = df[timestamp]
        if time.isna().any():
            raise ValueError("Missing prediction time")
        boundary = time.sort_values().iloc[int((1 - test_size) * len(df))]
        splits["time"] = idx[time < boundary], idx[time >= boundary]
        if joint:
            early, late = splits["time"]
            unseen = ~df.iloc[late][group].isin(df.iloc[early][group])
            splits["future_new"] = early, late[unseen]
    out = dict(
        metric="balanced_accuracy",
        seed=seed,
        splits={},
        skipped={},
        note="Different splits can change population and difficulty. Ablation is paired within a split. Deduplication preserves random test rows but shrinks training data.",
    )
    if group and "group" not in splits:
        out["skipped"]["group"] = "At least two independent groups are required"
    for label, (left, right) in splits.items():
        if min(y.iloc[left].nunique(), y.iloc[right].nunique()) != y.nunique():
            out["skipped"][label] = "Some classes missing in train or evaluation"
            continue

        predictions = {}

        def score(key, estimator, inputs, train=left, test=right, cache=predictions):
            fitted = clone(estimator).fit(df.iloc[train][inputs], y.iloc[train])
            cache[key] = np.asarray(fitted.predict(df.iloc[test][inputs]))
            if cache[key].shape == (len(test), 1):
                cache[key] = cache[key].ravel()
            return float(balanced_accuracy_score(y.iloc[test], cache[key]))

        row = dict(
            train=len(left),
            test=len(right),
            score=score("score", model, cols),
            baseline=score("baseline", DummyClassifier(strategy="prior"), cols),
        )
        if deduplicate:
            known = {vectors[i] for i in left}
            row["matching_test_rows"] = sum(vectors[i] in known for i in right)
        if group:
            row["shared_groups"] = len(
                set(df[group].iloc[left]) & set(df[group].iloc[right])
            )
        if drop:
            row["ablation_score"] = score("ablation_score", model, keep)
            row["ablation_drop"] = row["score"] - row["ablation_score"]
        if label == "deduplicated":
            row["removed"] = len(splits["random"][0]) - len(left)
            row["score_change"] = row["score"] - out["splits"]["random"]["score"]
        if bootstrap or permutations:
            paired_inference(
                row,
                y.iloc[right],
                predictions,
                groups=df[group].iloc[right] if group else None,
                times=time.iloc[right] if label in ("time", "future_new") else None,
                block_size=block_size,
                seed=seed,
                bootstrap=bootstrap,
                confidence=confidence,
                permutations=permutations,
            )
        out["splits"][label] = row
    return out
