"""Opt-in classifier experiments using only explicitly provided development data."""

import numpy as np
import pandas as pd

from .core import frame, keys, names


def design(data, target, features, group=None, timestamp=None, *, sort=True):
    from sklearn.utils.multiclass import type_of_target

    df = frame(data)
    roles = [c for c in (target, group, timestamp) if c is not None]
    if (
        len(set(roles)) != len(roles)
        or not set(roles) <= set(df)
        or df[roles].isna().any().any()
    ):
        raise ValueError("Provide distinct complete role columns")
    cols = (
        names(features) if features is not None else [c for c in df if c not in roles]
    )
    if (
        not cols
        or len(set(cols)) != len(cols)
        or not set(cols) <= set(df)
        or set(cols) & set(roles)
    ):
        raise ValueError("Select unique predictors and exclude all roles")
    y = df[target]
    if type_of_target(y) not in ("binary", "multiclass") or y.nunique() < 2:
        raise ValueError("Provide classification labels with at least two classes")
    if timestamp:
        df = df.copy()
        df[timestamp] = pd.to_datetime(
            df[timestamp], format="mixed", utc=True, errors="raise"
        )
        if df[timestamp].isna().any():
            raise ValueError("Missing prediction time")
        if sort:
            df = df.sort_values(timestamp, kind="stable")
    return df, cols


def partitions(df, target, group, timestamp, count, gap, seed):
    """Yield indices relative to the current subset, including for GridSearchCV."""
    from sklearn.model_selection import (
        StratifiedGroupKFold,
        StratifiedKFold,
        TimeSeriesSplit,
    )

    y = df[target]
    if timestamp:
        times, values = pd.factorize(df[timestamp], sort=True)
        for early, late in TimeSeriesSplit(n_splits=count, gap=gap).split(values):
            train = np.flatnonzero(np.isin(times, early))
            test = np.flatnonzero(np.isin(times, late))
            if group:
                # A group observed during the gap is also a returning entity.
                prior = df.loc[times < late[0], group]
                test = test[~df.iloc[test][group].isin(prior)]
            yield train, test
    elif group:
        if (
            df[group].nunique() < count
            or df.groupby(target, observed=True)[group].nunique().min() < count
        ):
            raise ValueError(
                "Need enough distinct groups per class to support all folds"
            )
        yield from StratifiedGroupKFold(
            n_splits=count, shuffle=True, random_state=seed
        ).split(df, y, df[group])
    else:
        if y.value_counts().loc[lambda s: s > 0].min() < count:
            raise ValueError("Need at least one observation per class per fold")
        yield from StratifiedKFold(
            n_splits=count, shuffle=True, random_state=seed
        ).split(df, y)


def folds(df, target, group, timestamp, count, gap, seed):
    splits = list(partitions(df, target, group, timestamp, count, gap, seed))
    classes = df[target].nunique()
    for i, (left, right) in enumerate(splits, 1):
        if any(df.iloc[part][target].nunique() != classes for part in (left, right)):
            raise ValueError(
                f"Fold {i} lacks class support. Reduce folds or collect more independent examples."
            )
    return splits


def simple_param(value):
    if isinstance(value, np.generic):
        value = value.item()
    if (
        value is None
        or isinstance(value, (bool, int, str))
        or isinstance(value, float)
        and np.isfinite(value)
    ):
        return value
    if isinstance(value, (tuple, list)):
        return [simple_param(v) for v in value]
    return type(value).__name__


def nested_impact(
    model,
    data,
    *,
    target,
    param_grid,
    features=None,
    group=None,
    timestamp=None,
    outer=5,
    inner=3,
    gap=0,
    seed=42,
):
    """Tune only on inner development folds and evaluate once per outer fold."""
    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GridSearchCV, ParameterGrid

    if any(type(n) is not int or n < 2 for n in (inner, outer)):
        raise ValueError("Choose at least two inner and outer folds")
    if type(gap) is not int or gap < 0 or (gap and not timestamp):
        raise ValueError("gap counts distinct time points and requires timestamp")
    df, cols = design(data, target, features, group, timestamp)
    plan = []
    for number, (left, right) in enumerate(
        folds(df, target, group, timestamp, outer, gap, seed), 1
    ):
        dev = df.iloc[left]
        nested = folds(dev, target, group, timestamp, inner, gap, seed + number)
        plan.append((left, right, nested))
    results = []
    for number, (left, right, nested) in enumerate(plan, 1):
        dev, test = df.iloc[left], df.iloc[right]
        search = GridSearchCV(
            clone(model),
            param_grid,
            cv=nested,
            scoring="balanced_accuracy",
            refit=True,
            error_score="raise",
            n_jobs=1,
        )
        search.fit(dev[cols], dev[target])
        score = balanced_accuracy_score(test[target], search.predict(test[cols]))
        record = dict(
            fold=number,
            train=len(left),
            test=len(right),
            score=float(score),
            inner_score=float(search.best_score_),
            best_params={k: simple_param(v) for k, v in search.best_params_.items()},
        )
        if group:
            record["shared_groups"] = len(set(dev[group]) & set(test[group]))
        results.append(record)
    scores = [r["score"] for r in results]
    strategy = (
        ("future_new" if group else "time")
        if timestamp
        else ("group" if group else "stratified")
    )
    return dict(
        metric="balanced_accuracy",
        strategy=strategy,
        seed=seed,
        inner=inner,
        outer=outer,
        gap=gap,
        fits=outer * (inner * len(ParameterGrid(param_grid)) + 1),
        evaluated=sum(r["test"] for r in results),
        mean_score=float(np.mean(scores)),
        fold_sd=float(np.std(scores, ddof=1)),
        folds=results,
        note="Unweighted mean over outer folds. Fold SD describes variation, not a confidence interval. Inner scores were used for selection.",
    )


def contamination_curve(
    model, train, validation, *, target, features=None, levels=None, repeats=5, seed=42
):
    """Replace training rows with same-class validation copies on disposable development data."""
    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score

    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    default_levels = levels is None
    levels = [0, 0.01, 0.05, 0.1, 0.25] if default_levels else list(levels)
    if (
        not levels
        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in levels)
        or len(levels) != len(set(levels))
    ):
        raise ValueError("Choose distinct copy fractions between zero and one")
    a, cols = design(train, target, features)
    b, _ = design(validation, target, cols)
    if set(a[target]) != set(b[target]):
        raise ValueError("Both splits must contain the same classes")
    if set(keys(a[cols])).intersection(keys(b[cols])):
        raise ValueError(
            "Existing feature overlap would confound injected copies. Start with disjoint records."
        )
    if b[cols].duplicated().any():
        raise ValueError(
            "Use unique validation feature vectors so each copy has one source"
        )
    sizes = sorted({0, *[int(np.floor(v * len(b))) for v in levels]})
    if default_levels and len(sizes) == 1:
        sizes.append(1)
    if not default_levels and len(sizes) != len(set(levels) | {0}):
        raise ValueError(
            "Some fractions select the same number of rows. Increase spacing or validation size."
        )
    pool = {
        label: np.flatnonzero(a[target].to_numpy() == label)
        for label in a[target].unique()
    }
    for label, idx in pool.items():
        required = int((b[target] == label).sum())
        if len(idx) < min(required, sizes[-1]):
            raise ValueError(
                "Insufficient same-class training rows for every possible draw. Reduce the maximum or increase training support."
            )
    rng = np.random.default_rng(seed)
    scores = {n: [] for n in sizes}
    for _ in range(repeats):
        queries = rng.permutation(len(b))[: sizes[-1]]
        choices = {label: iter(rng.permutation(idx)) for label, idx in pool.items()}
        removed = [next(choices[label]) for label in b[target].iloc[queries]]
        # Keep training order, sample size, class histogram and estimator seeds fixed across doses.
        estimator = clone(model)
        state = int(rng.integers(2**31))
        estimator.set_params(
            **{
                k: state
                for k, v in estimator.get_params(deep=True).items()
                if k.split("__")[-1] == "random_state" and v is None
            }
        )
        for n in sizes:
            x = a[cols].copy()
            if n:
                replacements = b.iloc[queries[:n]][cols].copy()
                replacements.index = removed[:n]
                x = pd.concat([x.drop(index=removed[:n]), replacements]).sort_index()
            fitted = clone(estimator).fit(x, a[target])
            prediction = fitted.predict(b[cols])
            scores[n].append(float(balanced_accuracy_score(b[target], prediction)))
    curve = []
    for n in sizes:
        change = np.subtract(scores[n], scores[0])
        curve.append(
            dict(
                copies=n,
                fraction=n / len(b),
                mean_score=float(np.mean(scores[n])),
                mean_change=float(change.mean()),
                scores=scores[n],
                paired_changes=change.tolist(),
            )
        )
    return dict(
        metric="balanced_accuracy",
        seed=seed,
        train=len(a),
        validation=len(b),
        repeats=repeats,
        fits=len(sizes) * repeats,
        curve=curve,
        note="Deliberately contaminated development experiment. Changes include both injected copies and displaced training rows. Do not report as generalization performance.",
    )
