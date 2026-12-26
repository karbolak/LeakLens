"""Opt-in probes for numeric and text data. No model is persisted."""

import numpy as np

from .screens import num


def probe(r, a, b, target, classification, text, models):
    try:
        from sklearn.ensemble import IsolationForest, RandomForestClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.neighbors import NearestNeighbors
        from sklearn.tree import DecisionTreeClassifier
    except ImportError as err:
        raise ValueError("Install leaklens[probes] for model and text checks") from err
    for c in text:
        if c not in r.features:
            raise ValueError("Text columns must be shared features")
        train, test = (df[c].astype("string").fillna("").str.strip() for df in (a, b))
        valid = train.str.len() >= 20
        eligible = (test.str.len() >= 20) & ~test.isin(train)
        if not valid.any() or not eligible.any():
            r.notes.append(
                f"{c} needs train and nonidentical test texts of at least 20 characters."
            )
            continue
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
        index = NearestNeighbors(metric="cosine").fit(
            vectorizer.fit_transform(train[valid])
        )
        matches = np.zeros(len(b), bool)
        pairs = []
        indices = np.flatnonzero(eligible)
        refs = np.flatnonzero(valid)
        for start in range(0, len(indices), 128):
            batch = indices[start : start + 128]
            dist, nearest = index.kneighbors(
                vectorizer.transform(test.iloc[batch]), n_neighbors=1
            )
            for i, j, d in zip(batch, nearest[:, 0], dist[:, 0], strict=True):
                if d <= 0.1:
                    matches[i] = True
                    if len(pairs) < 5:
                        pairs.append((int(refs[j]), int(i)))
        r.check(
            "text_near",
            matches,
            "Very similar character n-grams",
            "Review shared templates and group edited versions together.",
            c,
            "test",
            evidence="Cosine ≥ 0.90",
            pairs=pairs,
        )
    if not models:
        return
    cols = [c for c in r.features if num(a[c]) and num(b[c])]
    if not cols:
        r.notes.append("Numeric model probes skipped. No shared numeric inputs.")
        return
    x, y = (df[cols].to_numpy(dtype=float, na_value=np.nan) for df in (a, b))
    train, test = np.isfinite(x).all(axis=1), np.isfinite(y).all(axis=1)
    x, y = x[train], y[test]
    r.notes.append(
        f"Numeric probes use {len(x)} train and {len(y)} test complete rows. Random folds are diagnostic only and may mix groups or dates."
    )
    cv = StratifiedKFold(4, shuffle=True, random_state=42)
    if min(len(x), len(y)) >= 40:
        features = np.vstack([x, y])
        membership = np.repeat([0, 1], [len(x), len(y)])
        clf = RandomForestClassifier(
            n_estimators=60,
            min_samples_leaf=4,
            random_state=42,
            class_weight="balanced",
        )
        auc = cross_val_score(
            clf, features, membership, cv=cv, scoring="roc_auc"
        ).mean()
        r.metrics["split_auc"] = float(auc)
        r.check(
            "adversarial_shift",
            auc >= 0.8,
            "Model distinguishes training and test rows",
            "Inspect source metadata and compare representative subpopulations.",
            evidence=f"Four-fold AUC {auc:.3f}",
        )
        forest = IsolationForest(random_state=42).fit(x)
        threshold = np.quantile(forest.score_samples(x), 0.005)
        unusual = np.zeros(len(b), bool)
        unusual[test] = forest.score_samples(y) < threshold
        r.check(
            "isolation_outlier",
            unusual,
            "Novel numeric combinations",
            "Review extreme rows and score sensitivity to unusual records.",
            scope="test",
            severity="info",
            evidence="Below train 0.5th percentile of isolation score",
        )
    else:
        r.notes.append("Split and isolation models require 40 complete rows per side.")
    if classification:
        labels = a[target][train]
        counts = labels.value_counts()
        if labels.isna().any() or labels.nunique() < 2 or counts[counts > 0].min() < 10:
            r.notes.append(
                "Single-feature probe requires complete labels and ten examples per class."
            )
            return
        tree = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=3, random_state=42, class_weight="balanced"
        )
        for i, c in enumerate(cols):
            score = cross_val_score(
                tree, x[:, [i]], labels.to_numpy(), cv=cv, scoring="balanced_accuracy"
            ).mean()
            r.metrics[f"{c}.balanced_accuracy"] = float(score)
            r.check(
                "single_feature",
                score >= 0.95,
                "One feature predicts almost all classes correctly",
                "Audit feature creation time and evaluate without this input.",
                c,
                "train",
                evidence=f"Four-fold balanced accuracy {score:.3f}",
            )
