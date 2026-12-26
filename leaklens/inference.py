"""Paired inference conditional on fixed validation predictions."""

import numpy as np
import pandas as pd


def validate_inference(
    bootstrap, confidence, permutations, block_size, ablate, timestamp
):
    if any(type(n) is not int or n < 0 for n in (bootstrap, permutations)):
        raise ValueError("Resample counts must be nonnegative integers")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if permutations and not ablate:
        raise ValueError("The paired swap test needs an ablation")
    if block_size is not None and (
        not timestamp or type(block_size) is not int or block_size < 1
    ):
        raise ValueError("Provide a timestamp and positive integer block_size")


def units_for(truth, groups, times, block_size):
    if times is not None:
        if not block_size:
            return (
                None,
                "time_block",
                "Choose a block_size in distinct timestamps to reflect serial dependence.",
            )
        # Ties stay together, even for irregular and unsorted time series.
        units = pd.factorize(times, sort=True)[0] // block_size
        if groups is not None:
            spans = pd.Series(units).groupby(np.asarray(groups)).nunique()
            if spans.max() > 1:
                return (
                    None,
                    "time_block",
                    "Entities span time blocks. A one-way bootstrap cannot preserve both dependencies.",
                )
        return units, "time_block", None
    if groups is not None:
        return pd.factorize(groups)[0], "group", None
    return np.arange(len(truth)), "row", None


def paired_inference(
    row,
    truth,
    predictions,
    *,
    groups,
    times,
    block_size,
    seed,
    bootstrap,
    confidence,
    permutations,
):
    """Use a common resample for every model, preserving group and block membership."""
    units, kind, reason = units_for(truth, groups, times, block_size)
    info = row["uncertainty"] = dict(
        unit=kind, bootstrap=bootstrap, confidence=confidence, permutations=permutations
    )
    if reason:
        info["reason"] = reason
        return
    n = int(units.max()) + 1
    info["units"] = n
    labels, classes = pd.factorize(truth)
    sizes = np.bincount(labels)
    if n < 5 or any(
        len(np.unique(units[labels == i])) < 2 for i in range(len(classes))
    ):
        info["reason"] = (
            "Need at least five units and two distinct units supporting each class."
        )
        return
    correct = {
        key: (values == np.asarray(truth)).astype(float)
        for key, values in predictions.items()
    }
    boot_rng, swap_rng = map(
        np.random.default_rng, np.random.SeedSequence(seed).spawn(2)
    )
    if bootstrap:
        samples = []
        for _ in range(bootstrap):
            # Weight each row by the number of times its unit was selected.
            weights = np.bincount(boot_rng.integers(n, size=n), minlength=n)[units]
            support = np.bincount(labels, weights=weights)
            if np.any(support == 0):
                continue
            scores = {
                key: float(
                    np.mean(np.bincount(labels, weights=weights * hit) / support)
                )
                for key, hit in correct.items()
            }
            if "ablation_score" in scores:
                scores["ablation_drop"] = scores["score"] - scores["ablation_score"]
            samples.append(scores)
        info["valid_draws"] = len(samples)
        if len(samples) < max(50, 0.9 * bootstrap):
            info["reason"] = (
                "Insufficient complete draws for percentile intervals. Check class support and use at least 50 draws."
            )
        else:
            tail = (1 - confidence) / 2
            info["intervals"] = {
                key: np.quantile(
                    [sample[key] for sample in samples], [tail, 1 - tail]
                ).tolist()
                for key in samples[0]
            }
    if permutations:
        # Swapping predictions within an entire unit negates its signed contribution.
        diff = correct["score"] - correct["ablation_score"]
        contributions = np.bincount(units, weights=diff / sizes[labels] / len(classes))
        observed = abs(contributions.sum())
        extreme = 0
        for _ in range(permutations):
            signs = 2 * swap_rng.integers(2, size=n) - 1
            extreme += abs(np.sum(signs * contributions)) >= observed - 1e-12
        row["paired_p"] = float((1 + extreme) / (1 + permutations))
