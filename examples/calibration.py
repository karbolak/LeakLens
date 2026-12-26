"""Compare fixed and calibrated radii with independent controls and planted pairs."""

import csv
import sys

import numpy as np
import pandas as pd

from leaklens import audit, calibrate_near


def located_source(train, test, threshold):
    """Independently verify the planted query against every training row."""
    x = train.to_numpy()
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    distances = np.sqrt(np.mean(((x - test.iloc[0].to_numpy()) / scale) ** 2, axis=1))
    return distances.argmin() == 0 and 0 < distances[0] <= threshold


def sample(rng, rows, dims):
    return pd.DataFrame(
        rng.normal(size=(rows, dims)), columns=[f"x{i}" for i in range(dims)]
    )


def experiment(dims):
    rng = np.random.default_rng(42 + dims)
    # 199 calibration blocks and 200 independent controls of 200 + 200 rows each.
    reference = sample(rng, 399 * 400, dims)
    profile = calibrate_near(reference, train_rows=200, test_rows=200, controls=200)
    for name, radius in [("fixed", 0.015), ("calibrated", profile)]:
        for sigma in [0, 0.001, 0.01]:
            alerted = located = 0
            for seed in range(50):
                generator = np.random.default_rng(seed + 1000)
                train = sample(generator, 200, dims)
                test = sample(generator, 200, dims)
                if sigma:
                    test.iloc[0] = train.iloc[0] + generator.normal(0, sigma, dims)
                report = audit(train, test, near=radius)
                findings = [f for f in report.findings if f.code == "near"]
                alerted += bool(findings)
                if sigma:
                    located += int(
                        located_source(
                            train,
                            test,
                            profile.threshold if name == "calibrated" else radius,
                        )
                    )
            yield [
                dims,
                name,
                profile.threshold if name == "calibrated" else radius,
                sigma,
                50,
                alerted,
                located if sigma else "",
            ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "dimensions",
            "method",
            "threshold",
            "noise_sd",
            "splits",
            "splits_flagged",
            "planted_pairs_located",
        ]
    )
    for d in (2, 6):
        writer.writerows(experiment(d))
