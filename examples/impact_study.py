"""Reproduce a controlled demonstration of copied validation rows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leaklens import contamination_curve, experiment_html


def study():
    rng = np.random.default_rng(42)
    columns = [f"signal_{i}" for i in range(8)]
    train = pd.DataFrame(rng.normal(size=(600, len(columns))), columns=columns)
    validation = pd.DataFrame(rng.normal(size=(200, len(columns))), columns=columns)
    train["label"] = rng.integers(0, 2, size=len(train))
    validation["label"] = rng.integers(0, 2, size=len(validation))
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    return contamination_curve(
        model,
        train,
        validation,
        target="label",
        features=columns,
        levels=[0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75],
        repeats=20,
        seed=42,
    )


def main():
    result = study()
    result["model"] = "1-nearest-neighbor with standard scaling"
    root = Path(__file__).resolve().parent
    (root / "impact-study.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (root / "impact-study.html").write_text(experiment_html(result), encoding="utf-8")
    print(
        "\n".join(
            f"{point['fraction']:.0%} copied: {point['mean_score']:.3f} balanced accuracy"
            for point in result["curve"]
        )
    )


if __name__ == "__main__":
    main()
