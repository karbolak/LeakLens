"""Split-level calibration of numeric near matches using disjoint clean blocks."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest


def nearest(x, y):
    """Distances and original reference positions for each query, including incomplete rows."""
    refs = np.flatnonzero(np.isfinite(x).all(axis=1))
    valid = np.isfinite(y).all(axis=1)
    dist = np.full(len(y), np.inf)
    indices = np.full(len(y), -1, dtype=int)
    if len(refs) and valid.any():
        train = x[refs]
        scale = train.std(axis=0)
        scale[scale == 0] = 1
        raw, idx = cKDTree(train / scale).query(y[valid] / scale)
        dist[valid] = raw / np.sqrt(x.shape[1])
        indices[valid] = refs[idx]
    return dist, indices


def dimensions(train_rows, test_rows, controls, alpha, seed):
    if any(type(n) is not int or n <= 0 for n in (train_rows, test_rows, controls)):
        raise ValueError("Provide positive integer split sizes and control count")
    if (
        type(seed) is not int
        or seed < 0
        or type(alpha) not in (int, float)
        or not 0 < alpha < 1
    ):
        raise ValueError("Use a nonnegative seed and 0 < alpha < 1")


@dataclass(frozen=True)
class NearProfile:
    features: tuple[str, ...]
    train_rows: int
    test_rows: int
    alpha: float
    trials: int
    controls: int
    control_hits: int
    threshold: float
    seed: int
    version: int = 1
    sensitivity: tuple[tuple[float, int], ...] = ()

    def __post_init__(self):
        dimensions(
            self.train_rows, self.test_rows, self.controls, self.alpha, self.seed
        )
        if (
            self.version != 1
            or type(self.trials) is not int
            or self.trials < 1
            or (1 + self.trials) * self.alpha < 1
        ):
            raise ValueError("Unsupported profile or insufficient calibration trials")
        if (
            type(self.control_hits) is not int
            or not 0 <= self.control_hits <= self.controls
        ):
            raise ValueError("Invalid control count")
        if (
            type(self.threshold) not in (int, float)
            or not np.isfinite(self.threshold)
            or self.threshold <= 0
        ):
            raise ValueError("Invalid near threshold")
        if (
            not isinstance(self.features, tuple)
            or not self.features
            or not all(isinstance(c, str) and c for c in self.features)
            or len(set(self.features)) != len(self.features)
        ):
            raise ValueError("Invalid feature names")

        validate_noise([sd for sd, _ in self.sensitivity])
        if any(
            type(n) is not int or not 0 <= n <= self.controls
            for _, n in self.sensitivity
        ):
            raise ValueError("Invalid sensitivity counts")

    @property
    def control_interval(self):
        ci = binomtest(self.control_hits, self.controls).proportion_ci()
        return float(ci.low), float(ci.high)

    @property
    def control_rate(self):
        return self.control_hits / self.controls

    def save(self, path):
        Path(path).write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf8"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("features"), list)
            or "version" not in data
        ):
            raise ValueError("Expected a versioned near profile")
        try:
            data["sensitivity"] = tuple(
                tuple(row) for row in data.get("sensitivity", [])
            )
            return cls(**{**data, "features": tuple(data["features"])})
        except TypeError as exc:
            raise ValueError("Malformed near profile") from exc

    def apply(self, r, x, y, partial):
        if (
            partial
            or tuple(r.features) != self.features
            or (len(x), len(y)) != (self.train_rows, self.test_rows)
        ):
            raise ValueError(
                "Profile requires matching feature order and partition sizes"
            )
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Calibrated near checks require complete finite inputs")
        r.metrics.update(
            near_threshold=self.threshold,
            near_control_rate=self.control_rate,
            near_requested_rate=self.alpha,
        )
        r.notes.append(
            f"Near calibration used {self.trials} clean splits. {self.control_hits}/{self.controls} separate clean controls triggered at a requested split alert rate of {self.alpha:.2%}. This estimate is specific to the reference population."
        )
        lo, hi = self.control_interval
        r.metrics.update(near_control_lower=lo, near_control_upper=hi)
        r.notes.append(
            f"95% exact binomial interval for the clean split alert rate: {lo:.1%} to {hi:.1%}."
        )
        for sd, hits in self.sensitivity:
            r.metrics[f"near_recall_sd_{sd}"] = hits / self.controls
            r.notes.append(
                f"Located {hits}/{self.controls} planted pairs with Gaussian noise SD {sd} in standardized units."
            )
        if self.control_rate > self.alpha:
            r.notes.append(
                "Observed control rate above target. Review the reference population and control sample size before relying on alerts."
            )
        return self.threshold


def validate_noise(noise):
    if any(
        type(sd) not in (int, float) or not np.isfinite(sd) or sd <= 0 for sd in noise
    ) or len(set(noise)) != len(noise):
        raise ValueError("Provide unique positive finite noise levels")


def calibrate_near(
    reference,
    *,
    train_rows,
    test_rows,
    features=None,
    alpha=0.05,
    controls=10,
    seed=42,
    noise=(),
):
    """Randomly partition a clean IID reference pool. Reserve the last blocks for validation."""
    from .core import frame, names, numeric

    dimensions(train_rows, test_rows, controls, alpha, seed)
    validate_noise(noise)
    data = frame(reference)
    cols = list(data) if features is None else names(features)
    if (
        not cols
        or len(set(cols)) != len(cols)
        or not all(c in data and numeric(data[c]) for c in cols)
    ):
        raise ValueError("Select unique numeric features present in the reference data")
    matrix = data[cols].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(matrix).all():
        raise ValueError("Reference features must be complete and finite")
    width = train_rows + test_rows
    trials = len(data) // width - controls
    rank = int(np.floor((trials + 1) * alpha))
    if trials < 1 or rank < 1:
        raise ValueError(
            f"Insufficient clean rows for alpha={alpha} and {controls} control blocks. Supply more data or choose fewer controls."
        )
    order = np.random.default_rng(seed).permutation(len(data))
    minima = []
    for i in range(trials + controls):
        block = matrix[order[i * width : (i + 1) * width]]
        dist, _ = nearest(block[:train_rows], block[train_rows:])
        # Queries with a zero-distance neighbour belong to the separate exact check.
        minima.append(dist[dist > 0].min(initial=np.inf))
    cutoff = np.partition(minima[:trials], rank - 1)[rank - 1]
    if not np.isfinite(cutoff):
        raise ValueError(
            "Not enough positive nearest distances. Check for constant or repeated records."
        )
    threshold = float(np.nextafter(cutoff, 0.0))
    hits = sum(d <= threshold for d in minima[trials:])
    # Reuse control training blocks only after fixing the radius. Keep the
    # source row and noise direction paired across perturbation levels.
    sensitivity = []
    if noise:
        rng = np.random.default_rng(seed + 1)
        detected = np.zeros(len(noise), dtype=int)
        for i in range(trials, trials + controls):
            train = matrix[order[i * width : i * width + train_rows]]
            source = rng.integers(train_rows)
            scale = train.std(axis=0)
            scale[scale == 0] = 1
            direction = rng.normal(size=len(cols)) * scale
            planted = train[source] + np.asarray(noise)[:, None] * direction
            distance, index = nearest(train, planted)
            detected += (index == source) & (distance > 0) & (distance <= threshold)
        sensitivity = [(sd, int(n)) for sd, n in zip(noise, detected, strict=True)]
    return NearProfile(
        tuple(cols),
        train_rows,
        test_rows,
        alpha,
        trials,
        controls,
        int(hits),
        threshold,
        seed,
        sensitivity=tuple(sensitivity),
    )
