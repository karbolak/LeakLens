import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import leaklens as ll


def pool():
    return pd.DataFrame(
        np.random.default_rng(42).normal(size=(600, 2)), columns=["x", "y"]
    )


def profile():
    return ll.calibrate_near(pool(), train_rows=10, test_rows=10, controls=10, seed=12)


def test_disjoint_control_counts_and_rank():
    # One row per side gives unit scaling. Feed pairs in known shuffled order.
    order = np.random.default_rng(7).permutation(12)
    values = np.empty(12)
    values[order] = [0, 4, 0, 1, 0, 3, 0, 2, 0, 0.5, 0, 1]
    result = ll.calibrate_near(
        pd.DataFrame({"x": values}),
        train_rows=1,
        test_rows=1,
        alpha=0.25,
        controls=2,
        seed=7,
    )
    assert result.trials == 4 and result.control_hits == 1
    assert result.threshold == np.nextafter(1.0, 0.0)
    assert result.control_rate == 0.5


def test_roundtrip_and_audit(tmp_path):
    p = profile()
    assert p == profile()
    path = tmp_path / "profile.json"
    p.save(path)
    assert ll.NearProfile.load(path) == p
    a, b = pool()[:10], pool()[10:20].copy()
    b.iloc[0] = a.iloc[1] + 1e-10
    b.iloc[1] = a.iloc[0]
    r = ll.audit(a, b, near=p)
    assert r.metrics["near_threshold"] == p.threshold
    assert "control" in r.html()
    f = next(f for f in r.findings if f.code == "near")
    assert (1, 0) in f.pairs and 1 not in f.positions
    assert json.loads(r.to_json())["metrics"]["near_control_rate"] == p.control_rate


@pytest.mark.parametrize(
    "bad",
    [
        {"alpha": 0.01},
        {"alpha": 1},
        {"controls": 0},
        {"train_rows": 0},
        {"features": ["unknown"]},
    ],
)
def test_bad_request(bad):
    with pytest.raises(ValueError):
        ll.calibrate_near(pool(), **dict({"train_rows": 10, "test_rows": 10}, **bad))


def test_no_positive_distances():
    with pytest.raises(ValueError, match="distance"):
        ll.calibrate_near(pd.DataFrame({"x": [1] * 600}), train_rows=10, test_rows=10)


def test_reject_incompatible_profile():
    p = profile()
    a = pool()[:10]
    for b in [a[:9], a.rename(columns={"x": "z"}), a.assign(x=np.nan)]:
        with pytest.raises(ValueError):
            ll.audit(a, b, near=p)


def test_cli(tmp_path):
    f = tmp_path / "clean.csv"
    pool().to_csv(f, index=False)
    path = tmp_path / "near.json"
    cli = [sys.executable, "-m", "leaklens"]
    args = [
        *cli,
        "calibrate",
        str(f),
        "--train-rows",
        "10",
        "--test-rows",
        "10",
        "--noise",
        "0.001",
        "0.01",
        "--output",
        str(path),
    ]
    subprocess.run(args, check=True)
    before = path.read_bytes()
    assert len(ll.NearProfile.load(path).sensitivity) == 2
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pool()[:10].to_csv(a, index=False)
    pool()[10:20].to_csv(b, index=False)
    run = [*cli, str(a), str(b), "--near-profile", str(path)]
    assert "near_control_rate" in subprocess.check_output(run, text=True)
    assert subprocess.run([*run, "--json", str(path)]).returncode == 2
    assert path.read_bytes() == before


def test_planted_sensitivity():
    p = ll.calibrate_near(pool(), train_rows=10, test_rows=10, noise=[1e-10, 1e6])
    assert p.sensitivity[0] == (1e-10, 10)
    assert p.sensitivity[1] == (1e6, 0)
    assert (
        p.threshold == ll.calibrate_near(pool(), train_rows=10, test_rows=10).threshold
    )
    report = ll.audit(pool()[:10], pool()[10:20], near=p)
    assert report.metrics["near_recall_sd_1e-10"] == 1
    assert "planted" in report.html()


@pytest.mark.parametrize("bad", [[0], [-1], [np.inf], [0.1, 0.1]])
def test_invalid_noise(bad):
    with pytest.raises(ValueError):
        ll.calibrate_near(pool(), train_rows=10, test_rows=10, noise=bad)


def test_profile_control_uncertainty():
    lo, hi = profile().control_interval
    assert 0 <= lo <= profile().control_rate <= hi <= 1 and hi - lo > 0.2


def test_closest_neighbours_first():
    a = pd.DataFrame({"x": [0.0, 1.0]})
    b = pd.DataFrame({"x": [0.04, 0.03, 0.02, 0.01, 0.005, 0.001]})
    f = next(f for f in ll.audit(a, b, near=0.1).findings if f.code == "near")
    assert f.pairs == [(0, 5), (0, 4), (0, 3), (0, 2), (0, 1)]
    assert f.positions == [5, 4, 3, 2, 1] and f.count == 6


def test_benchmark_recovery_outside_preview():
    from examples.calibration import located_source

    a = pd.DataFrame({"x": np.arange(6.0)})
    b = a.copy()
    b["x"] += [0.01, 0.001, 0.002, 0.003, 0.004, 0.005]
    r = ll.audit(a, b, near=0.02)
    assert (0, 0) not in next(f for f in r.findings if f.code == "near").pairs
    assert located_source(a, b, 0.02)
    assert not located_source(a, b, 0.0001)
