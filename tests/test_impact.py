import json

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import leaklens as ll


def data(n=240):
    i = np.arange(n)
    return pd.DataFrame(
        {
            "x": np.zeros(n),
            "copy": i % 2,
            "y": i % 2,
            "id": i // 2,
            "t": pd.date_range("2020-01-01", periods=n),
        }
    )


def tree():
    return DecisionTreeClassifier(random_state=7)


def test_paired_bootstrap_and_randomization():
    cfg = dict(
        target="y",
        group="id",
        features=["x", "copy"],
        ablate="copy",
        bootstrap=200,
        permutations=199,
    )
    a = ll.impact(tree(), data(), **cfg)
    assert a == ll.impact(tree(), data(), **cfg)
    r = a["splits"]["group"]
    assert r["uncertainty"]["unit"] == "group"
    assert r["uncertainty"]["units"] == 30
    assert r["uncertainty"]["intervals"]["ablation_drop"] == [0.5, 0.5]
    assert 0.005 <= r["paired_p"] < 0.05
    assert r["ablation_score"] == 0.5
    json.dumps(a, allow_nan=False)


def test_equal_models_paired_effect():
    r = ll.impact(
        tree(),
        data(),
        target="y",
        features=["copy", "x"],
        ablate="x",
        bootstrap=100,
        permutations=99,
    )
    row = r["splits"]["random"]
    assert row["paired_p"] == 1
    assert row["uncertainty"]["intervals"]["ablation_drop"] == [0, 0]
    assert row["uncertainty"]["unit"] == "row"


def test_time_uncertainty_needs_blocks():
    cfg = dict(target="y", timestamp="t", features=["x", "copy"], bootstrap=100)
    time = ll.impact(tree(), data(), **cfg)["splits"]["time"]
    assert "intervals" not in time["uncertainty"]
    assert "block" in time["uncertainty"]["reason"]
    row = ll.impact(tree(), data(), block_size=6, **cfg)["splits"]["time"]
    assert row["uncertainty"]["unit"] == "time_block"
    assert row["uncertainty"]["units"] == 10
    assert row["uncertainty"]["intervals"]["score"] == [1, 1]


def test_sparse_groups_no_precision():
    df = data(24)
    r = ll.impact(
        tree(), df, target="y", features=["x", "copy"], group="id", bootstrap=100
    )
    assert "reason" in r["splits"]["group"]["uncertainty"]


@pytest.mark.parametrize(
    "bad",
    [
        {"bootstrap": -1},
        {"confidence": 1},
        {"permutations": 50},
        {"block_size": 0},
        {"bootstrap": True},
        {"features": ["x", "x"]},
    ],
)
def test_bad_arguments(bad):
    with pytest.raises(ValueError):
        ll.impact(tree(), data(), target="y", **bad)


def test_nested_group_isolation():
    from sklearn.base import BaseEstimator, ClassifierMixin

    seen = []

    class Recorder(ClassifierMixin, BaseEstimator):
        def __init__(self, k=0):
            self.k = k

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            self.groups = set(X.index // 2)
            return self

        def predict(self, X):
            assert not self.groups.intersection(X.index // 2)
            seen.append(len(X))
            return X["copy"].to_numpy()

    r = ll.nested_impact(
        Recorder(),
        data(),
        target="y",
        features=["x", "copy"],
        group="id",
        param_grid={"k": [1, 2]},
        outer=4,
        inner=3,
    )
    assert len(seen) == 4 * (3 * 2 + 1)
    assert r["mean_score"] == 1 and r["evaluated"] == 240
    assert all(
        f["best_params"]["k"] in (1, 2) and f["shared_groups"] == 0 for f in r["folds"]
    )
    json.dumps(r, allow_nan=False)


def test_nested_time_is_strict_and_purged():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class Chronology(ClassifierMixin, BaseEstimator):
        def __init__(self, k=0):
            self.k = k

        def fit(self, X, y):
            self.last = X.x.max()
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            assert X.x.min() > self.last + 2
            return X["copy"].to_numpy()

    a = data()
    a["x"] = np.arange(len(a)) // 2
    a["t"] = pd.to_datetime(a.x, unit="D")
    result = ll.nested_impact(
        Chronology(),
        a.sample(frac=1, random_state=0),
        target="y",
        timestamp="t",
        features=["x", "copy"],
        param_grid={"k": [1]},
        outer=3,
        inner=2,
        gap=2,
    )
    assert result["mean_score"] == 1 and result["evaluated"] == 180


def test_invalid_fold_support():
    with pytest.raises(ValueError, match="class"):
        ll.nested_impact(
            tree(),
            data().assign(id=data().y),
            target="y",
            group="id",
            param_grid={"max_depth": [1, 2]},
            outer=2,
        )


def test_curve():
    a = pd.DataFrame({"x": np.arange(100) * 10.0, "y": np.arange(100) % 2})
    b = a.assign(x=a.x + 1, y=1 - a.y)
    before = a.copy()
    clf = KNeighborsClassifier(n_neighbors=1)
    cfg = dict(target="y", levels=[0, 0.25, 0.5, 1.0], repeats=3, seed=8)
    result = ll.contamination_curve(clf, a, b, **cfg)
    assert result == ll.contamination_curve(clf, a, b, **cfg)
    rows = result["curve"]
    assert [r["copies"] for r in rows] == [0, 25, 50, 100]
    assert rows[0]["mean_score"] == 0 and rows[-1]["mean_score"] == 1
    assert rows[-1]["mean_change"] == 1 and rows[0]["mean_change"] == 0
    assert not hasattr(clf, "_fit_X")
    pd.testing.assert_frame_equal(before, a)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "bad",
    [{"levels": [0.1, 0.1]}, {"levels": [-0.1]}, {"repeats": 0}, {"levels": [1.1]}],
)
def test_bad_curve(bad):
    a = data()
    with pytest.raises(ValueError):
        ll.contamination_curve(tree(), a[:160], a[160:], target="y", **bad)


def test_curve_rejects_existing_matches():
    with pytest.raises(ValueError, match="overlap"):
        ll.contamination_curve(
            tree(), data(), data(), target="y", features=["x", "copy"]
        )


def test_cli_runs(tmp_path):
    import subprocess
    import sys

    df = data()
    df.x = np.arange(len(df))
    path = tmp_path / "dev.csv"
    other = tmp_path / "validation.csv"
    df.to_csv(path, index=False)
    df.iloc[:60].assign(x=np.arange(60) + 500).to_csv(other, index=False)

    def run(command, *args):
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "leaklens",
                    command,
                    str(path),
                    *args,
                    "--features",
                    "x",
                    "copy",
                    "--target",
                    "y",
                ],
                text=True,
            )
        )

    assert (
        run(
            "impact",
            "--html",
            str(tmp_path / "report.html"),
            "--group",
            "id",
            "--bootstrap",
            "100",
            "--ablate",
            "copy",
        )["splits"]["group"]["score"]
        == 1
    )
    assert "Balanced accuracy" in (tmp_path / "report.html").read_text()
    assert (
        run("nested", "--group", "id", "--outer", "3", "--inner", "2")["evaluated"]
        == 240
    )
    assert (
        run("contaminate", str(other), "--levels", "0.2", "--repeats", "1")["curve"][
            -1
        ]["copies"]
        == 12
    )


def test_temporal_and_group_support():
    df = data()
    df["id"] = np.arange(len(df)) % 12
    row = ll.impact(
        tree(),
        df,
        target="y",
        features=["x", "copy"],
        group="id",
        timestamp="t",
        bootstrap=100,
        block_size=6,
    )["splits"]["time"]
    assert "span" in row["uncertainty"]["reason"]


def test_heldout_data_not_mutated():
    a = data()
    b = a.assign(x=np.arange(len(a)) + 300)
    original = b.copy()
    result = ll.contamination_curve(
        tree(), a, b, target="y", features=["id", "copy", "x"], levels=[0.1], repeats=1
    )
    assert result["curve"][1]["fraction"] == 0.1
    pd.testing.assert_frame_equal(b, original)


def test_nested_no_timestamps_in_features():
    with pytest.raises(ValueError):
        ll.nested_impact(
            tree(),
            data(),
            target="y",
            timestamp="t",
            features=["t"],
            param_grid={"max_depth": [1]},
        )


def test_curve_matches_same_class_counts():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class Check(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            assert len(X) == 120
            assert X.index.equals(y.index)
            assert y.sum() == 60
            assert (X["copy"] == y).all()
            return self

        def predict(self, X):
            assert len(X) == 60
            return X["copy"].to_numpy()

    a = data(180)
    r = ll.contamination_curve(
        Check(),
        a[:120],
        a[120:],
        target="y",
        features=["id", "x", "copy"],
        levels=[0.2, 1.0],
        repeats=2,
    )
    assert r["fits"] == 6


def test_bootstrap_underpowered():
    r = ll.impact(tree(), data(), target="y", features=["copy", "x"], bootstrap=5)
    assert r["splits"]["random"]["uncertainty"]["valid_draws"] == 5
    assert "intervals" not in r["splits"]["random"]["uncertainty"]


def test_duplicate_aware_holdout():
    a = data(400)
    a.x = np.arange(len(a)) // 2
    df = pd.concat([a, a], ignore_index=True)
    r = ll.impact(tree(), df, target="y", features=["x", "copy"], deduplicate=True)
    assert r["splits"]["random"]["matching_test_rows"] > 0
    assert r["splits"]["deduplicated"]["matching_test_rows"] == 0
    assert r["splits"]["deduplicated"]["test"] == r["splits"]["random"]["test"]
    assert r["splits"]["deduplicated"]["train"] < r["splits"]["random"]["train"]


def test_default_curve_small_data():
    a = data(80)
    r = ll.contamination_curve(
        tree(), a[:60], a[60:], target="y", features=["id", "copy"], repeats=1
    )
    assert r["curve"][0]["copies"] == 0 and len(r["curve"]) >= 2


def test_html_reports():
    a = data()
    impact = ll.impact(
        tree(), a, target="y", features=["copy", "x"], ablate="copy", bootstrap=100
    )
    curve = ll.contamination_curve(
        tree(),
        a[:160],
        a[160:],
        target="y",
        features=["id", "copy"],
        levels=[0.1, 0.5],
        repeats=1,
    )
    nested = ll.nested_impact(
        tree(),
        a,
        target="y",
        features=["copy"],
        param_grid={"max_depth": [1, 2]},
        outer=2,
        inner=2,
    )
    nested["folds"][0]["best_params"]["note"] = "<script>X</script>"
    for report in [impact, curve, nested]:
        html = ll.experiment_html(report)
        assert (
            "<script>X" not in html and "<table" in html and "Balanced accuracy" in html
        )
        assert "http://" not in html and "https://" not in html
    assert "50.0%" in ll.experiment_html(impact)
    assert "&lt;script&gt;" in ll.experiment_html(nested)


def test_single_group_is_skipped():
    a = data().assign(id=0)
    r = ll.impact(tree(), a, target="y", group="id", features=["copy", "x"])
    assert "group" in r["skipped"] and "random" in r["splits"]


def test_unsupported_prediction_shape():
    class Bad(DecisionTreeClassifier):
        def predict(self, X):
            return super().predict(X).reshape(-1, 1)

    r = ll.impact(Bad(), data(), target="y", features=["copy"], bootstrap=100)
    assert r["splits"]["random"]["uncertainty"]["intervals"]["score"] == [1, 1]


def test_cli_preserves_existing_files(tmp_path, monkeypatch):
    import sys

    from leaklens.experiment_cli import run

    path = tmp_path / "dev.csv"
    data().to_csv(path, index=False)
    for output in (tmp_path / "alias.html", path):
        if output != path:
            output.hardlink_to(path)
        original = path.read_bytes()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "leaklens",
                "impact",
                str(path),
                "--features",
                "copy",
                "--target",
                "y",
                "--html",
                str(output),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            run("impact")
        assert exc.value.code == 2 and path.read_bytes() == original
        assert output.exists()
