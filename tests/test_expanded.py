import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from leaklens import audit, audit_cv, audit_images

D = pd.DataFrame


def check(report, expected):
    found = {f.code for f in report.findings}
    assert set(expected.split()) <= found
    assert all(f.action and f.description for f in report.findings)
    json.loads(report.to_json())
    return found


def standard():
    x = np.arange(100, dtype=float)
    a = D(
        dict(
            x=x,
            z=2 * x,
            y=x**4,
            s=[" a ", "null", "１２", "bad\x00"] + ["2"] * 96,
            cat=["a"] * 99 + ["b"],
            w=[1, 2, 3, 4] * 24 + [1, 2, 3, 1000],
        )
    )
    b = a.assign(
        z=-x * 20,
        x=x + 200,
        cat=["long-string-" + str(i) for i in range(100)],
        y=x**4 + 1e10,
    )
    yield check(
        audit(a, b, target="y", task="regression"),
        "null_token mixed_numeric padding control_char unicode_variant dominant_value minority_category lost_category cardinality_shift length_shift extreme_value scale_shift wasserstein rank_proxy redundant_numeric dependency_shift regression_shift",
    )
    a = D(dict(x=[1] * 60, y=[0] * 58 + [1, 0], g=["a"] * 60, cat=["a", "b"] * 30))
    yield check(
        audit(a, a.assign(cat="c"), target="y", group="g"),
        "within_conflict group_dominance class_group_support js_distance",
    )
    a = D(
        dict(
            x=[1, 2, 3, 4],
            y=[1, 2, 3, np.inf],
            t=["2020-01-03", "2020-01-01", "2020-01-03", "2020-01-08"],
        )
    )
    yield check(
        audit(a, a.assign(y="a"), target="y", timestamp="t"),
        "time_reversal repeated_time irregular_time nonfinite_label label_type",
    )


def test_standard():
    list(standard())


def test_healthy_numeric():
    rng = np.random.default_rng(42)
    a = D(rng.uniform(size=(1000, 4)), columns=list("abcd"))
    assert not audit(a[:500], a[500:]).findings


def contracts():
    a = D(
        dict(
            id=[1, 2, 3],
            x=[1, 1, None],
            z=[0, 0, 0],
            w=[-1, 0, 5],
            lat=[0, 100, 2],
            lon=[0, 1, 2],
        )
    )
    b = a.assign(id=[2, 4, 5], w=[1, 0, 0])
    policy = {
        "columns": {
            "x": {
                "required": True,
                "allowed": [2],
                "bounds": [2, 4],
                "pattern": "abc",
                "length": [5, 8],
                "unique": True,
                "kind": "string",
                "coverage": 1,
                "distinct": [2, 3],
            },
            "absent": {},
        },
        "rows": [10, 20],
        "keys": [["x", "z"]],
        "ordered": [["x", "z"]],
        "sums": [{"columns": ["x", "z"], "total": 5}],
        "references": {"id": [1, 2]},
        "weight": "w",
        "geo": {"lat": "lat", "lon": "lon", "km": 1},
        "lineage": {
            "fit_ids": [1, 2, 9],
            "holdout_used": True,
            "in_sample_encoding": True,
            "resampled_before_split": True,
        },
    }
    r = audit(a, b, sample_id="id", policy=policy)
    assert "w" not in r.features
    yield check(
        r,
        "required_column required_value domain bounds format length unique kind completeness cardinality row_count compound_key key_overlap ordered_pair row_sum foreign_key invalid_weight zero_weight effective_sample fit_overlap fit_unknown holdout_reuse target_encoding pre_split_resampling invalid_coordinate spatial_overlap",
    )


def test_contracts():
    list(contracts())


@pytest.mark.parametrize(
    "bad",
    [
        {"unknown": True},
        {"columns": {"x": {"minn": 1}}},
        {"lineage": {"fit_ids": [0]}},
        {"rows": [10, 2]},
    ],
)
def test_bad_policy(bad):
    with pytest.raises(ValueError):
        audit(D({"x": [1]}), D({"x": [2]}), policy=bad)


def test_valid_contracts():
    a = D({"x": [2, 3], "id": [1, 2]})
    b = D({"x": [4, 5], "id": [3, 4]})
    r = audit(
        a,
        b,
        sample_id="id",
        policy={
            "columns": {"x": {"kind": "integer", "bounds": [1, 5]}},
            "keys": [["id"]],
            "lineage": {"fit_ids": [1, 2]},
        },
    )
    assert not r.failed()


def prediction_cases():
    y = np.arange(100) % 2
    a = D({"x": range(100), "y": y})
    b = a.assign(p=np.where(y, 0.01, 0.99), region=["a"] * 50 + ["b"] * 49 + [None])
    b.loc[0, "p"] = 2
    yield check(
        audit(a, b, target="y", probability="p", slices=["region"]),
        "invalid_probability confident_error calibration_gap baseline_loss missing_slice",
    )
    b = b.assign(region=["a"] * 45 + ["b"] * 45 + ["c"] * 10, p=0.2)
    yield check(
        audit(a, b, target="y", probability="p", slices="region"),
        "small_slice prediction_collapse",
    )
    b.loc[:44, "p"] = 0.9
    yield check(
        audit(a, b, target="y", probability="p", slices="region"),
        "recall_gap false_positive_gap selection_gap",
    )
    b.loc[:44, "p"] = y[:45]
    yield check(
        audit(a, b, target="y", probability="p", slices="region"), "accuracy_gap"
    )


def test_prediction_cases():
    list(prediction_cases())


def test_healthy_predictions():
    a = D({"x": range(100), "y": np.arange(100) % 2})
    b = a.assign(x=a.x + 100, p=a.y)
    r = audit(a, b, target="y", probability="p")
    assert r.features == ["x"]
    assert not {"baseline_loss", "confident_error", "calibration_gap"} & {
        f.code for f in r.findings
    }
    assert r.metrics["brier"] == 0


def test_policy_cli(tmp_path):
    import subprocess
    import sys

    p = tmp_path / "policy.json"
    p.write_text('{"rows":[100,500]}')
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "leaklens",
            "examples/train.csv",
            "examples/test.csv",
            "--policy",
            str(p),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and "row_count" in result.stdout


def media(tmp_path):
    p = tmp_path / "a.png"
    q = tmp_path / "b.png"
    Image.new("L", (8, 8), color=120).save(p)
    Image.new("RGB", (8, 8), color=(120, 120, 120)).save(q)
    yield check(
        audit_images([p], [q, tmp_path / "broken.jpg"]),
        "image_near image_invalid image_uniform image_small image_pixels image_mode",
    )


def probes():
    rng = np.random.default_rng(42)
    a = D({"x": rng.normal(size=240), "z": rng.normal(size=240)})
    a["y"] = (a.x > 0).astype(int)
    a["note"] = [
        "This is an example of a long text documenting a rare event " + str(i)
        for i in range(len(a))
    ]
    b = a.assign(x=100, z=200, note=a.note + "!")
    r = audit(a, b, target="y", probes=True, text="note")
    yield check(r, "adversarial_shift single_feature isolation_outlier text_near")

    class Split:
        def split(self, *args):
            yield [0, 1, 1], [1, 2]

    yield check(audit_cv(a, Split())[0], "cv_overlap cv_repeated_index")


def test_media_and_probes(tmp_path):
    list(media(tmp_path))
    list(probes())


def test_probe_clean():
    rng = np.random.default_rng(5)
    a = D(rng.normal(size=(500, 3)), columns=list("xyz"))
    r = audit(a[:250], a[250:], probes=True)
    assert "adversarial_shift" in r.checked
    assert "adversarial_shift" not in {f.code for f in r.findings}


def test_protect_policy(tmp_path):
    import subprocess
    import sys

    p = tmp_path / "rules.json"
    p.write_text("{}")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "leaklens",
            "examples/train.csv",
            "examples/test.csv",
            "--policy",
            str(p),
            "--json",
            str(p),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and p.read_text() == "{}"


@pytest.mark.parametrize(
    "bad",
    [
        {"columns": []},
        {"columns": {"x": {"unique": "no"}}},
        {"keys": [["x", "x"]]},
        {"references": []},
        {"sums": [{"columns": ["x"]}]},
        {"weight": ["x"]},
    ],
)
def test_bad_structure(bad):
    with pytest.raises(ValueError):
        audit(D({"x": [1], "z": [2]}), D({"x": [2], "z": [3]}), policy=bad)


def test_small_slices_no_gap():
    a = D({"x": range(30), "y": np.arange(30) % 2})
    b = a.assign(p=np.arange(30) % 2, s=pd.Categorical(["x"] * 28 + ["y", None]))
    r = audit(a, b, target="y", probability="p", slices="s")
    assert not {"accuracy_gap", "recall_gap", "selection_gap", "false_positive_gap"} & {
        f.code for f in r.findings
    }
    assert "small_slice" in {f.code for f in r.findings}


def test_nulls_and_empty_weights():
    a = D(
        {"x": pd.Series([1, None, 3], dtype="Int64"), "w": [0, 0, 0], "g": [None] * 3}
    )
    r = audit(
        a,
        a,
        group="g",
        policy={"weight": "w", "columns": {"x": {"kind": "integer", "bounds": [1, 3]}}},
    )
    assert "bounds" not in {f.code for f in r.findings}
    assert r.failed()


def test_spatial_crosses_date_line():
    a = D({"lat": [0], "lon": [179.999]})
    b = D({"lat": [0], "lon": [-179.999]})
    r = audit(a, b, policy={"geo": {"lat": "lat", "lon": "lon", "km": 1}})
    assert "spatial_overlap" in {f.code for f in r.findings}


def test_no_geo_overlap():
    a = D({"lat": [0], "lon": [179.999]})
    b = D({"lat": [0], "lon": [0]})
    r = audit(a, b, policy={"geo": {"lat": "lat", "lon": "lon", "km": 1}})
    assert "spatial_overlap" not in {f.code for f in r.findings}
