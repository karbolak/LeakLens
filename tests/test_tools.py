import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import leaklens as ll


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "leaklens", *args], capture_output=True, text=True
    )


def test_catalog():
    records = ll.catalog()
    assert set(records) == set(
        re.findall(r"`([a-z_]+)`", Path("CHECKS.md").read_text())
    )
    assert "group" in records["group_overlap"]["requires"]
    assert "https://" in str(records["group_overlap"]["sources"])
    assert json.loads(cli("checks", "group_overlap").stdout) == records["group_overlap"]


def test_plan():
    data = pd.DataFrame(
        {
            "patient_id": ["hidden"] * 4,
            "timestamp": ["2020-01-01"] * 4,
            "label": [1, 1, 0, 1],
            "a": [1, 2, 3, 4],
        }
    )
    plan = ll.suggest(data)
    assert plan["roles"] == {
        "group": "patient_id",
        "timestamp": "timestamp",
        "target": "label",
    }
    assert plan["task"] == "classification" and "hidden" not in json.dumps(plan)
    assert "target" not in ll.suggest(data.assign(y=1))["roles"]
    assert ll.suggest(data.assign(y=1), target="y")["roles"]["target"] == "y"
    assert (
        json.loads(cli("plan", "examples/train.csv").stdout)["roles"]["target"]
        == "label"
    )


def test_presets():
    a = pd.DataFrame({"x": range(40), "g": range(40), "y": [0, 1] * 20})
    with pytest.raises(ValueError):
        ll.audit(a, a, preset="medical")
    with pytest.raises(ValueError):
        ll.audit(a, a, preset="timeseries")
    quick = ll.audit(a, a, target="y", group="g", preset="quick")
    assert {"exact", "group_overlap"} <= quick.checked
    assert "rank_proxy" not in quick.checked and "out_of_range" not in quick.checked
    r = ll.audit(a, a, target="y", group="g", preset="medical")
    assert r.failed() and "group_overlap" in r.checked
    out = cli(
        "examples/train.csv",
        "examples/test.csv",
        "--target",
        "label",
        "--group",
        "subject",
        "--preset",
        "agent",
    )
    summary = json.loads(out.stdout)
    assert out.returncode == 1 and summary["counts"]["critical"] >= 1
    assert "positions" not in out.stdout


def test_diff():
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "id": [1, 2, 3]})
    old = ll.audit(a, a, group="id")
    new = ll.audit(a, a.assign(id=[4, 5, 6]), group="id")
    delta = ll.compare(old, new)
    assert any(v["code"] == "group_overlap" for v in delta["resolved"])
    skipped = ll.compare(old, ll.audit(a, a))
    assert any(v["code"] == "group_overlap" for v in skipped["unchecked"])


def test_source_and_notebook(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("""from sklearn.model_selection import train_test_split as split
from sklearn.preprocessing import StandardScaler as Scale
z = Scale().fit_transform(x)
a,b,c,d=split(z,y)
clf.fit(a,c)
clf.score(a,c)
pred = clf.predict(b)
roc_auc_score(d,pred)
x.shift(-1)
x.rolling(7,center=True)
raise RuntimeError('never execute')
""")
    n = tmp_path / "bad.ipynb"
    n.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": 3,
                        "source": ["a=SMOTE().fit_resample(x,y)"],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": 2,
                        "source": "train_test_split(a, random_state=1)",
                    },
                ]
            }
        )
    )
    result = ll.scan(tmp_path)
    assert {
        "pre_split_fit",
        "unseeded_split",
        "train_score",
        "hard_auc",
        "future_shift",
        "centered_window",
        "cell_order",
        "pre_split_resample",
    } == {f["code"] for f in result["findings"]}
    assert any(f["line"] == 3 and f["file"] == "bad.py" for f in result["findings"])
    assert "never execute" not in json.dumps(result)
    assert json.loads(cli("scan", str(tmp_path)).stdout) == result


def test_safe_and_unreadable(tmp_path):
    (tmp_path / "safe.py").write_text("""a,b,c,d=train_test_split(x,y,random_state=0)
scale=StandardScaler()
z=scale.fit_transform(a)
clf.fit(z,c)
clf.score(scale.transform(b),d)
roc_auc_score(d,clf.predict_proba(b)[:,1])
""")
    (tmp_path / "error.ipynb").write_text("{")
    r = ll.scan(tmp_path)
    assert not r["findings"] and len(r["skipped"]) == 1


def test_selection_and_encoding(tmp_path):
    p = tmp_path / "selection.py"
    p.write_text("""e=TargetEncoder()
t=e.fit(x,y).transform(x)
features=PCA().fit_transform(t)
train_test_split(features,shuffle=False)
pd.merge_asof(a,b,direction='forward')
""")
    assert {f["code"] for f in ll.scan(p)["findings"]} == {
        "pre_split_selection",
        "in_sample_encoding",
        "future_join",
    }


def test_impact():
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 1], 100)
    df = pd.DataFrame(
        {
            "y": y,
            "copy": y,
            "x": np.zeros(200),
            "person": np.arange(200) // 2,
            "date": pd.date_range("2020-01-01", periods=200),
        }
    )
    clf = DecisionTreeClassifier(random_state=7)
    result = ll.impact(
        clf, df, target="y", group="person", timestamp="date", ablate=["copy"]
    )
    assert not hasattr(clf, "tree_")
    assert set(result["splits"]) == {"random", "group", "time"}
    for v in result["splits"].values():
        assert v["score"] == 1 and v["ablation_score"] == 0.5
        assert v["ablation_drop"] == 0.5
    assert result["splits"]["group"]["shared_groups"] == 0
    json.dumps(result, allow_nan=False)


def test_pipeline_scan(tmp_path):
    p = tmp_path / "my model.py"
    p.write_text("""X2,y2 = SMOTE().fit_resample(X,y)
train_test_split(X2,y2,random_state=0)
e=TargetEncoder()
e.fit(a,y)
encoded=e.transform(a)
""")
    codes = [i["code"] for i in ll.scan(p)["findings"]]
    assert codes == ["pre_split_resample", "in_sample_encoding"]
    sarif = json.loads(cli("scan", str(p), "--sarif").stdout)
    assert sarif["version"] == "2.1.0"
    location = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]
    assert location["artifactLocation"]["uri"] == "my%20model.py"
    assert location["region"]["startLine"] == 1


def test_preset_report_threshold():
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    assert ll.audit(a, a, preset="strict").failed()
    assert not ll.audit(a, a).failed()


def test_docs_and_agent_prompts():
    assert Path("docs/index.html").is_file()
    assert cli("scan", "examples").returncode == 0
    assert cli("checks", "fake").returncode == 2


def test_joint_constraints():
    from sklearn.tree import DecisionTreeClassifier

    a = pd.read_csv("examples/train.csv")
    b = pd.read_csv("examples/test.csv")
    r = ll.audit(a, b, target="label", group="subject", timestamp="visit")
    assert all(
        "cutoff" in f.action
        for f in r.findings
        if f.code in ("group_overlap", "time_overlap")
    )
    data = pd.DataFrame(
        {
            "x": range(16),
            "date": pd.date_range("2020-01-01", periods=16),
            "id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 1, 1, 7, 7],
            "y": [0, 1] * 8,
        }
    )
    result = ll.impact(
        DecisionTreeClassifier(),
        data,
        target="y",
        group="id",
        timestamp="date",
        joint=True,
    )
    split = result["splits"]["future_new"]
    assert split["shared_groups"] == 0 and split["train"] == 12 and split["test"] == 2
