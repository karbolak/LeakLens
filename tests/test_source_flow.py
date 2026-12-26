import json
from pathlib import Path

import pytest

from leaklens import scan

CASES = json.loads(Path("benchmarks/scanner_cases.json").read_text())


@pytest.mark.parametrize(
    "case,expected,positive,negative", CASES, ids=[v[0] for v in CASES]
)
def test_review_pair(tmp_path, case, expected, positive, negative):
    p = tmp_path / "case.py"
    for text, want in [(positive, [expected]), (negative, [])]:
        if isinstance(text, list):
            p = tmp_path / "case.ipynb"
            text = json.dumps(
                dict(
                    cells=[
                        dict(cell_type="code", execution_count=count, source=src)
                        for count, src in text
                    ]
                )
            )
        p.write_text(text)
        result = scan(p)
        assert not result["skipped"]
        assert [f["code"] for f in result["findings"]] == want


def test_across_cells(tmp_path):
    p = tmp_path / "flow.ipynb"
    cells = [
        "def scale(data):\n    return StandardScaler().fit_transform(data)",
        "X=scale(X)",
        "train_test_split(X, y, random_state=42)",
    ]
    p.write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": s} for s in cells]})
    )
    item = scan(p)["findings"][0]
    assert (item["cell"], item["line"]) == (1, 2)
    assert item["related"] == {"cell": 3, "line": 1}


def test_rebinding_and_recursion(tmp_path):
    p = tmp_path / "fresh.py"
    p.write_text("""def rec(x):
    return rec(x)
z=rec(x)
a,b=train_test_split(x,random_state=1)
b=a
clf.fit(b)
clf.fit(x)
clf.score(b)
""")
    assert scan(p)["findings"] == []


def test_related_sarif(tmp_path):
    from leaklens.scanner import sarif

    p = tmp_path / "data.py"
    p.write_text("z=StandardScaler().fit_transform(x)\ncross_validate(clf,z,y)")
    r = sarif(scan(p))["runs"][0]["results"][0]
    assert r["relatedLocations"][0]["physicalLocation"]["region"]["startLine"] == 2


def test_source_reference():
    from leaklens.scanner import RULES, source_catalog

    catalog = source_catalog()
    assert catalog.keys() == RULES.keys()
    assert all(
        r["sources"] and r["description"] != code.replace("_", " ").capitalize()
        for code, r in catalog.items()
    )


def test_annotated_df_column(tmp_path):
    p = tmp_path / "df.py"
    p.write_text(
        "df['scaled']=StandardScaler().fit_transform(df[['x']])\ntrain_test_split(df,random_state=4)"
    )
    assert scan(p)["findings"][0]["code"] == "pre_split_fit"
    p.write_text(
        "df['scaled']=StandardScaler().fit_transform(df[['x']])\ntrain_test_split(df[['x']],random_state=4)"
    )
    assert not scan(p)["findings"]


def test_unsupported_notebook_cell_breaks_flow(tmp_path):
    p = tmp_path / "session.ipynb"
    p.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "source": s}
                    for s in ["m.fit(x,y)", "%run reset_model.py", "m.score(x,y)"]
                ]
            }
        )
    )
    report = scan(p)
    assert report["skipped"] and not report["findings"]


def test_method_alias(tmp_path):
    p = tmp_path / "helper.py"
    p.write_text("a,b=train_test_split(x,random_state=3)\nrefit=model.fit\nrefit(b)")
    assert scan(p)["findings"][0]["code"] == "holdout_fit"


def test_independent_functions(tmp_path):
    p = tmp_path / "model.py"
    p.write_text(
        "def identity(x):\n    return x\ndef first(x):\n    return StandardScaler().fit_transform(x)\ntrain_test_split(identity(x),random_state=1)"
    )
    assert not scan(p)["findings"]


def test_manual_statistics(tmp_path):
    p = tmp_path / "stats.py"
    p.write_text(
        "mu=x.mean()\ns=x.std()\nscaled=(x-mu)/s\ntrain_test_split(scaled,random_state=0)"
    )
    assert scan(p)["findings"][0]["code"] == "pre_split_fit"
    p.write_text(
        "scaled=(x-x.mean(axis=1))/x.std(axis=1)\ntrain_test_split(scaled,random_state=0)"
    )
    assert not scan(p)["findings"]


def test_aliased_estimator_inside_fold(tmp_path):
    p = tmp_path / "loop.py"
    p.write_text(
        "clf=SGDClassifier()\nfor train,test in kf.split(x):\n    other=clone(clf)\n    other.partial_fit(x[train],y[train])"
    )
    assert not scan(p)["findings"]


def test_skipped_empty_and_order(tmp_path):
    p = tmp_path / "order.ipynb"
    cells = [
        {"cell_type": "code", "source": "x=1", "execution_count": i} for i in (3, 1)
    ]
    p.write_text(json.dumps({"cells": cells}))
    assert scan(p)["findings"][0]["code"] == "cell_order"
    cells.reverse()
    p.write_text(json.dumps({"cells": cells}))
    assert not scan(p)["findings"]


def test_alias_syntax(tmp_path):
    p = tmp_path / "pre.py"
    p.write_text(
        "from sklearn.model_selection import cross_val_predict as predict\nz=StandardScaler().fit_transform(x)\npredict(clf,z,y)"
    )
    assert scan(p)["findings"][0]["code"] == "pre_cv_fit"


def test_source_checks_cli():
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "leaklens", "checks", "holdout_fit"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0
    assert json.loads(r.stdout)["category"] == "Source"


@pytest.mark.parametrize("enabled", [True, False])
def test_literal_gate(tmp_path, enabled):
    p = tmp_path / "gated.py"
    p.write_text(f"""a,b=train_test_split(x,random_state=0)
flag={enabled}
if not flag:
    clf.fit(a)
else:
    clf.fit(b)
""")
    assert bool(scan(p)["findings"]) == enabled


def test_conditional_helper(tmp_path):
    p = tmp_path / "helper.py"
    p.write_text("""def transform(x,enabled):
    if enabled:
        return StandardScaler().fit_transform(x)
    return x
train_test_split(transform(x,True),random_state=1)
train_test_split(transform(x,False),random_state=1)
""")
    assert scan(p)["findings"][0]["related"]["line"] == 5


def test_getattr_method(tmp_path):
    p = tmp_path / "indirect.py"
    p.write_text(
        "a,b=train_test_split(x,random_state=3)\nrun=getattr(clf,'fit')\nrun(b)"
    )
    assert scan(p)["findings"][0]["code"] == "holdout_fit"


def test_fold_and_column_reassignment(tmp_path):
    p = tmp_path / "columns.py"
    p.write_text("""df['score']=StandardScaler().fit_transform(train)
safe=df.copy()
safe['score']=raw
train_test_split(safe,random_state=1)
train_test_split(df,random_state=1)
""")
    assert scan(p)["findings"][0]["related"]["line"] == 5


def test_scan_gate(tmp_path):
    import subprocess
    import sys

    p = tmp_path / "issue.py"
    command = [
        sys.executable,
        "-m",
        "leaklens",
        "scan",
        str(tmp_path),
        "--fail-on",
        "any",
    ]
    for src, rc in [
        ("model.fit(x,y)\nmodel.score(x,y)", 1),
        ("model.fit(x,y)\nmodel.score(b,d)", 0),
        ("if broken", 1),
    ]:
        p.write_text(src)
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == rc
        assert "findings" in json.loads(result.stdout)


def test_scan_gate_no_files(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "leaklens", "scan", str(tmp_path), "--fail-on", "any"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and json.loads(result.stdout)["files"] == 0
