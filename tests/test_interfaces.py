import json
import subprocess
import sys

import pandas as pd
import pytest
from PIL import Image
from sklearn.model_selection import KFold

import leaklens as ll


def test_html_and_json(tmp_path):
    a = pd.DataFrame({"<script>alert(1)</script>": ["secret"]})
    r = ll.audit(a, a)
    r.save(tmp_path / "result.html")
    r.save(tmp_path / "result.json")
    html = (tmp_path / "result.html").read_text()
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "secret" not in html
    assert "exact" in json.loads((tmp_path / "result.json").read_text())["checked"]


def test_cli(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text("x,id\n1,4\n2,5\n")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "leaklens",
            str(p),
            str(p),
            "--group",
            "id",
            "--html",
            str(tmp_path / "a.html"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and "group_overlap" in proc.stdout
    assert (tmp_path / "a.html").exists()


def test_cv():
    a = pd.DataFrame(dict(x=[1, 2, 1, 4], id=[1, 2, 1, 3]))
    with pytest.warns(UserWarning, match="ignored"):
        rs = ll.audit_cv(a, KFold(2), group="id")
    assert len(rs) == 2 and all(r.failed() for r in rs)


def test_images(tmp_path):
    p = tmp_path / "a.png"
    q = tmp_path / "b.png"
    Image.linear_gradient("L").save(p)
    Image.linear_gradient("L").resize((40, 40)).save(q)
    r = ll.audit_images([p], [q])
    assert "image_near" in {f.code for f in r.findings}


def test_normalized():
    r = ll.audit(pd.DataFrame({"x": ["Cat  DOG"]}), pd.DataFrame({"x": [" cat dog "]}))
    assert {f.code for f in r.findings} == {
        "normalized",
        "constant",
        "unseen",
        "padding",
    }
