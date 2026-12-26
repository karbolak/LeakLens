import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import leaklens as ll

D = pd.DataFrame


def codes(r):
    return {f.code for f in r.findings}


@given(
    st.lists(st.integers(0, 20), min_size=1, max_size=30),
    st.lists(st.integers(0, 20), min_size=1, max_size=30),
)
def test_count_test_rows_once(a, b):
    r = ll.audit(D({"x": a}), D({"x": b}))
    assert sum(f.count for f in r.findings if f.code == "exact") == sum(
        x in a for x in b
    )


def test_ignore_metadata_and_report_conflicts():
    a = D(dict(x=[1, 2], id=[1, 2], y=[0, 1]))
    b = D(dict(x=[1.0, 3], id=[3, 2], y=[1, 0]))
    r = ll.audit(a, b, target="y", group="id")
    assert {"exact", "conflict", "group_overlap"} <= codes(r)
    assert r.failed("critical")
    assert all(f.action and f.description for f in r.findings)


def test_times():
    a = D(dict(x=[1, 2], t=["2024-01-03", "bad"], end=["2024-01-04", "2024-01-01"]))
    b = D(dict(x=[3], t=["2024-01-03"], end=["2024-01-05"]))
    assert {"invalid_time", "time_overlap", "label_window"} <= codes(
        ll.audit(a, b, timestamp="t", label_time="end")
    )
    b.t = "2024-01-04"
    assert "embargo" in codes(ll.audit(a, b, timestamp="t", gap="2D"))


def test_quality():
    a = D(
        dict(
            x=[1, 1, 1],
            w=[np.nan] * 3,
            z=[0, 0, np.inf],
            q=[1, 2, 3],
            q2=[1, 2, 3],
            k=[1, 2, 3],
        )
    )
    b = D(dict(x=["a"], w=[1], z=[0], q=[1], q2=[1], j=[4]))
    assert {
        "constant",
        "empty_column",
        "infinite",
        "duplicate_column",
        "missing_feature",
        "extra_feature",
        "type_change",
        "train_duplicates",
    } <= codes(ll.audit(a, b, exclude=["q", "q2"], features=None)) | codes(
        ll.audit(a, b)
    )


def test_proxies_and_drift():
    y = np.arange(100) % 2
    a = D(
        dict(
            y=y,
            copy=y,
            scaled=y * 3 + 1,
            word=np.where(y, "good", "bad"),
            x=np.arange(100),
            city=["a"] * 100,
            missing=np.where(y, np.nan, 1),
        )
    )
    b = a.assign(x=a.x + 500, city="b")
    assert {
        "target_copy",
        "correlation",
        "mapping",
        "missing_proxy",
        "numeric_shift",
        "category_shift",
        "unseen",
        "out_of_range",
    } <= codes(ll.audit(a, b, target="y"))


def test_unlabelled():
    r = ll.audit(D(dict(x=[1, 2], y=[0, 1])), D(dict(x=[3])), target="y")
    assert not r.failed("critical")
    assert "missing_feature" not in codes(r)


@pytest.mark.parametrize(
    "kw",
    [
        {"group": "oops"},
        {"gap": "1D"},
        {"features": ["y"], "target": "y"},
        {"features": []},
        {"near": -1},
    ],
)
def test_bad_config(kw):
    with pytest.raises(ValueError):
        ll.audit(D(dict(x=[1], y=[1])), D(dict(x=[2], y=[0])), **kw)


def test_near():
    a = D(dict(x=[0.0, 10.0, 20.0]))
    b = D(dict(x=[0.0, 10.01, 50.0]))
    r = ll.audit(a, b, near=0.02)
    assert next(f for f in r.findings if f.code == "near").positions == [1]


def test_sample_ids_and_availability():
    a = D(
        dict(
            x=[5, 6],
            row=["a", "a"],
            t=["2025-01-01"] * 2,
            recorded=["2025-01-02", "2025-01-01"],
        )
    )
    b = D(
        dict(
            x=[7, 8],
            row=["a", None],
            t=["2025-01-03"] * 2,
            recorded=["2025-01-02", "2025-01-01"],
        )
    )
    r = ll.audit(a, b, sample_id="row", timestamp="t", available_at="recorded")
    assert {"future_feature", "id_overlap", "duplicate_id", "missing_id"} <= codes(r)
    assert r.features == ["x"]


def test_shift_and_quality():
    a = D(dict(x=range(100), y=[1] * 95 + [0] * 5, cat=["a", " A "] * 50))
    b = a.assign(y=[0] * 90 + [1] * 10)
    r = ll.audit(a, b, target="y")
    assert {"label_shift", "imbalance", "category_alias"} <= codes(r)


def test_locate_matches():
    r = ll.audit(D(dict(x=[4, 5, 6])), D(dict(x=[6, 0, 4])))
    assert next(f for f in r.findings if f.code == "exact").pairs == [(2, 0), (0, 2)]


def test_clean_split():
    rng = np.random.default_rng(42)
    a = D(dict(x=rng.normal(size=500), y=rng.integers(0, 2, 500)))
    assert not ll.audit(a.iloc[:250], a.iloc[250:], target="y").findings


def test_missing_features_do_not_claim_identical():
    a = D(dict(x=[1, 2], z=[3, 4]))
    r = ll.audit(a, a[["x"]])
    assert "exact" not in codes(r)
    assert "partial_match" in codes(r)


def test_near_calibration_note():
    r = ll.audit(D({"x": [1.0, 2.0, 3.0]}), D({"x": [1.01]}), near=0.03)
    assert any("clean" in n for n in r.notes)


def test_extra_coverage():
    a = D(
        {
            "x": [1, 1, None, 2],
            "y": [0, 0, None, 1],
            "g": [None, 1, 1, 2],
            "v": [" ", None, None, None],
        }
    )
    b = D({"v": ["a", "a"], "x": [3, 3], "g": [4, 5], "y": [2, 2]})
    assert {
        "blank",
        "sparse",
        "empty_row",
        "missing_shift",
        "test_duplicates",
        "missing_group",
        "missing_target",
        "single_target",
        "new_class",
        "absent_class",
        "order",
    } <= codes(ll.audit(a, b, target="y", group="g"))


def test_id_and_early_label():
    a = D(
        {"user_id": range(30), "date": ["2025-01-02"] * 30, "end": ["2025-01-01"] * 30}
    )
    b = a.assign(date="2025-02-01")
    assert {"early_label", "identifier"} <= codes(
        ll.audit(a, b, timestamp="date", label_time="end")
    )


def test_coverage_includes_negative_checks():
    r = ll.audit(D({"x": [1, 2], "z": [2, 3]}), D({"x": [3, 4], "z": [6, 7]}))
    assert {"order", "duplicate_column"} <= r.checked
