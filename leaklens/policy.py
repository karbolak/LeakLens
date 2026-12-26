"""Explicit contracts for data, provenance and buffered spatial splits."""

import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .screens import num


def options(obj, allowed):
    if not isinstance(obj, dict) or not set(obj) <= set(allowed.split()):
        raise ValueError(f"Expected an object with keys from {allowed}")


def columns(df, cols):
    if (
        not isinstance(cols, list)
        or not cols
        or not all(isinstance(c, str) for c in cols)
        or len(set(cols)) != len(cols)
        or not set(cols) <= set(df)
    ):
        raise ValueError(f"Expected an available column list, got {cols}")


def interval(pair):
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(v, (float, int)) and np.isfinite(v) for v in pair)
        or pair[0] > pair[1]
    ):
        raise ValueError("Provide [lower, upper] with finite ordered endpoints")
    return pair


def field_rules(r, scope, df, c, rules):
    options(
        rules, "required allowed bounds pattern length unique kind coverage distinct"
    )
    for key in ("unique", "required"):
        if key in rules and not isinstance(rules[key], bool):
            raise ValueError(f"{key} must be boolean")

    def flag(code, mask, desc, action):
        r.check(code, mask, desc, action, c, scope, "critical")

    flag(
        "required_column",
        c not in df,
        "Declared column absent",
        "Restore the column or revise the contract.",
    )
    if c not in df:
        return
    s = df[c]
    valid = s.notna()
    text = s.astype("string")
    if rules.get("required"):
        flag(
            "required_value",
            ~valid,
            "Required value missing",
            "Restore missing records before joining.",
        )
    if rules.get("unique"):
        flag(
            "unique",
            valid & s.duplicated(),
            "Field must be unique",
            "Review repeated keys and join cardinality.",
        )
    if "kind" in rules:
        kind = rules["kind"]
        types = {
            "integer": pd.api.types.is_integer_dtype,
            "number": num,
            "boolean": pd.api.types.is_bool_dtype,
            "string": lambda v: all(isinstance(x, str) for x in v.dropna()),
            "datetime": pd.api.types.is_datetime64_any_dtype,
        }
        if kind not in types:
            raise ValueError("Unknown kind")
        flag(
            "kind",
            not types[kind](s),
            f"Expected {kind}",
            "Parse the field with an explicit dtype.",
        )
    if "allowed" in rules:
        flag(
            "domain",
            valid & ~s.isin(rules["allowed"]),
            "Outside allowed vocabulary",
            "Map aliases to approved categories.",
        )
    if "bounds" in rules:
        bounds = interval(rules["bounds"])
        flag(
            "bounds",
            valid & ~pd.to_numeric(s, errors="coerce").between(*bounds).fillna(False),
            f"Outside bounds {bounds}",
            "Check units and parsing against the schema.",
        )
    if "length" in rules:
        flag(
            "length",
            valid & ~text.str.len().between(*interval(rules["length"])).fillna(False),
            "Unexpected text length",
            "Check fixed-width parsing and truncation.",
        )
    if "pattern" in rules:
        try:
            match = text.str.fullmatch(rules["pattern"], na=False)
        except re.error as err:
            raise ValueError("Invalid pattern") from err
        flag(
            "format",
            valid & ~match,
            "Value fails full pattern match",
            "Check the input format and leading zeros.",
        )
    if "coverage" in rules:
        if not 0 <= rules["coverage"] <= 1:
            raise ValueError("coverage must lie in [0,1]")
        flag(
            "completeness",
            valid.mean() < rules["coverage"],
            f"Coverage below minimum ({valid.mean():.1%} observed)",
            "Inspect missing source partitions.",
        )
    if "distinct" in rules:
        lo, hi = interval(rules["distinct"])
        flag(
            "cardinality",
            not lo <= s.nunique() <= hi,
            "Distinct count outside contract",
            "Review grouping keys and category dictionary.",
        )


def contract(r, df, scope, p):
    def flag(code, mask, desc, action, c=""):
        r.check(code, mask, desc, action, c, scope, "critical")

    if not isinstance(p.get("columns", {}), dict) or not isinstance(
        p.get("references", {}), dict
    ):
        raise ValueError("columns and references must be objects")
    for c, rules in p.get("columns", {}).items():
        field_rules(r, scope, df, c, rules)
    if "rows" in p:
        lo, hi = interval(p["rows"])
        flag(
            "row_count",
            not lo <= len(df) <= hi,
            "Partition size outside contract",
            "Check partition filters and load completion.",
        )
    for keys in p.get("keys", []):
        columns(df, keys)
        flag(
            "compound_key",
            df[keys].isna().any(axis=1) | df.duplicated(keys),
            "Incomplete or repeated compound key",
            "Repair key fields and one-to-many joins.",
            ", ".join(keys),
        )
    for pair in p.get("ordered", []):
        columns(df, pair)
        x, y = pair
        flag(
            "ordered_pair",
            (df[x] > df[y]).fillna(False),
            "Left column exceeds right column",
            "Check interval endpoints and units.",
            f"{x}, {y}",
        )
    for rule in p.get("sums", []):
        options(rule, "columns total")
        if not isinstance(rule.get("total"), (float, int)) or not np.isfinite(
            rule["total"]
        ):
            raise ValueError("A finite total is required")
        cols = rule.get("columns")
        columns(df, cols)
        total = (
            df[cols]
            .apply(pd.to_numeric, errors="coerce")
            .sum(axis=1, min_count=len(cols))
        )
        flag(
            "row_sum",
            ~np.isclose(
                total.to_numpy(dtype=float, na_value=np.nan), float(rule.get("total"))
            ),
            "Row sum differs from declared total",
            "Inspect missing components and normalization.",
            ", ".join(cols),
        )
    for c, values in p.get("references", {}).items():
        columns(df, [c])
        flag(
            "foreign_key",
            df[c].notna() & ~df[c].isin(values),
            "Unknown reference key",
            "Refresh the lookup table and inspect orphan rows.",
            c,
        )
    if "weight" in p:
        c = p["weight"]
        columns(df, [c])
        w = pd.to_numeric(df[c], errors="coerce").to_numpy(float, na_value=np.nan)
        bad = ~np.isfinite(w) | (w < 0)
        flag(
            "invalid_weight",
            bad,
            "Missing, negative or infinite weight",
            "Repair weight calculations before fitting.",
            c,
        )
        r.check(
            "zero_weight",
            w == 0,
            "Samples have no weight",
            "Verify intentional exclusions.",
            c,
            scope,
            "info",
        )
        if not bad.any():
            if w.max() > 0:
                w = w / w.max()
            ess = w.sum() ** 2 / (w @ w) if w.max() > 0 else 0
            r.check(
                "effective_sample",
                ess < len(w) * 0.5,
                "Effective sample size below half the rows",
                "Inspect extreme weights and sampling bias.",
                c,
                scope,
                "critical" if not ess else "warning",
                f"ESS {ess:.1f}",
            )


def spatial(r, a, b, geo):
    options(geo, "lat lon km")
    radius = geo.get("km")
    if not isinstance(radius, (int, float)) or not np.isfinite(radius) or radius < 0:
        raise ValueError("Set km to a nonnegative radius")

    def points(df, scope):
        cols = [geo.get("lat"), geo.get("lon")]
        columns(df, cols)
        lat, lon = (
            df[cols]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(float, na_value=np.nan)
            .T
        )
        valid = (abs(lat) <= 90) & (abs(lon) <= 180)
        r.check(
            "invalid_coordinate",
            ~valid,
            "Coordinates missing or out of bounds",
            "Check latitude and longitude order and use decimal degrees.",
            scope=scope,
        )
        u, v = np.radians(lat[valid]), np.radians(lon[valid])
        return valid, np.column_stack(
            [np.cos(u) * np.cos(v), np.cos(u) * np.sin(v), np.sin(u)]
        )

    _, train = points(a, "train")
    valid, test = points(b, "test")
    if len(train) and len(test):
        chord = cKDTree(train).query(test)[0]
        mask = np.zeros(len(b), bool)
        mask[valid] = 12742 * np.arcsin(np.clip(chord / 2, 0, 1)) <= radius
        r.check(
            "spatial_overlap",
            mask,
            "Nearby training locations",
            "Separate geographic blocks with a buffer.",
            scope="test",
            evidence=f"Within {radius} km",
        )
    else:
        r.notes.append(
            "Spatial overlap unavailable without valid locations on both sides."
        )


def provenance(r, a, b, id_col, log):
    options(log, "fit_ids holdout_used in_sample_encoding resampled_before_split")
    if "fit_ids" in log:
        ids = log["fit_ids"]
        if not id_col or not isinstance(ids, list):
            raise ValueError("Provide sample_id and a list of fit_ids")
        r.check(
            "fit_overlap",
            b[id_col].isin(ids),
            "Fit log contains holdout IDs",
            "Fit all learned transforms on training records only.",
            id_col,
            "test",
            "critical",
        )
        unknown = set(ids) - set(a[id_col]) - set(b[id_col])
        r.check(
            "fit_unknown",
            bool(unknown),
            "Fit log has unaccounted identifiers",
            "Trace external preprocessing inputs.",
            id_col,
            "fit log",
            evidence=f"{len(unknown)} IDs",
        )
    for key, code, desc, fix in [
        (
            "holdout_used",
            "holdout_reuse",
            "Holdout used for tuning",
            "Use a fresh evaluation set.",
        ),
        (
            "in_sample_encoding",
            "target_encoding",
            "In-sample target encoding declared",
            "Cross-fit encoders within training folds.",
        ),
        (
            "resampled_before_split",
            "pre_split_resampling",
            "Resampling before splitting declared",
            "Resample only inside each training fold.",
        ),
    ]:
        if key in log:
            if not isinstance(log[key], bool):
                raise ValueError(f"{key} must be boolean")
            r.check(code, log[key], desc, fix, scope="fit log", severity="critical")


def apply_policy(r, a, b, p, sample_id):
    for scope, df in [("train", a), ("test", b)]:
        contract(r, df, scope, p)
    for keys in p.get("keys", []):
        train = pd.MultiIndex.from_frame(a[keys].dropna())
        match = pd.MultiIndex.from_frame(b[keys]).isin(train)
        r.check(
            "key_overlap",
            match,
            "Compound keys cross splits",
            "Partition by the complete composite identifier.",
            ", ".join(keys),
            "test",
            "critical",
        )
    if "geo" in p:
        spatial(r, a, b, p["geo"])
    if "lineage" in p:
        provenance(r, a, b, sample_id, p["lineage"])
