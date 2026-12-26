"""Planning is advisory. Audit never applies inferred roles."""

import json
from collections import Counter
from importlib.resources import files

import pandas as pd

from .core import frame, numeric

PRESETS = {
    "standard": ("critical", []),
    "agent": ("critical", []),
    "quick": ("critical", []),
    "strict": ("warning", []),
    "research": ("warning", ["target"]),
    "medical": ("critical", ["group"]),
    "timeseries": ("critical", ["timestamp"]),
    "competition": ("warning", ["target"]),
    "production": ("critical", ["policy"]),
}


def catalog():
    """Additional roles beyond a normal pair of frames. Eligibility depends on the data."""
    return json.loads(
        files("leaklens").joinpath("registry.json").read_text(encoding="utf8")
    )


def suggest(data, *, target=None, group=None, timestamp=None, sample_id=None):
    df = frame(data)
    roles = {}
    evidence = {}
    aliases = {
        "target": "label target y outcome diagnosis class",
        "group": "group subject patient patient_id subject_id user_id session_id",
        "timestamp": "time timestamp date visit prediction_time",
        "sample_id": "id sample_id record_id row_id",
    }
    for role, explicit in dict(
        target=target, group=group, timestamp=timestamp, sample_id=sample_id
    ).items():
        candidates = [c for c in df if c.casefold() in aliases[role].split()]
        if explicit is not None:
            if explicit not in df:
                raise ValueError(f"Unknown {role} column")
            roles[role] = explicit
            evidence[role] = "explicit"
        else:
            evidence[role] = {"name_matches": candidates}
            if len(candidates) == 1:
                c = candidates[0]
                s = df[c].dropna()
                if not len(s):
                    continue
                if role == "timestamp":
                    if numeric(s):
                        continue
                    ratio = (
                        pd.to_datetime(s, format="mixed", utc=True, errors="coerce")
                        .notna()
                        .mean()
                    )
                    evidence[role]["parse_rate"] = float(ratio)
                    if ratio < 0.9:
                        continue
                if role == "sample_id" and (not s.is_unique or len(s) < len(df)):
                    continue
                roles[role] = c
    if len(set(roles.values())) != len(roles):
        raise ValueError("Assign each role to a distinct column")
    task = "unknown"
    if "target" in roles:
        y = df[roles["target"]]
        task = (
            "classification"
            if not numeric(y) or y.nunique() <= min(20, max(2, len(y) // 5))
            else "regression"
        )
        evidence["distinct_labels"] = int(y.nunique())
    choices = ["Choose the deployment unit before splitting."]
    if "group" in roles:
        choices.append(
            "For new entities hold out complete groups. For returning entities verify chronology."
        )
    if "timestamp" in roles:
        choices.append(
            "For forecasting use chronological blocks and check label availability and gap."
        )
    return dict(
        rows=len(df),
        roles=roles,
        task=task,
        evidence=evidence,
        guidance=choices,
        unconfirmed=sorted(set(aliases) - set(roles)),
    )


def compact(report, limit=12):
    return {
        "counts": dict(Counter(f.severity for f in report.findings)),
        "checks_run": len(report.checked),
        "omitted": max(0, len(report.findings) - limit),
        "findings": [
            dict(
                code=f.code,
                column=f.column,
                scope=f.scope,
                severity=f.severity,
                count=f.count,
                action=f.action,
            )
            for f in report.findings[:limit]
        ],
        "notes": report.notes,
    }


def compare(before, after):
    """Match findings by code, scope and column, conservatively handling lost coverage."""

    def unpack(obj):
        data = json.loads(obj.to_json()) if hasattr(obj, "to_json") else obj
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("findings"), list)
            or "checked" not in data
        ):
            raise ValueError("Compare two full audit reports")
        return {(f["code"], f["scope"], f["column"]): f for f in data["findings"]}, set(
            map(tuple, data.get("coverage", []))
        )

    left, prior = unpack(before)
    right, current = unpack(after)
    result = {
        name: []
        for name in [
            "introduced",
            "resolved",
            "unchecked",
            "newly_checked",
            "persistent",
        ]
    }
    for key in sorted(left.keys() | right.keys()):
        old, new = left.get(key), right.get(key)
        kind = (
            "persistent"
            if old and new
            else ("resolved" if key in current else "unchecked")
            if old
            else ("introduced" if key in prior else "newly_checked")
        )
        result[kind].append(
            dict(
                code=key[0],
                scope=key[1],
                column=key[2],
                before=old and old["count"],
                after=new and new["count"],
            )
        )
    return result
