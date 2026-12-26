from dataclasses import dataclass, field

import numpy as np

LEVELS = ("critical", "warning", "info", "never")


@dataclass
class Finding:
    code: str
    severity: str
    description: str
    action: str
    column: str
    scope: str
    count: int | None
    positions: list[int]
    evidence: str
    pairs: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Report:
    train_rows: int
    test_rows: int
    features: list[str]
    findings: list[Finding] = field(default_factory=list)
    checked: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)

    metrics: dict[str, float] = field(default_factory=dict)

    coverage: set[tuple[str, str, str]] = field(default_factory=set)

    def check(
        self,
        code,
        condition,
        description,
        action,
        column="",
        scope="both",
        severity="warning",
        evidence="",
        pairs=None,
    ):
        self.checked.add(code)
        self.coverage.add((code, scope, column))
        rows = []
        count = None
        if not isinstance(condition, (bool, np.bool_)):
            rows = np.flatnonzero(condition)
            count = len(rows)
            condition = count > 0
        if condition:
            self.findings.append(
                Finding(
                    code,
                    severity,
                    description,
                    action,
                    column,
                    scope,
                    count,
                    [j for _, j in pairs] if pairs else list(map(int, rows[:5])),
                    evidence,
                    pairs or [],
                )
            )

    fail_on: str = "critical"

    def failed(self, level=None):
        if level is None:
            level = self.fail_on
        return level != "never" and any(
            LEVELS.index(f.severity) <= LEVELS.index(level) for f in self.findings
        )

    def __str__(self):
        lines = [
            f"LeakLens  /  {self.train_rows:,} train  ·  {self.test_rows:,} test  ·  {len(self.checked)} checks  ·  {len(self.findings)} findings"
        ]
        for f in self.findings:
            where = f.scope + (" / " + f.column if f.column else "")
            if f.count is not None:
                where += f" / {f.count} rows"
            lines.append(
                f"{f.severity.upper():8} {f.code} ({where}) {f.description} {f.evidence}\n         → {f.action}"
            )
        return "\n".join(
            lines
            + [f"{key} = {val:.4g}" for key, val in self.metrics.items()]
            + self.notes
        )

    def to_json(self):
        import json
        from dataclasses import asdict

        return json.dumps(
            {
                **asdict(self),
                "checked": sorted(self.checked),
                "coverage": sorted(self.coverage),
            },
            indent=2,
            allow_nan=False,
        )

    def save(self, path):
        from pathlib import Path

        path = Path(path)
        if path.suffix not in (".html", ".json"):
            raise ValueError("Choose .html or .json")
        path.write_text(
            self.to_json() if path.suffix == ".json" else self.html(), encoding="utf8"
        )

    def show(self):
        print(self)

    def html(self):
        from html import escape as e

        cards = []
        for f in self.findings:
            sample = (
                ""
                if f.count is None
                else f" · {f.count:,} rows · positions {', '.join(map(str, f.positions))}"
            )
            if f.pairs:
                sample += " · train → test " + ", ".join(
                    f"{i} → {j}" for i, j in f.pairs
                )
            cards.append(f"""<article class="{f.severity}"><small>{f.severity} &nbsp; / &nbsp; {f.code}</small>
            <h2>{e(f.description)}</h2><div>{e(f.scope)} · {e(f.column)} {sample} {e(f.evidence)}</div>
            <p><b>Next step</b> &nbsp; {e(f.action)}</p></article>""")
        options = "".join(
            f'<option value="{level}">{level.title()} ({sum(f.severity == level for f in self.findings)})</option>'
            for level in LEVELS[:3]
        )
        return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LeakLens | Split audit</title>
<style>
body{{background:#f4f6f7;color:#152f39;font:16px/1.5 system-ui;margin:4vh auto;max-width:900px;padding:0 5%;overflow-wrap:anywhere}}
header{{background:#103740;color:white;border-radius:16px;padding:28px}}header small{{color:#82ebcd}}
h1{{font-size:clamp(28px,6vw,48px);margin:8px 0;letter-spacing:-.04em}}
article,details{{background:white;padding:20px;margin:12px 0;border-radius:8px;border-left:5px solid var(--tone,#386491)}}
.critical{{--tone:#ad3149}}.warning{{--tone:#915600}}small{{font:bold 13px monospace;text-transform:uppercase;letter-spacing:.09em;color:var(--tone,#386491)}}
h2{{margin:6px 0;font-size:20px}}div{{color:#516570}}p{{margin-bottom:0}}select,input{{padding:10px;border:1px solid #abc;border-radius:6px;font:inherit;max-width:100%;box-sizing:border-box}}summary{{cursor:pointer}}
</style><header><small>LeakLens / split audit</small><h1>{len(cards)} findings</h1>
{self.train_rows:,} training · {self.test_rows:,} test · {len(self.features)} shared features · {len(self.checked)} checks run</header>
<details open><summary>Coverage and assumptions</summary>
<p>Positions start at zero within each split. Up to five examples shown. A match can occur naturally. Verify how records were collected before changing your split.</p>
{"".join("<p>" + e(n) + "</p>" for n in self.notes)}
{"".join(f"<p>{e(k)} = {v:.4g}</p>" for k, v in self.metrics.items())}
<details><summary>Checks run</summary>{e(", ".join(sorted(self.checked)))}</details></details>
<select aria-label="Severity" id="level"><option value="">All severities</option>{options}</select>
<input type="search" aria-label="Filter findings" placeholder="Search findings" id="query">
{"".join(cards)}<script>
const q=document.querySelector('#query'), level=document.querySelector('#level');
function filterCards(){{for(const card of document.querySelectorAll('article')){{
card.hidden=(level.value && card.className!==level.value)||!card.textContent.toLowerCase().includes(q.value.toLowerCase())
}}}}
q.oninput=level.onchange=filterCards;
</script></html>"""
