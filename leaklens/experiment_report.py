"""Render aggregate experiment outputs as a self-contained HTML document."""

import json
from html import escape


def pct(x):
    return f"{x:.1%}"


def change(x):
    return f"{100 * x:+.1f} pp"


def experiment_html(result):
    """Build a local chart and result table. No network resources or JavaScript."""
    rows = []
    bars = []
    notes = [result["note"]]

    def add_bar(label, score, reference=None):
        mark = "" if reference is None else f'<i style="left:{reference:.5%}"></i>'
        bars.append(
            f'<div class="bar"><span>{escape(label)}</span><div class="track"><div style="width:{score:.5%}"></div>{mark}</div><b>{pct(score)}</b></div>'
        )

    if "curve" in result:
        title = "How copying changes validation scores"
        subtitle = f"{result['train']:,} training rows · {result['validation']:,} validation rows · {result['repeats']} paired runs"
        legend = "Validation rows copied into training. The marker shows the uncontaminated score."
        headers = [
            "Copied",
            "Records",
            "Mean score",
            "Mean change",
            "Range across runs",
        ]
        for point in result["curve"]:
            label = f"{point['fraction']:.3%}".rstrip("%").rstrip("0").rstrip(".") + "%"
            add_bar(label, point["mean_score"], result["curve"][0]["mean_score"])
            rows.append(
                [
                    label,
                    point["copies"],
                    pct(point["mean_score"]),
                    change(point["mean_change"]),
                    f"{pct(min(point['scores']))} – {pct(max(point['scores']))}",
                ]
            )
    elif "folds" in result:
        title = "Nested validation"
        subtitle = f"{result['strategy']} · {result['evaluated']:,} evaluated rows · {result['fits']} fits · {pct(result['mean_score'])} outer mean"
        legend = "Bars show held-out performance. The marker shows the inner selection score."
        headers = [
            "Fold",
            "Train",
            "Test",
            "Outer score",
            "Inner score",
            "Selected parameters",
        ]
        for fold in result["folds"]:
            add_bar(f"Fold {fold['fold']}", fold["score"], fold["inner_score"])
            rows.append(
                [
                    fold["fold"],
                    fold["train"],
                    fold["test"],
                    pct(fold["score"]),
                    pct(fold["inner_score"]),
                    json.dumps(fold["best_params"], sort_keys=True),
                ]
            )
    else:
        title = "Evaluation sensitivity"
        subtitle = f"{len(result['splits'])} evaluated designs · {len(result['skipped'])} skipped"
        legend = (
            "Bars show classifier performance. The marker shows the prior baseline."
        )
        headers = [
            "Split",
            "Train",
            "Test",
            "Score",
            "Baseline",
            "Ablated",
            "Drop",
            "Paired p",
        ]
        for key, row in result["splits"].items():
            label = key.replace("_", " ").capitalize()
            add_bar(label, row["score"], row["baseline"])
            rows.append(
                [
                    label,
                    row["train"],
                    row["test"],
                    pct(row["score"]),
                    pct(row["baseline"]),
                    pct(row["ablation_score"]) if "ablation_score" in row else "—",
                    change(row["ablation_drop"]) if "ablation_drop" in row else "—",
                    f"{row['paired_p']:.4g}" if "paired_p" in row else "—",
                ]
            )
            info = row.get("uncertainty", {})
            if "intervals" in info:
                ranges = ", ".join(
                    f"{name.replace('_', ' ')} {pct(lo)} to {pct(hi)}"
                    for name, (lo, hi) in info["intervals"].items()
                )
                notes.append(
                    f"{label} · {info['confidence']:.1%} percentile intervals from {info['valid_draws']} draws over {info['units']} units ({info['unit']}). {ranges}."
                )
            if "reason" in info:
                notes.append(label + " · " + info["reason"])
            if "removed" in row:
                notes.append(
                    f"Removed {row['removed']} training rows matching validation features. Score change {change(row['score_change'])}."
                )
            if "shared_groups" in row:
                notes.append(f"{label} · {row['shared_groups']} shared entities.")
        notes.extend(
            f"{name} skipped · {why}" for name, why in result["skipped"].items()
        )
        if any("uncertainty" in row for row in result["splits"].values()):
            notes.append(
                "Resampling conditions on fitted predictions. Paired p-values, where shown, assume exchangeable model assignments within each unit. No correction for multiple comparisons."
            )
    header = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    details = "".join(f"<li>{escape(note)}</li>" for note in notes)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeakLens · {title}</title><style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:32px 5%;max-width:1080px;background:#f6f7f3;color:#193234;font:16px/1.5 system-ui,sans-serif}}
header,section{{border-radius:16px;padding:24px;margin-bottom:18px}}header{{background:#103638;color:#fff}}
small{{font:bold 12px monospace;letter-spacing:.1em;color:#9be0ca}}
h1{{line-height:1.08;letter-spacing:-.04em;font-size:clamp(28px,5vw,46px);margin:18px 0}}
section{{background:#fff;border:1px solid #dfe5df}}h2{{margin:0;font-size:20px}}p,li{{color:#465f5c}}li{{margin:8px 0;overflow-wrap:anywhere}}ul{{padding-left:20px}}
.bar{{display:grid;grid-template-columns:125px 1fr 70px;gap:14px;align-items:center;margin:15px 0;font-variant-numeric:tabular-nums}}
.track{{position:relative;background:#e8f1ed;border-radius:4px}}.track div{{background:#167764;height:22px;border-radius:4px}}
i{{position:absolute;top:-3px;height:28px;width:3px;background:#dc8535}}.bar b{{text-align:right}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:10px;white-space:nowrap;border-bottom:1px solid #e8eee8}}th{{font-size:13px;color:#475f59}}th:first-child,td:first-child{{text-align:left}}
@media(max-width:600px){{section,header{{padding:14px}}.bar{{font-size:13px;grid-template-columns:90px 1fr 52px;gap:6px}}}}
</style><header><small>LEAKLENS / EXPERIMENT · SEED {escape(str(result["seed"]))}</small><h1>{title}</h1>{escape(subtitle)}</header>
<section><h2>Balanced accuracy</h2><p>{legend} Scale 0–100%.</p>{"".join(bars)}</section>
<section><h2>Measurements</h2><div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div></section>
<section><h2>Interpretation</h2><ul>{details}</ul></section></html>"""
