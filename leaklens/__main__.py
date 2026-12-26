import argparse
import json
import sys
from pathlib import Path

from . import NearProfile, audit, calibrate_near
from .planning import PRESETS, catalog, compact, compare, suggest
from .report import LEVELS
from .scanner import sarif, scan, source_catalog


def calibrate_cli():
    p = argparse.ArgumentParser(
        prog="leaklens calibrate",
        description="Calibrate a numeric radius using independent clean reference rows.",
    )
    p.add_argument("reference", type=Path)
    p.add_argument(
        "--features", nargs="+", help="Only numeric model inputs, in audit order"
    )
    p.add_argument("--train-rows", type=int, required=True)
    p.add_argument("--test-rows", type=int, required=True)
    p.add_argument(
        "--alpha", type=float, default=0.05, help="Desired clean split alert rate"
    )
    p.add_argument("--controls", type=int, default=10)
    p.add_argument(
        "--noise",
        nargs="+",
        type=float,
        default=(),
        help="Test planted copies at these standardized Gaussian noise levels",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    options = vars(p.parse_args(sys.argv[2:]))
    path = options.pop("output")
    try:
        if path.suffix != ".json" or (
            path.exists() and path.samefile(options["reference"])
        ):
            p.error("Choose a separate .json destination")
        profile = calibrate_near(**options)
        profile.save(path)
        print(
            f"Threshold {profile.threshold:.6g} from {profile.trials} splits. Clean controls flagged {profile.control_hits}/{profile.controls}."
        )
        lo, hi = profile.control_interval
        print(f"95% control rate interval {lo:.1%}–{hi:.1%}")
        for sd, hits in profile.sensitivity:
            print(f"Located {hits}/{profile.controls} planted pairs at noise SD {sd}")
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    return 0


def tools_cli(command):
    p = argparse.ArgumentParser(prog=f"leaklens {command}")
    if command == "scan":
        p.add_argument("path")
        p.add_argument("--sarif", action="store_true")
        p.add_argument(
            "--fail-on",
            choices=("never", "findings", "incomplete", "any"),
            default="never",
            help="Exit 1 on findings, incomplete coverage (skips or no files), or either.",
        )
    elif command == "checks":
        p.add_argument("code", nargs="?")
    elif command == "plan":
        p.add_argument("data")
        for opt in ["target", "group", "timestamp", "sample-id"]:
            p.add_argument("--" + opt)
    elif command == "diff":
        p.add_argument("reports", type=Path, nargs=2)
    status = 0
    args = p.parse_args(sys.argv[2:])
    try:
        if command == "scan":
            result = scan(args.path)
            incomplete = not result["files"] or bool(result["skipped"])
            if (args.fail_on in ("findings", "any") and result["findings"]) or (
                args.fail_on in ("incomplete", "any") and incomplete
            ):
                status = 1
            if args.sarif:
                result = sarif(result)
        elif command == "checks":
            records = catalog()
            result = (records | source_catalog())[args.code] if args.code else records
        elif command == "plan":
            result = suggest(**vars(args))
        elif command == "diff":
            result = compare(
                *(json.loads(path.read_text(encoding="utf8")) for path in args.reports)
            )
        print(json.dumps(result, ensure_ascii=False))
        return status
    except (OSError, ValueError, TypeError, KeyError) as err:
        p.error(str(err))


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("impact", "nested", "contaminate"):
        from .experiment_cli import run

        return run(sys.argv[1])
    if len(sys.argv) > 1 and sys.argv[1] in ("checks", "plan", "diff", "scan"):
        return tools_cli(sys.argv[1])
    if sys.argv[1:2] == ["calibrate"]:
        return calibrate_cli()
    p = argparse.ArgumentParser(
        description="Audit train and test CSV files locally.",
        epilog="Commands: plan, checks, diff, scan, calibrate, impact, nested, contaminate. Use leaklens COMMAND --help.",
    )
    p.add_argument("train", type=Path)
    p.add_argument("test", type=Path)
    for name, description in {
        "target": "Training outcome column (optional in test)",
        "timestamp": "Prediction timestamp for chronological validation",
        "label-time": "Column holding training outcome availability time",
        "sample-id": "Unique record identifier",
        "gap": "Embargo before test, for example 7D",
        "probability": "Test column holding probabilities of class 1",
    }.items():
        p.add_argument("--" + name, help=description)
    for name, description in {
        "features": "Select shared model inputs",
        "exclude": "Exclude metadata from feature matching",
        "group": "Require independent entities in each listed column",
        "available-at": "Feature availability timestamps",
        "slices": "Subgroups to compare with --probability",
        "text": "Long text fields for character similarity (probes extra)",
    }.items():
        p.add_argument("--" + name, nargs="+", help=description)
    p.add_argument(
        "--probes", action="store_true", help="Run numeric model checks (probes extra)"
    )
    p.add_argument("--policy", type=Path, help="Trusted JSON contracts and fit history")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--near-profile", type=Path, help="Saved calibration JSON")
    group.add_argument(
        "--near", type=float, help="Standardized RMS radius for numeric matches"
    )
    p.add_argument(
        "--task", choices=["auto", "regression", "classification"], default="auto"
    )
    p.add_argument("--preset", choices=PRESETS, default="standard")
    p.add_argument("--fail-on", choices=LEVELS)
    p.add_argument("--html", type=Path)
    p.add_argument("--json", type=Path)
    kw = vars(p.parse_args())
    level = kw.pop("fail_on") or PRESETS[kw["preset"]][0]
    outputs = [kw.pop(k) for k in ("html", "json")]
    try:
        inputs = [kw[k] for k in ("train", "test", "policy", "near_profile") if kw[k]]
        profile = kw.pop("near_profile")
        if profile:
            kw["near"] = NearProfile.load(profile)
        if kw["policy"]:
            kw["policy"] = json.loads(kw["policy"].read_text(encoding="utf8"))
        for path, ext in zip(outputs, [".html", ".json"], strict=True):
            if path and (
                path.suffix != ext
                or any(
                    path.resolve() == src.resolve()
                    or (path.exists() and path.samefile(src))
                    for src in inputs
                )
            ):
                p.error("Choose a separate output with extension " + ext)
        report = audit(**kw)
        report.fail_on = level
        print(json.dumps(compact(report)) if kw["preset"] == "agent" else report)
        for path in outputs:
            if path:
                report.save(path)
        return int(report.failed(level))
    except (ValueError, OSError, TypeError) as err:
        p.error(str(err))


if __name__ == "__main__":
    raise SystemExit(main())
