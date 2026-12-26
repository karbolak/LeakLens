"""Conservative local syntax and assignment tracking. Never execute project code."""

import ast
import json
from pathlib import Path

from .flow import Reviewer

RULES = {
    "pre_cv_fit": "Fit transformations, samplers and selectors inside each CV training fold. Pass a pipeline to validation or search.",
    "holdout_fit": "A split output reserved for evaluation reaches fit. Train on the development partition and transform held-out rows without refitting.",
    "holdout_tuning": "Search consumes held-out observations. Tune inside development data and reserve an untouched test set.",
    "holdout_resample": "Sampling changes the evaluation population. Restrict resampling to training folds.",
    "holdout_monitor": "Check whether the split used for monitoring determines early stopping. Keep a separate final evaluation set.",
    "train_metric": "Predictions on training inputs feed an evaluation metric. Verify the claim using out-of-fold or independent predictions.",
    "reversed_metric": "Predictions appear in the ground-truth position. Pass observed outcomes first and verify class conventions.",
    "fold_state": "A stateful estimator appears to persist across split iterations. Create or clone a fresh estimator per fold.",
    "pre_split_fit": "Fit learned transforms inside the training pipeline. Verify which rows informed the transform.",
    "pre_split_selection": "Repeat selection or dimensionality reduction inside each training fold.",
    "pre_split_resample": "Resample training partitions only. Preserve the holdout population.",
    "cell_order": "Execution counts decrease. Inspect hidden state and reproduce in a fresh trusted environment.",
    "unseeded_split": "Record the random state or save split assignments for reproducibility.",
    "train_score": "Scoring uses the training expression. Label this as train performance and score independent data.",
    "hard_auc": "Pass ranking scores or positive-class probabilities to ROC AUC.",
    "future_shift": "Negative shift accesses future rows. Verify it constructs a label or exclude it from predictors.",
    "centered_window": "Centered rolling windows can see future observations. Use trailing history for forecasting.",
    "future_join": "Check point-in-time availability. Forward or nearest joins may retrieve future records.",
    "in_sample_encoding": "Check whether target encoding uses the same rows to fit and transform. Use cross-fitting.",
}
SKIP = {"build", "dist", "node_modules", "__pycache__", "venv", "site-packages"}


def scan(path, *, max_files=None, max_bytes=None):
    """Report leads in .py and .ipynb files, with 1-based cells and lines."""
    root = Path(path)
    if not root.exists() or root.is_symlink():
        raise ValueError("Select an existing, non-symlink source path")
    findings = []
    skipped = []
    count = 0

    def sources(folder):
        for item in sorted(folder.iterdir()):
            if item.is_symlink() or item.name.startswith(".") or item.name in SKIP:
                continue
            if item.is_dir():
                yield from sources(item)
            elif item.is_file() and item.suffix in (".py", ".ipynb"):
                yield item

    total_bytes = 0
    for number, source in enumerate(sources(root) if root.is_dir() else [root], 1):
        if max_files is not None and number > max_files:
            raise ValueError("Source file count exceeds budget")
        if max_bytes is not None:
            total_bytes += source.stat().st_size
            if total_bytes > max_bytes:
                raise ValueError("Source bytes exceed budget")
        relative = str(source.relative_to(root)) if source != root else root.name
        review = Reviewer(relative, findings, RULES)
        try:
            if (
                source.suffix not in (".py", ".ipynb")
                or not source.is_file()
                or source.stat().st_size > 5000000
            ):
                raise ValueError("Unsupported input")
            content = source.read_text(encoding="utf-8-sig")
            count += 1
            if source.suffix == ".py":
                review.visit(ast.parse(content))
                continue
            cells = json.loads(content)["cells"]
            last = 0
            for index, cell in enumerate(cells, 1):
                if cell["cell_type"] != "code":
                    continue
                review.cell = index
                execution = cell.get("execution_count")
                if isinstance(execution, int):
                    if execution < last:
                        review.flag("cell_order", (index, 1))
                    last = execution
                try:
                    review.visit(ast.parse("".join(cell["source"])))
                except (SyntaxError, ValueError, RecursionError) as exc:
                    # A magic or invalid cell can redefine any prior binding.
                    review = Reviewer(relative, findings, RULES)
                    skipped.append(
                        dict(file=relative, cell=index, reason=type(exc).__name__)
                    )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            SyntaxError,
            RecursionError,
        ) as exc:
            skipped.append(dict(file=relative, reason=type(exc).__name__))
    return dict(files=count, findings=findings, skipped=skipped)


def sarif(report):
    """Emit notebook cell coordinates in the message, never as notebook JSON line numbers."""
    from urllib.parse import quote

    results = []
    for f in report["findings"]:
        location = {"artifactLocation": {"uri": quote(f["file"])}}
        message = f["action"]
        if f["cell"] is None:
            location["region"] = {"startLine": f["line"]}
        else:
            message = f"Cell {f['cell']}, line {f['line']}. " + message
        results.append(
            dict(
                ruleId=f["code"],
                level="warning",
                message={"text": message},
                locations=[dict(physicalLocation=location)],
            )
        )
        if related := f.get("related"):
            physical = {"artifactLocation": location["artifactLocation"]}
            label = "Related operation"
            if related["cell"] is None:
                physical["region"] = {"startLine": related["line"]}
            else:
                label += f" in cell {related['cell']}, line {related['line']}"
            results[-1]["relatedLocations"] = [
                dict(id=1, physicalLocation=physical, message={"text": label})
            ]
    driver = dict(
        name="LeakLens",
        rules=[dict(id=k, shortDescription=dict(text=v)) for k, v in RULES.items()],
    )
    return dict(
        version="2.1.0",
        runs=[
            dict(
                tool=dict(driver=driver),
                results=results,
                properties={"skipped": report["skipped"], "files": report["files"]},
            )
        ],
    )


def source_catalog():
    """Research and API references describe risk mechanisms, not detector accuracy."""
    common = "https://scikit-learn.org/stable/common_pitfalls"
    split = "https://scikit-learn.org/stable/modules/cross_validation"
    sampling = "https://imbalanced-learn.org/dev/common_pitfalls"
    time = "https://scikit-learn.org/dev/auto_examples/applications/plot_time_series_lagged_features.html"
    evidence = {
        "pre_cv_fit": ("A learned transformation precedes cross-validation", common),
        "pre_split_fit": ("A fitted transformation feeds a later split", common),
        "pre_split_selection": (
            "Feature selection or projection precedes a split",
            common,
        ),
        "pre_split_resample": ("Sampling precedes partitioning", sampling),
        "holdout_fit": ("A held-out partition is passed to fitting", common),
        "holdout_resample": ("Sampling is applied to evaluation rows", sampling),
        "holdout_tuning": (
            "Held-out observations enter hyperparameter search",
            "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV",
        ),
        "holdout_monitor": (
            "A held-out partition is used for model monitoring",
            "https://xgboost.readthedocs.io/en/latest/python/python_api.html",
        ),
        "train_score": ("Estimator scoring reuses its fitting input", split),
        "train_metric": ("In-sample predictions feed a performance metric", split),
        "reversed_metric": (
            "A predicted value occupies the observed-label argument",
            "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html",
        ),
        "hard_auc": (
            "ROC AUC receives discrete decisions",
            "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html",
        ),
        "fold_state": (
            "Fold iterations may share estimator state",
            "https://scikit-learn.org/stable/glossary.html",
        ),
        "cell_order": (
            "Notebook execution counts go backwards",
            "https://arxiv.org/abs/2504.16180",
        ),
        "unseeded_split": ("A shuffled split lacks an explicit random state", split),
        "future_shift": ("A negative row shift reads future observations", time),
        "centered_window": ("Centered rolling windows can include later events", time),
        "future_join": (
            "An as-of join can match a future event",
            "https://docs.feast.dev/v0.42-branch/getting-started/concepts/point-in-time-joins",
        ),
        "in_sample_encoding": (
            "A target encoder transforms its fitting rows",
            "https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html",
        ),
    }
    return {
        code: dict(
            category="Source",
            action=action,
            description=evidence[code][0],
            requires=["scan"],
            sources=[evidence[code][1]],
            severity="review",
        )
        for code, action in RULES.items()
    }
