# LeakLens field guide

## Review the example in five minutes

From the repository root install into an isolated environment with `python -m pip install -e '.[probes,images]'`. For NixOS launch `nix develop`, then activate the existing environment with `source .venv/bin/activate`. Use a fresh output directory so existing reports stay intact.

```sh
leaklens plan examples/train.csv
leaklens checks group_overlap
leaklens examples/train.csv examples/test.csv --target label --timestamp visit --group subject --preset agent --json before.json --html before.html --fail-on never
```

The example asks whether a classifier generalizes to future unseen subjects. The planner matches column names and parses candidate times. Inspect label definitions and confirm what was known at prediction. Its task guess uses a cardinality heuristic. It never changes an audit automatically. Override ambiguous roles with --target, --group, --sample-id and --timestamp.

The example contains a shared subject and a training event after testing begins. A grouped split by itself still permits future records. Choose a cutoff, keep training events strictly before it, and evaluate future subjects absent from training. Confirm labels were already available. If exclusion leaves incomplete class support, obtain a larger holdout or report that performance cannot yet be estimated.

Run the same command with the repaired files, writing after.json. Use `leaklens diff before.json after.json`. Introduced and resolved findings require matching coverage by code, scope and column. Unchecked and newly_checked show changes in coverage. Older reports without coverage cannot prove resolution. Persistent findings include counts where available. Always compare equivalent data populations and policies before interpreting changes.

## Presets

| Preset | Role requirements and behavior | Default failure level |
|---|---|---|
| standard | All applicable automatic checks | critical |
| quick | Skip per-feature drift, target proxies and extended screens. Explicit checks still run. | critical |
| agent | Standard checks with compact CLI stdout. Full --json output still available. | critical |
| strict | Standard analysis with a lower failure threshold | warning |
| research, competition | Require target and enable optional numeric probes. Both use the same evaluation settings. | warning |
| medical | Require group isolation. No clinical certification is implied. | critical |
| timeseries | Require prediction timestamp | critical |
| production | Require a nonempty policy | critical |

Use `audit(..., preset="strict").failed()` or CLI --fail-on to gate evaluation. An audit exits 0 below threshold, 1 for findings and 2 for invalid CLI inputs. Use --fail-on never for exploration. In agent mode the 12 highest-priority findings are printed without row examples. Column names may still be sensitive. Use full reports locally for positions.

## Inspect code without running it

```sh
leaklens scan examples
leaklens scan path/to/notebook.ipynb
leaklens scan src --sarif > review.sarif
```

Review this small example:

```python
scaled = StandardScaler().fit_transform(x)
a, b, c, d = train_test_split(scaled, y, random_state=42)
```

Here the scaler learns from rows later assigned to evaluation. Instead split the raw data, fit the scaler only on training rows and transform the others with that fitted instance. For cross-validation put the scaler in the estimator pipeline.

The scanner parses Python ASTs and notebook code cells in file order. It follows aliases, split outputs, literal DataFrame column assignments, common estimators and simple functions defined earlier in the file. It tracks selected positional and keyword arguments, returns and literal Boolean branches. Calls stop at recursion, six nested helper expansions or 2,000 helper expansions per review context. Unknown branches can be visited in source order without path-sensitive merging. A skipped notebook cell clears prior bindings. It cannot resolve runtime-generated method names, most decorators or cross-file function bodies. It cannot prove runtime control flow or track every wrapper, object mutation or alias. It does not execute files. Inspect skipped files and cells, especially notebook magics. Inputs above 5 MB are skipped. Directory traversal excludes symlinks, hidden paths, common environments and build directories. Notebook cells and lines start at one. By default scan exit 0 means the command completed. Inspect the JSON findings list or SARIF results. Keep sensitive paths private.

### What to inspect at linked locations

A finding can include a related cell and line. The first location identifies the operation to review. The second connects it to the split, fit or score that made the operation relevant. Notebook coordinates are one-based within the notebook and cell. SARIF records notebook cell references in messages. The scanner omits source text.

| Codes | Review question |
|---|---|
| pre_split_fit, pre_split_selection, pre_split_resample, pre_cv_fit | Did any learned transformation, selection or resampling use validation rows? Inspect manual centering as well as fitted objects. Run inside a fold-local pipeline. |
| holdout_fit, holdout_tuning, holdout_resample, holdout_monitor | Was the second partition of train_test_split meant for final evaluation? A validation split used for early stopping can be legitimate if another test set stays untouched. |
| train_score, train_metric | Do reported metrics use predictions on fitting rows? An explicitly labeled training score is a legitimate diagnostic. |
| reversed_metric, hard_auc | Are observed outcomes first and ranking scores continuous? Inspect custom predict implementations. |
| fold_state | Does a warm-start or incremental estimator survive between folds? Check reinitialization and whether sequential learning is the intended experiment. |
| in_sample_encoding, future_shift, centered_window, future_join | Is each feature available at prediction? A future shift used solely to construct labels may be correct. |
| cell_order, unseeded_split | Can the training process be reproduced? Check execution history, stored split indices and external seeding. |

The scanner treats train_test_split outputs as alternating train and evaluation partitions. If only a development split is monitored, a holdout alert may require clarification rather than a code change. Similar syntax can occur outside ML libraries. Review the evidence before attributing leakage.

## Source review in CI

Run `leaklens scan src --sarif --fail-on any > review.sarif` to retain SARIF even on exit 1. Use --fail-on findings for alerts only, incomplete for skipped inputs or zero discovered files, any for either, or never for report-only mode. Defaults exclude hidden, build and dependency directories. Unsupported runtime behavior can escape a syntactically complete scan.

Try `leaklens checks pre_cv_fit` and `leaklens checks holdout_monitor` to see the action and references for a single source rule. [Benchmark details](../benchmarks/README.md) include all expected and observed codes.

## Measure sensitivity

See the [impact study guide](experiments.md) for nested validation, uncertainty estimates, controlled copying and CLI recipes.

Install the probes extra and use a trusted scikit-learn classifier on development data with usable predictors. Example with a synthetic label copy:

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from leaklens import impact

y = np.tile([0, 1], 100)
data = pd.DataFrame(
    {
        "label": y,
        "copy": y,
        "signal": np.zeros(200),
        "subject": np.arange(200) // 2,
        "visit": pd.date_range("2020-01-01", periods=200),
    }
)
results = impact(
    DecisionTreeClassifier(random_state=7),
    data,
    target="label",
    group="subject",
    timestamp="visit",
    ablate=["copy"],
    joint=True,
)
print(results)
```

The tree reaches 1.0 balanced accuracy with the copy and 0.5 without it. This comparison uses the same held-out rows for each ablation. The random, group, time and optional future_new experiments use different evaluation populations. They cannot isolate the cause of a performance change. The latter uses future entities absent from earlier training. Check skipped designs, class coverage and shared groups. Tiny or unstratifiable datasets may be rejected. Only supervised classification is supported. Exclude all other metadata via features. Refit preprocessing within the supplied pipeline and seed randomized estimators separately.

## Task an agent

Copy [the LeakLens skill](../skills/leaklens/SKILL.md) into a project skill directory. Install LeakLens in the same Python environment used for checks.

> Use $leaklens to review whether the data support predicting outcomes for new subjects next month. Inspect the Python and notebooks without running them. Use development data only. Keep raw records local. Report the evidence, untested assumptions and smallest correction for each important risk. Do not edit the project.

> Compare before.json and after.json. Separate repairs from checks that stopped running. Tell me which rows or logs I should inspect locally and how to verify the result.
