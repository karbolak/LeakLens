# LeakLens

[Start here](docs/guide.md) · [Search all checks](docs/index.html) · [Agent skill](skills/leaklens/SKILL.md) · [Research roadmap](ROADMAP.md)

Audit tabular train/test splits locally before fitting a model. Each finding includes an explanation, a proposed fix and, where applicable, counts and example row positions. The audit never modifies the data. [Sample report](examples/report.html) · [JSON](examples/report.json) · [Benchmark](benchmarks/README.md) · [Impact study](docs/experiments.md)

## Measure evaluation sensitivity

Use the [impact study tools](docs/experiments.md) for paired ablations, nested validation and controlled contamination. The [synthetic example](examples/impact-study.html) shows how copied validation records can raise a score.

## Review source code

Run `leaklens scan src` to check Python and notebook workflows without executing them. Use `leaklens checks pre_cv_fit` to inspect a rule. [Scanner guide](docs/guide.md#inspect-code-without-running-it) · [Paired benchmark](benchmarks/README.md)

## Agent access

Use the [portable skill](skills/leaklens/SKILL.md) with the CLI, or install the optional [read-only MCP server](docs/mcp.md) with six tools for discovery, review and comparison. See [tool schemas](docs/mcp-tools.json).

## First audit

Use Python 3.11+ in a virtual environment. From this checkout run:

```sh
python -m pip install -e .
leaklens examples/train.csv examples/test.csv --target label --group subject --timestamp visit --html audit.html --json audit.json --fail-on never
```

On NixOS, run `nix develop`, then `uv venv` and `uv pip install -e '.[dev]'`. Use `.venv/bin/leaklens` and `.venv/bin/python` inside that shell. For this existing local checkout the environment is already installed.

Open audit.html in a browser. Try filtering by critical severity. The example repeats subject B and includes a training visit after the first test visit. To predict future visits for **new** subjects, choose a chronological cutoff and hold out entire subjects. To forecast for known subjects, omit the group constraint and enforce prediction-time availability instead.

## Python

```python
from leaklens import audit

r = audit(
    "examples/train.csv",
    "examples/test.csv",
    target="label",
    group="subject",
    timestamp="visit",
)
r.show()
r.save("audit.html")
for finding in r.findings:
    print(finding.code, finding.positions, finding.action)
if r.failed("critical"):
    print("Review the split before training")
```

DataFrames work directly. Use them to control CSV parsing, especially leading zeros in IDs and text like NA. Supply flat scalar columns with unique string names. Index values are ignored. Test labels are optional. Never use final test labels to tune features or thresholds. Debug on validation data and reserve a fresh holdout for final evaluation.

| Python keyword | What it declares |
|---|---|
| target | Training label. Omit only if labels are absent or already removed. |
| task | classification, regression, or auto. Auto treats nonnumeric labels and numeric labels with at most 2–20 distinct values depending on sample size as categorical. Override for counts or many classes. |
| group | Entity column or list of independent isolation constraints. For composite identities create one key first. |
| sample_id | Unique observation key, distinct from a repeatable entity. |
| timestamp | Prediction time. Requires training times strictly before the earliest test time. Use ISO dates. Naive times are read as UTC. |
| gap | Extra separation such as "7D". Includes the lower boundary. |
| label_time | Time the training label became known. |
| available_at | One or more columns recording when inputs became available in each split. |
| features, exclude | Explicit feature list or columns to ignore. All roles above are automatically excluded. |
| near | Optional nonnegative RMS threshold on numeric features standardized by train population SD. Constant dimensions use scale 1. Incomplete rows are skipped. |

CLI options use hyphens, e.g. `--sample-id row_id --available-at lab_time note_time`. Put CSV paths first. Exit codes are 0 for below threshold, 1 for findings at or above threshold and 2 for usage or input errors. Use `--fail-on critical` (default), `warning`, `info` or `never`. Reports are written before a findings exit. HTML and JSON include column names and up to five zero-based row positions per row-level finding. Exact and numeric near matches include example (train, test) position pairs. Keep reports private for sensitive datasets.

## Check reference

Checks depend on column types, sample sizes and declared roles. The checked field lists codes evaluated by the report. Warnings require context. A clean report cannot establish that preprocessing, feature selection or tuning respected the split.

| Area | Finding codes and interpretation |
|---|---|
| Shared observations | exact, partial_match (missing feature), train_duplicates, test_duplicates, conflict (different label on matching features). Missing values in the same position compare equal. Repeated features may be legitimate. |
| Similarity | normalized (Unicode NFKC, case and whitespace), near (numeric nearest neighbour), image_near (optional image audit). Check originals before regrouping. |
| Isolation | group_overlap, missing_group, id_overlap, duplicate_id, missing_id. Resolve unknown keys before trusting isolation checks. |
| Time | invalid_time, time_overlap, embargo, label_window, early_label, future_feature. Check timezone assumptions and point-in-time joins. |
| Target proxies | target_copy (≥3 observed pairs with variation), correlation (absolute Pearson ≥0.98, ≥20 finite pairs), mapping (deterministic repeated categories, ≥20 pairs, ≥3 per category, average ≥5), missing_proxy (binary label determined by missingness, ≥20 labels). Investigate lineage and availability before removing predictive features. |
| Label support | missing_target, single_target, imbalance (≥90% majority), rare_class (<5), new_class, absent_class, label_shift (total variation ≥0.2 with ≥30 observations per split). |
| Drift | numeric_shift (KS distance ≥0.3), category_shift (total variation ≥0.3, ≤50 training categories), both require ≥30 values per split. missing_shift (≥20 percentage points), out_of_range (≥10% of test rows), unseen. These are effect-size screens. |
| Schema | missing_feature, extra_feature, order, type_change (numeric vs other), duplicate_column, identifier. Inspect the fitted schema. |
| Quality | empty_column, empty_row, sparse (≥50% missing), constant, infinite, blank, category_alias. Check joins and impute inside each fold. |

## Other workflows

```python
from sklearn.model_selection import GroupKFold
from leaklens import audit_cv, audit_images

reports = audit_cv(df, GroupKFold(5), target="label", group="patient")
images = audit_images(train_paths, test_paths, distance=4)
```

Install scikit-learn for splitters and the images extra for Pillow. Use one group column with group-aware splitters. Fold positions refer to each subset. Image matching compares 128-bit horizontal and vertical difference hashes with a Hamming threshold. Low-texture images can collide and crops can be missed. Runtime is quadratic in the worst case. Tabular checks run in memory and nearest neighbours can be slow in high dimensions.

## Validation

Install the dev extra and run `python -m pytest -q` and `ruff check .`. Reproduce the CSV with `python examples/benchmark.py > examples/results.csv`. The benchmark measures whether a **split** triggered a specific code. Each setting uses ten injected and ten independent clean splits of 200 train and 200 test Gaussian rows. Seeds repeat across settings. Injection replaces 1, 10 or 40 rows with exact copies, shared group IDs or copies with Gaussian noise (SD 0.01). Timing includes the entire tabular audit.

At near=0.015 all ten clean two-dimensional controls triggered, compared with zero of ten six-dimensional controls. Calibrate on clean validation splits with similar sample size, dimensionality and density, then check sensitivity on realistic perturbations. These small synthetic trials do not measure real-world precision.

## Extended audits in 0.2

[See the complete 122-check inventory and source notes](CHECKS.md). The reference above covers the original detectors. Run the core audit first. Add only the assumptions that match your deployment. Audit output lists the codes that ran at least once. Coverage can differ by column and partition.

### Try a data contract

```sh
leaklens examples/train.csv examples/test.csv --target label --group subject --timestamp visit --policy examples/policy.json --html audit.html --fail-on never
```

This flags two values outside the declared site vocabulary. Inspect the new site and the capitalization variant separately before updating the contract.

Pass a dictionary as `policy=` in Python or a trusted JSON file with `--policy`. All sections are optional. The following illustrates the complete format on a hypothetical dataset. Choose relevant fields and thresholds.

```json
{
  "columns": {
    "age": {"kind":"integer", "required":true, "bounds":[0,120], "coverage":1},
    "city": {"allowed":["A","B"], "distinct":[1,2]},
    "record": {"unique":true, "pattern":"[A-Z][0-9]{4}", "length":[5,5]}
  },
  "rows":[100,50000],
  "keys":[["person","visit"]],
  "ordered":[["low","high"]],
  "sums":[{"columns":["a","b","c"],"total":1}],
  "references":{"city":["A","B"]},
  "weight":"importance",
  "geo":{"lat":"latitude","lon":"longitude","km":5},
  "lineage":{
    "fit_ids":["R0001","R0002"],
    "holdout_used":false,
    "in_sample_encoding":false,
    "resampled_before_split":false
  }
}
```

* Both splits must contain declared columns. Set required to disallow missing values. Logical kinds are integer, number, boolean, string and datetime. For datetime, pass pre-parsed DataFrames. Bounds and lengths are inclusive. Regular expressions use full matching. Field rules except required and coverage tolerate nulls. Row sums require complete numeric inputs. Ordered pairs compare comparable observed values using the loaded dtype.
* Each keys entry defines a unique, complete, disjoint compound identity. Reference lists contain all accepted foreign keys. These columns remain model inputs unless explicitly excluded. Weight is excluded automatically. Effective sample size uses the squared sum divided by the sum of squares. Weights do not change the remaining diagnostics.
* Geographic checks assume decimal degrees on a sphere with radius 6371 km. Choose a buffer relevant to local dependence. Exclude coordinates explicitly if they are metadata.
* For fit_ids supply `sample_id="record"` or `--sample-id record`. Use the actual fit membership log with matching ID types. A log can cover one transformer or the union across steps. Omit unknown facts. The audit cannot reconstruct how a transformer was trained from the output table. Keep logs local.

### Additional automatic screens

With sufficient observations the default audit inspects text and numeric quality, class support per group, within-split label conflicts, time ordering and distribution changes. Key cutoffs include 98% dominance, 3 IQR outer fences, standard deviation or cardinality changing threefold, normalized Wasserstein distance 0.75, base-2 Jensen–Shannon distance 0.35 and a 0.7 change in Pearson correlation. Pairwise comparisons cover the first 64 numeric features with at least 30 paired values. Select subsets with features for wider tables. A rank association of at least 0.99 in magnitude invites review of a possible monotonic label transform.

### Predictions and slices

```python
report = audit(
    train, validation, target="label", probability="predicted_p", slices=["region"]
)
print(report.metrics)
```

Use binary labels 0 and 1 and held-out probabilities for class 1. Probability and slice columns must be in validation. Both are excluded from feature matching. CLI equivalents are `--probability predicted_p --slices region`. The threshold is 0.5. Only rows with valid labels and scores enter the metrics. ECE is the weighted mean absolute calibration gap across ten equal-width bins. Calibration and Brier alerts require 30 valid rows. Review errors at confidence ≥95%. Subgroup gaps compare maximum and minimum rates with at least 20 eligible rows per group per metric. An absolute gap ≥0.20 prompts investigation. Inspect underlying sample sizes and uncertainty separately. These descriptive comparisons cannot establish discrimination or causation.

### Optional model probes

Install the probes extra with `pip install -e '.[probes]'`. Use `probes=True` or `--probes` for numeric inputs. Use `text=["note"]` or `--text note` independently for long strings. The text check fits character 3–5 gram TF-IDF on training documents and searches for cosine similarity ≥0.90 in test documents of at least 20 characters. Identical trimmed strings are skipped. Inspect templates before grouping.

Numeric probes use complete finite rows. At 40 rows per side a four-fold classifier tests whether the split is predictable (AUC ≥0.80), and an Isolation Forest flags test scores below the training 0.5th percentile. Classification also checks each numeric feature with four-fold shallow trees at ≥0.95 balanced accuracy, requiring ten observed examples per class and complete training labels. Random folds can mix dates and entities. Use these probes solely for screening. The train-only model checks and per-feature cross-validation add computation.

### Verification and real datasets

Run `python -m pytest -q --catalog` to enforce a positive example for every documented code. Run `python examples/real_data.py > examples/real_results.csv` with the dev dependencies installed to reproduce [the dataset runs](examples/real_results.csv). Each of Iris, Wine and Diabetes uses five 75/25 splits. Classification splits are stratified. Each run also replaces the first test row with a training row. All 15 injected rows were located. Two original Iris splits already contained exact feature matches. The original splits have no verified leakage ground truth. These runs demonstrate localization and alert volume, without estimating overall real-world precision or recall.

## Calibrating near matches in 0.3

A radius that works for six numeric features can flag almost every clean split with two features. Use a separate pool of clean, independent rows representative of deployment. Keep the final test set out of calibration. For grouped observations or time-dependent data, random row calibration can misrepresent dependence. Use a manually validated radius for those designs.

```python
from leaklens import audit, calibrate_near, NearProfile

features = ["x0", "x1"]
profile = calibrate_near(
    "clean.csv",
    features=features,
    train_rows=200,
    test_rows=200,
    alpha=0.05,
    controls=100,
    noise=[0.001, 0.01],
    seed=42,
)
profile.save("near.json")
report = audit(
    "train.csv", "test.csv", features=features, near=NearProfile.load("near.json")
)
report.save("audit.html")
```

Equivalent CLI commands:

```sh
leaklens calibrate clean.csv --features x0 x1 --train-rows 200 --test-rows 200 \
  --controls 100 --alpha 0.05 --noise 0.001 0.01 --output near.json
leaklens train.csv test.csv --features x0 x1 --near-profile near.json --html audit.html
```

1. The reference pool is shuffled with the supplied seed. Each disjoint block has one train and one test partition. Leftover rows are unused. With 200 + 200 rows per block, a 5% target and 100 control blocks, the minimum is 47,600 rows. More calibration blocks improve threshold resolution.
2. Each block contributes its minimum positive standardized nearest-neighbor distance. A query with an exact match is handled separately by the exact check. A block without positive distances contributes infinity. With n calibration blocks, the cutoff is just below the observation at one-based rank floor((n + 1) × alpha). Calibration rejects ranks below one and nonfinite cutoffs.
3. The last control blocks estimate how often a **whole clean split** triggers at least one near alert. The report includes a [95% exact binomial interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html). Ten controls, the default, give a rough diagnostic. Increase controls for a more precise estimate. The requested rate is a target, not a guarantee for future populations.
4. Optional noise levels simulate a copy of one random train row per control block with Gaussian perturbations in training SD units. The same row and perturbation direction are used across levels. A hit requires the correct source as nearest neighbor within the threshold and a nonzero distance. Controls and simulations do not influence the threshold. Repeated measurements, tied neighbors and realistic domain perturbations deserve separate validation.
5. The JSON profile stores feature names, counts, seed, threshold and aggregate results. Audits require matching numeric features in order, matching partition sizes and finite values. The profile cannot detect changes in measurement units or data provenance. Recalibrate when those change.

### Paired synthetic experiment

Run `python examples/calibration.py > examples/calibration_results.csv` to reproduce [the comparison](examples/calibration_results.csv). Each dimension uses 199 calibration blocks and 200 controls. Each evaluation condition uses the same 50 fresh Gaussian splits of size 200 + 200. One row is replaced by a noisy copy for each injected trial. Noise in this experiment uses the population SD of one.

| Inputs | Radius | Clean splits flagged | Source located at SD 0.001 | Source located at SD 0.01 |
|---|---|---:|---:|---:|
| 2 | Fixed 0.015 | 50/50 | 50/50 | 44/50 |
| 2 | Calibrated 0.00145 | 1/50 | 44/50 | 0/50 |
| 6 | Fixed 0.015 | 0/50 | 50/50 | 48/50 |
| 6 | Calibrated 0.12021 | 2/50 | 50/50 | 50/50 |

Inspect both columns of source recovery before adopting a radius. In two dimensions the stricter threshold missed all copies at the larger perturbation. An alert elsewhere in the split would conceal this failure if evaluation measured only whether the split triggered.
