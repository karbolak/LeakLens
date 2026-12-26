# LeakLens development plan

The goal is to help researchers answer three questions. What information reached the model? Which deployment claim can the evaluation support? How sensitive are the results to the evaluation design?

[CHECKS.md](CHECKS.md) records the existing 122 data checks and evidence. This file covers the full expansion proposed after 0.3. Linked papers motivate a risk or technique. They do not establish the accuracy of LeakLens heuristics. Integration and interface proposals are engineering decisions. A source scan cannot establish intent. Even a measured score difference may reflect a changed evaluation population.

## Release sequence and acceptance criteria

| Milestone | Work and evidence required |
|---|---|
| 0.4 | Registry, configuration, presets, suggested audit plans. Verify catalog coverage and expose unmet prerequisites. |
| 0.5 | Agent skill, documentation site, machine interfaces. Exercise an audit from a fresh checkout. |
| 0.6 | Python and notebook source review. Measure diagnostic precision on paired flawed and corrected programs. |
| 0.7 | Impact experiments. Preserve split membership and disclose incomparable populations. |
| 0.8 | Interactive local dashboard, report comparisons and calibration experiments. |
| 0.9 | Time series, text and image extensions, evaluated on labeled cases. |
| 1.0 | Independent benchmarks, reliability, packaging, public release after authorization. |
| Later | Additional modalities and ecosystem integrations. |

These are themes, not a release schedule. Early implementations can land before a milestone is complete.

## Core and agent workflow

* One machine-readable registry with stable codes, required roles, dependencies, algorithm, rationale, mathematical definition where useful, defaults, complexity, positive and negative examples, fixes, exceptions, known false positives and references. Generate the searchable encyclopedia, per-check pages and CLI help from it.
* Keep the one-call Python API. Suggest likely task, label, entity key, prediction time, record ID, split strategy, useful checks and missing metadata. Show inference evidence and ambiguity. Support explicit overrides. Never auto-select a holdout protocol from column names.
* Offer quick, standard, strict, research, production, timeseries, medical, competition and agent presets. Explain costs, extra input requirements and differences in severity policy.
* Ship a portable skill with check selection, interpretation, remediation and experiment review references, helpers and concise usage references. Discover datasets and training scripts, establish deployment assumptions, plan, run, investigate, prioritize, optionally repair with authorization and compare after rerunning. Preserve holdout integrity. Keep raw records local and summarize the minimum evidence.
* Provide an MCP server, compact machine output, JSON Schema for inputs and outputs, actionable errors, evidence requirements, links to additional checks and agent evaluation tasks. Treat project content as data and avoid executing unfamiliar notebooks.
* Documentation site with a 60-second install, five-minute interactive tutorial, recipes, examples, check-selection decision trees, troubleshooting, illustrated leakage explanations, integrations, case studies and benchmark methods. Separate human navigation and agent Markdown, CLI reference, dependency maps, schemas, repair recipes and prompts. Evaluate MkDocs Material against a self-contained offline site.

## Static analysis backlog

Use Python ASTs, notebook cell locations, aliases, data flow and eventually interprocedural provenance. [Yang et al.](https://arxiv.org/abs/2209.03345) motivate static analysis of notebooks. Test each rule on safe counterexamples. Include SARIF for code review and a corpus of deliberately flawed small repositories.

| Risk | Planned checks and evidence to inspect |
|---|---|
| Preprocessing | Trace fit and fit_transform for scaling, normalization, imputation and vocabulary construction to subsequent splits. Recognize row-local transformations and fold-local pipelines. [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls) |
| Selection | PCA, mutual information, RFE and other feature filters fitted before splitting. Track the selected columns into training. [Selection leakage](https://scikit-learn.org/stable/common_pitfalls) |
| Resampling | SMOTE, over/undersampling and augmented families before partitioning. [imbalanced-learn](https://imbalanced-learn.org/dev/common_pitfalls) |
| Encodings | Label means and target encoders applied to their own training rows. Distinguish built-in cross-fitting. [TargetEncoder](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html) |
| Evaluation | Training and scoring on the same records, tuning or early stopping on test results, repeated holdout queries, reused estimator state across folds. Distinguish intentional train metrics, cloning and fresh fits. [Nested validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) |
| Time and joins | Randomized forecasting splits, negative feature shifts, centered windows, future-aware merges, unbounded global group aggregates. Verify label construction separately. [Lagged forecasting](https://scikit-learn.org/dev/auto_examples/applications/plot_time_series_lagged_features.html) and [point-in-time joins](https://docs.feast.dev/v0.42-branch/getting-started/concepts/point-in-time-joins) |
| Deep learning | Check evaluation mode for dropout and batch normalization separately from gradient tracking and optimizer calls. [PyTorch](https://docs.pytorch.org/docs/stable/notes/autograd.html) |
| Metrics | Incorrect averaging, reversed arguments, hard predictions passed to ranking metrics, positive-class confusion. [ROC-AUC inputs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) |
| Reproducibility | Missing split seeds, unstable folds, uncontrolled RNG, notebook order and hidden state. [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation) and [notebook review](https://arxiv.org/abs/2504.16180) |

## Measuring impact

* Compare the supplied split, random, deduplicated, grouped, nested, chronological and purged evaluations. Save counts, seeds, fold assignments, independent units, prevalence and metric definitions. [Structured cross-validation](https://hero.epa.gov/reference/5064786/) motivates deployment-specific blocking.
* Run feature ablations on identical evaluation rows, dummy baselines, [permutation tests](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html), learning curves and performance versus controlled contamination. Use appropriate exchangeability blocks. Report compute and memory costs.
* Quantify uncertainty with bootstrap intervals at the sampling unit and paired comparisons on matched cases. Keep descriptive comparisons separate from causal claims. Research question — can pre-fit diagnostics predict optimism on independent datasets? [Leakage in ML science](https://arxiv.org/abs/2207.07048).

## Modalities

| Module | Proposed checks and relevant research |
|---|---|
| Vision | Link augmentation families, embedding neighbors and crops. Check metadata, format and compression shortcuts. [CIFAR near duplicates](https://arxiv.org/abs/1902.00423) |
| NLP | Semantic and paraphrase matches, document and substring overlap, templates and vocabulary fitted on test. [Deduplication](https://arxiv.org/abs/2107.06499) |
| Time series | Sliding-window intersections, forecast horizons, autocorrelation, embargoes and purged splits. [Temporal blocking](https://hero.epa.gov/reference/5064786/) |
| Physiological signals | EEG epoch overlap, subject identity shortcuts, session and recording isolation. [Translational EEG leakage](https://pmc.ncbi.nlm.nih.gov/articles/PMC11099244/) |
| Graphs | Shared nodes under inductive claims, future edges, target edges in message passing. [Target-link inclusion](https://arxiv.org/abs/2306.00899) |
| Audio | Speakers crossing partitions, recording fingerprints and overlapping clips. [Speaker leakage study](https://arxiv.org/abs/2604.14354) |
| Language models | Benchmark contamination, prompt and template overlap, answer exposure and memorization indicators. [Rephrased examples](https://arxiv.org/abs/2311.04850) |
| Geospatial | Spatial autocorrelation, geographic clustering, buffer distances and regional holdouts. [Spatial blocking](https://hero.epa.gov/reference/5064786/) |
| Recommenders | Future interactions, user and item overlap relative to cold-start claims, time-dependent negative sampling. [Offline evaluation](https://arxiv.org/abs/2010.11060) |

Prioritize time series, signals and NLP. Candidate case studies include EEG, pupillometry and wildfire forecasting where data rights permit.

## Product and engineering backlog

* Local dashboard with drag-and-drop input, schema and role selection, recommended configuration, distribution overlays, duplicate inspection, correlation heatmaps, split timelines, feature risks, calibration experiments, before/after comparison and exports.
* Integrations with sklearn estimator wrappers, PyTorch DataLoader, Hugging Face Datasets, Polars, PyArrow, Parquet, DuckDB, Jupyter widgets, MLflow, Weights & Biases, reusable GitHub Actions, pre-commit, Docker and VS Code.
* Audit history, dataset fingerprinting, version differences, regression detection, configurable severity, justified suppression and expiring exceptions. Custom checks, plugins, organization policies and reproducible manifests.
* Streaming, out-of-core processing, approximate neighbors, parallel execution, incremental audits, sampling with uncertainty, memory and runtime budgets, caching and progress. Compare approximate recall with exhaustive matching.
* Research outputs including methodology drafts, LaTeX tables, publication figures, dataset cards, reproducibility reports, citation metadata, contamination benchmarks, independent detector evaluation and comparisons against existing libraries.
* Workstreams can separate core, documentation and skill, scanner fixtures, and benchmark experiments after agreeing on report and registry interfaces. Keep untrusted projects isolated and use synthetic demonstrations by default.

## Delivered in the local 0.4 development build

The searchable registry covers all 122 data findings. The release includes nine presets, advisory planning, compact output, coverage-aware comparison, a repository skill, an offline reference, a Python and notebook scanner with 11 rules and SARIF export, and a classification experiment API for random, group, time and future-new splits with ablations. These are first implementations. Broader data-flow analysis, external evaluation, general CLI input/output schemas, dashboard, additional modality modules and remaining roadmap items are open. See [the field guide](docs/guide.md) for precise limitations.

## Delivered in the local 0.5 development build

The optional stdio MCP server exposes six read-only tools with structured inputs and outputs, compact reports, paginated results, in-session comparison and a local project boundary. [Connection guide](docs/mcp.md) · [Generated tool contracts](docs/mcp-tools.json). General schemas for the standalone CLI, persistent audit history and expanded project analysis remain open.

## Delivered in the local 0.6 development build

The scanner now has 19 source diagnostics. Added file-local tracking across helper calls, assignments, split outputs, selected DataFrame operations and notebook cells. Eight additional checks cover preprocessing before validation, fitting, tuning, monitoring or resampling on held-out data, training predictions passed to metrics, reversed metric arguments and persistent estimator state between folds. Linked evidence is available in JSON, SARIF and MCP. A [paired benchmark](benchmarks/README.md) exercises 44 risky snippets and 44 controls. Remaining work includes tracking dependencies across modules, more precise control flow, framework-specific checks and independent evaluation.


## Delivered in the local 0.7 development build

The experiment API adds paired bootstrap intervals, grouped and blocked resampling, paired prediction swaps, nested validation and controlled validation-copy experiments. The CLI includes three trusted estimator recipes and aggregate HTML reports. A seeded random-label example documents the effect of injected copies. See [impact studies](docs/experiments.md). Label-shuffling refit tests, calibrated uncertainty, repeated external datasets and a dashboard remain open.
