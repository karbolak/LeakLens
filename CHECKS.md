# LeakLens research inventory

This is the implementation checklist. Each inline code in the tables is a finding identifier, in the same order as the descriptions. References link to the research or design precedent. Rules, cutoffs and recommendations are local engineering choices. A finding is a lead to investigate. The sources do not validate these particular thresholds. Checks requiring information outside the two frames use explicit declarations. See README for inputs.

## Existing coverage

| Finding identifiers | Question | Precedent |
|---|---|---|
| `exact` `partial_match` `normalized` `near` `image_near` | Are input rows identical, shared on incomplete schemas, equivalent after normalization, numerically close or visually similar? | [Datalab](https://docs.cleanlab.ai/stable/cleanlab/datalab/guide/issue_type_description.html) |
| `train_duplicates` `test_duplicates` `conflict` | Are features repeated within either partition or associated with conflicting outcomes across them? | [Leakage taxonomy](https://arxiv.org/abs/2207.07048) |
| `group_overlap` `missing_group` `id_overlap` `duplicate_id` `missing_id` | Do groups or observation identifiers cross partitions, repeat unexpectedly or lack values? | [Group splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) |
| `invalid_time` `time_overlap` `embargo` `label_window` `early_label` `future_feature` | Are times usable, in chronological order, sufficiently separated and consistent with information availability? | [Feast](https://docs.feast.dev/v0.42-branch/getting-started/concepts/point-in-time-joins), [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) |
| `target_copy` `correlation` `mapping` `missing_proxy` | Does the feature copy, linearly predict, deterministically encode or reveal the outcome through missingness? | [Single feature contribution](https://docs.deepchecks.com/0.6/checks_gallery/tabular/methodology/plot_single_feature_contribution_train_test.html) |
| `missing_target` `single_target` `imbalance` `rare_class` `new_class` `absent_class` `label_shift` | Are labels complete, variable, balanced, sufficiently represented and comparable? | [Datalab](https://docs.cleanlab.ai/stable/cleanlab/datalab/guide/issue_type_description.html) |
| `numeric_shift` `category_shift` `missing_shift` `out_of_range` `unseen` | Do distributions, completeness, numeric support or vocabularies change? | [TFDV](https://www.tensorflow.org/tfx/tutorials/data_validation/tfdv_basic) |
| `missing_feature` `extra_feature` `order` `type_change` `duplicate_column` `identifier` | Do schemas align, and do redundant or key-like inputs remain? | [TFDV](https://www.tensorflow.org/tfx/tutorials/data_validation/tfdv_basic) |
| `empty_column` `empty_row` `sparse` `constant` `infinite` `blank` `category_alias` | Check missingness, variation, nonfinite values, empty strings and inconsistent spelling. | [Pandera](https://pandera.readthedocs.io/en/latest/reference/generated/pandera.api.checks.Check.html) |

## Additions to the standard audit

| Finding identifiers | Detection and follow-up | Precedent |
|---|---|---|
| `null_token` `mixed_numeric` `padding` `control_char` `unicode_variant` | Detect textual null markers, mixed numeric strings, padding, hidden controls and compatibility variants. Verify parsing before canonicalizing. | [Mixed nulls](https://docs.deepchecks.com/dev/tabular/auto_checks/data_integrity/plot_mixed_nulls.html) |
| `dominant_value` `minority_category` `lost_category` `cardinality_shift` `length_shift` | Screen for near constants, singleton categories, vanished levels, abrupt diversity and text width changes. Inspect upstream transformations. | [TFDV](https://www.tensorflow.org/tfx/tutorials/data_validation/tfdv_basic) |
| `extreme_value` `scale_shift` `wasserstein` `js_distance` | Screen outer IQR fences, changed standard deviation, standardized transport distance and categorical Jensen–Shannon distance. Compare units and populations. | [Wasserstein](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html), [JS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html) |
| `rank_proxy` `redundant_numeric` `dependency_shift` | Detect monotonic target transformations, near-linear feature pairs and changed pair correlations. Run ablation and check joins. | [Spearman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html) |
| `within_conflict` `nonfinite_label` `regression_shift` `label_type` | Check conflicting annotations inside each split, invalid numeric labels, regression target shift and incompatible label types. | [Datalab](https://docs.cleanlab.ai/stable/cleanlab/datalab/guide/issue_type_description.html) |
| `time_reversal` `irregular_time` `repeated_time` | Check row order, uneven sampling intervals and tied timestamps before positional splitting. | [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) |
| `group_dominance` `class_group_support` | Identify overrepresented entities and classes confined to a single group. Reassess feasibility of grouped validation. | [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) |

## Explicit contracts and provenance

| Finding identifiers | Detection and follow-up | Precedent |
|---|---|---|
| `required_column` `required_value` `domain` `bounds` `format` `length` `unique` `kind` `completeness` `cardinality` | Validate declared field presence, nullability, vocabulary, inclusive range, full regex, text length, key uniqueness, logical type, minimum coverage and distinct count. Reject broken exports. | [Pandera checks](https://pandera.readthedocs.io/en/latest/reference/generated/pandera.api.checks.Check.html) |
| `row_count` `compound_key` `key_overlap` `ordered_pair` `row_sum` `foreign_key` | Validate volume, composite key uniqueness and isolation, column ordering, sums and reference membership. Review joins and units. | [GX uniqueness](https://docs.greatexpectations.io/docs/reference/learn/data_quality_use_cases/uniqueness/), [AWS rules](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/dq-catalog-create-ruleset.html) |
| `invalid_weight` `zero_weight` `effective_sample` | Check invalid weights, excluded records and concentrated weight mass. Review influence. | Local extension of numeric constraints |
| `fit_overlap` `fit_unknown` `holdout_reuse` `target_encoding` `pre_split_resampling` | Compare logged fit IDs against held-out and unknown IDs. Check declared tuning reuse, in-sample encodings and resampling before splitting. Refit within folds. | [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls), [Leakage taxonomy](https://arxiv.org/abs/2207.07048) |
| `invalid_coordinate` `spatial_overlap` | Check coordinates and great-circle separation. Use buffered geographic blocks for new-location evaluation. | [Haversine](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.haversine_distances.html) |
| `cv_overlap` `cv_repeated_index` | Check reused positional indices between and inside each fold, independent of feature values. | [Group splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) |

## Prediction logs, optional model probes and media

| Finding identifiers | Detection and follow-up | Precedent |
|---|---|---|
| `invalid_probability` `confident_error` `prediction_collapse` `calibration_gap` `baseline_loss` | Validate binary scores. Review high-confidence contradictions, constant decisions, binned calibration error and Brier loss against train prevalence. | [Calibration](https://scikit-learn.org/stable/modules/calibration), [baseline models](https://scikit-learn.org/dev/modules/generated/sklearn.dummy.DummyClassifier.html) |
| `missing_slice` `small_slice` `accuracy_gap` `recall_gap` `false_positive_gap` `selection_gap` | Identify missing or weak subgroup support and compare error and selection rates across adequately supported groups. Investigate with domain experts. | [Fairlearn](https://fairlearn.org/main/api_reference/generated/fairlearn.metrics.MetricFrame.html) |
| `adversarial_shift` `single_feature` `isolation_outlier` | Cross-validate split membership and single numeric predictor performance. Score test anomalies against a train-only model. | [Classifier two-sample tests](https://arxiv.org/abs/1610.06545), [novelty detection](https://scikit-learn.org/dev/modules/outlier_detection.html), [Deepchecks](https://docs.deepchecks.com/0.6/checks_gallery/tabular/methodology/plot_single_feature_contribution_train_test.html) |
| `text_near` | Match character n-grams across splits. Review shared templates and edits. | [TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) |
| `image_invalid` `image_uniform` `image_small` `image_pixels` `image_mode` | Check decode failures, low entropy, small inputs, exact oriented RGB matches and unseen color modes. Review original image pipelines. | [Pillow](https://pillow.readthedocs.io/en/stable/reference/Image.html) |
