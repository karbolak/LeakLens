# Impact studies

Impact tools require `pip install 'leaklens[probes]'`. Use development data and a trusted scikit-learn classifier. Exclude IDs, labels, timestamps and other metadata from `--features`. Put preprocessing inside the estimator pipeline.

## Paired ablation

Fit the same recipe with and without selected predictors on each evaluation design. The ablation uses the same held-out rows. Random, grouped, chronological and future-new designs test different populations and should not be compared as if only the split changed.

```sh
leaklens impact development.csv --target label --features age score result_code \
  --ablate result_code --group subject --bootstrap 2000 --permutations 999 \
  --html impact.html
```

Bootstrap intervals resample rows, groups, or contiguous time blocks and condition on the fitted predictions. They do not include training or tuning uncertainty. Choose `--block-size` for time data. Intervals are withheld when there are too few independent units or class support. Paired swap p-values randomize the two fixed prediction assignments within each unit. It evaluates the paired difference under exchangeable assignment of the two models’ predictions. It does not shuffle labels or refit models. Multiple comparisons are not adjusted.

## Nested validation

Select hyperparameters on inner folds and score the chosen estimator once on each outer fold. The outer score measures the full selection procedure. Keep all learned preprocessing in the estimator pipeline. Grouped and chronological folds preserve the specified boundaries. `--gap` omits distinct time points between train and test.

```sh
leaklens nested development.csv --target label --features age score \
  --group subject --outer 5 --inner 3 --html nested.html
```

Built-in CLI recipes are `tree`, `logistic` and `knn`. The Python API accepts a trusted estimator and parameter grid. Read the selected parameters and individual fold scores. Fold standard deviation describes fold variation, not a confidence interval. [Scikit-learn documents the selection bias from using the same cross-validation scores for tuning and evaluation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

## Controlled copying

`contaminate` replaces training rows with validation rows of the same class. It keeps training size and class counts fixed, then measures each fitted model on the same validation records. The replaced rows are part of the treatment, so results describe this experiment only. Existing feature overlap and duplicate validation vectors are rejected.

```sh
leaklens contaminate train.csv validation.csv --target label \
  --features signal_a signal_b --levels 0 .01 .05 .1 .25 .5 \
  --repeats 20 --seed 42 --html contamination.html
```

The example [study script](../examples/impact_study.py) creates independent random labels and features. At 0% copied rows its mean balanced accuracy is 0.529. At 75% it is 0.881. This illustrates how copying validation records can raise a nearest-neighbor score even when labels contain no signal in the original features. It is a synthetic demonstration, not an estimate of real-world bias. Run `python examples/impact_study.py` to regenerate the JSON and HTML reports.

All HTML reports are self-contained. JSON is printed to standard output. Reports contain aggregate metrics and configuration, not raw records.

The interval implementation follows the paired resampling principle exposed by [SciPy's bootstrap API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). Group and time blocks are preserved to match the sampling design. Small-sample intervals remain uncertain even when a numerical interval is returned.
