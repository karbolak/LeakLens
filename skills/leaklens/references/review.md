# Check selection and interpretation

| Claim or symptom | Evidence to collect | Repair and verification |
|---|---|---|
| New subjects | Use --group on the stable entity ID. Inspect missing groups and class support. | Split by entity before windowing. Recheck disjoint membership and class counts. |
| New records | Use --sample-id for unique observation IDs. Exclude metadata from similarity checks. | Group exports or augmentations from the same observation. Inspect shared feature vectors for natural ties. |
| Prospective forecast | --timestamp at prediction, --label-time at training outcome availability, --available-at for feature collection times, --gap for a documented embargo | Rebuild joins as of prediction. Check that chronological test evaluation reflects the actual update schedule. |
| Huge accuracy | Inspect target copies, rank proxies, annotations, encoders and train-only model probes with --probes. | Audit lineage and ablate suspect inputs on the same validation rows. A predictive feature alone does not prove leakage. |
| Fit history available | Supply --sample-id and --policy with lineage.fit_ids from the actual fit log. | Refit inside each training fold and compare logged IDs again. Missing logs leave this question open. |
| Text templates | Use --text with long shared text features. | Review repeated passages and separate source families. |
| Numeric near matches | Use --features and an independently calibrated --near-profile. | Verify measurement units, source identity and sensitivity to realistic perturbations. Avoid automatic deletion. |
| Group outcomes | Use --probability and --slices with binary evaluation data. | Inspect denominators and sampling before interpreting disparities. |

For a specific finding run `leaklens checks CODE`. Review requires, sources and action. Additional prerequisites include adequate sample size and compatible data types. The checked list records codes evaluated at least once. Coverage contains code, scope and column triples. Diff reports persistent, introduced, resolved, newly_checked and unchecked records. A changed cohort or policy can invalidate comparison.

For future unseen subjects, combine both constraints. Train strictly before the time cutoff and evaluate later entities absent from training. Check support after exclusions. Group splitting alone can admit later training events. Use the local full JSON report for zero-based positions when compact output lacks sufficient evidence.
