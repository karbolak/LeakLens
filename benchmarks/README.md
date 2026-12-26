# Source scanner regression benchmark

Run from the repository root with LeakLens installed.

```sh
python benchmarks/evaluate.py --check
```

The runner writes each short Python or notebook fragment to a disposable directory and parses it without executing it. Each pair has one expected finding code for the risky variant and no expected codes for its control. Inputs are illustrative snippets with implicit variables and library imports. Notebook examples specify execution counts. The benchmark counts distinct (snippet, code) matches. An incorrect rule counts as both an extra alert and a miss when the intended rule is absent. A skipped case aborts the run. Review changes before regenerating results with `python benchmarks/evaluate.py`.

| Fixture set | Pairs | Expected codes found | Extra alerts | Corrected programs flagged |
|---|---:|---:|---:|---:|
| [Development](scanner_cases.json) | 28 | 28 | 0 | 0 |
| [Challenge](challenge.json) | 16 | 15 | 0 | 0 |

[Full results](results.json) include every expected and observed code. The challenge set was exercised during development, including improvements for aliases and literal conditions. These are regression measurements on authored examples. They do not estimate precision on unseen repositories. The remaining miss uses a dynamically assembled string to call fit_transform. Scanner coverage is bounded to one file or notebook at a time.

A useful independent evaluation would sample public projects under suitable licenses, predeclare the expected deployment scenario and have independent reviewers adjudicate locations before running the scanner. Report unscannable inputs, disagreement, alerts per project and confidence intervals clustered by project alongside rule-level precision and recall.
