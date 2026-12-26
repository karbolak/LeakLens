# Commands

Use a trusted local LeakLens checkout. From its root install into an isolated environment with `python -m pip install -e '.[probes,images]'` where appropriate. On NixOS enter `nix develop`, then use `uv venv` and `uv pip install -e '.[probes,images]'` if needed. Invoke the absolute path to the checkout's .venv/bin/leaklens when auditing another repository. Skill installation alone does not install the package.

```sh
leaklens scan src
leaklens plan train.csv
leaklens checks group_overlap
leaklens train.csv validation.csv --target label --group subject --preset agent --json before.json
leaklens diff before.json after.json
```

Replace the example roles, filenames and output paths with verified project values. Omit group for a returning-entity evaluation. For diagnosis across individuals use complete subject isolation. Use explicit DataFrames with string dtypes for zero-padded identifiers. Numeric probes require the probes extra. Never assume a package of the same name on an index is the intended checkout.

The audit returns 0 below the requested severity, 1 for findings meeting the threshold, and 2 for CLI/input errors. Preserve reports on 1. The default threshold is critical. Agent output is JSON with severity counts, up to 12 findings, omitted count and notes. The separate --json file is a full report for comparison. Scan, checks, plan and diff return JSON. By default scan returns 0 even with findings. In 0.6 use --fail-on any to exit 1 for findings, skipped inputs or an empty scan. Read both the primary and related locations when present. Follow the actual data path before proposing a correction. Inspect findings and skipped, including empty scans. Use stdout for machine-readable results and stderr for input errors.

## MCP alternative in 0.5+

When the LeakLens server is connected, use project-relative paths and prefer its structured tools for supported checks. Use audit_plan and scan_source to inspect assumptions. Supply verified roles to audit_split with group as a list, for example `{"train":"train.csv","test":"validation.csv","target":"label","group":["subject"],"timestamp":"visit"}`. Read failed separately from tool errors. Inspect the checked list and notes. Look up a code with search_checks. Use audit_findings for omitted alerts and compare_audits for two returned IDs within the same process. IDs expire after ten reports or restart. Page in batches of at most 50. The server excludes row examples and source text. Preserve these privacy limits. Do not silently substitute a broader CLI audit when access is restricted.
