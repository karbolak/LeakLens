# Contributing

Use Python 3.11 or later. Install the development dependencies with `python -m pip install -e ".[dev]"`.

Run `ruff check .`, `ruff format --check .`, `python scripts/build_docs.py --check`, `python scripts/export_mcp.py --check`, `python benchmarks/evaluate.py --check` and `python -m pytest -q --catalog`.

Keep examples synthetic. Do not add private datasets, reports or credentials. Update `leaklens/registry.json` and `CHECKS.md` together when changing a data finding. Regenerate the check browser with `python scripts/build_docs.py`.