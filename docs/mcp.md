# Use LeakLens from an MCP client

The optional bridge gives an assistant six read-only tools over standard input and output. It runs locally with the [official Python SDK](https://github.com/modelcontextprotocol/python-sdk). It has no HTTP listener. The client can forward tool results to a model, so choose the working directory and client accordingly.

## One-time setup

From a trusted checkout, install in a virtual environment using Python 3.11 or later.

```sh
python -m pip install -e '.[mcp]'
python -I -m leaklens.mcp_server --help
```

On NixOS enter `nix develop`, use `uv pip install -e '.[mcp]'` in an existing virtual environment, then launch the client from that shell or pass its library path to the Python process. The CLI and Python data audits still work without the MCP extra.

## Connect

For a client supporting a JSON mcpServers configuration, replace both absolute paths below. The Python interpreter belongs to the LeakLens virtual environment. The root is a dedicated directory containing approved source files and validation tables. For a first run point it at this checkout's examples directory. Clients with other config formats use the same executable and arguments.

```json
{
  "mcpServers": {
    "leaklens": {
      "command": "/absolute/path/to/LeakLens/.venv/bin/python",
      "args": ["-I", "-m", "leaklens.mcp_server", "--root", "/absolute/path/to/LeakLens/examples"]
    }
  }
}
```

The client starts the process. Running the command directly will wait for protocol messages. Keep stdout reserved for MCP. Once connected, try this prompt with the sample files.

> Use LeakLens to check train.csv and test.csv for forecasting labels at visit time for new subjects. Look up the checks involved. Give me the two most serious problems, their consequences, and a repair that preserves both requirements. Keep identifiers and rows local.

## Expected workflow

| Tool | Example arguments | What to inspect |
|---|---|---|
| audit_plan | `{"path":"train.csv"}` | Candidate roles and missing evidence. These suggestions never configure an audit automatically. |
| scan_source | `{"path":"."}` | File count, findings, skipped files and cells. No project code runs. |
| audit_split | `{"train":"train.csv","test":"test.csv","target":"label","group":["subject"],"timestamp":"visit"}` | Save audit_id. Expect one shared entity row and one late training row. A failed gate is a valid result. |
| search_checks | `{"query":"group_overlap"}` | Requirements, explanation, repair and research links where available. |
| audit_findings | `{"audit_id":"ID","code":"time_overlap"}` | Count, scope, column, severity and action. Replace ID with the actual response value. |
| compare_audits | `{"before":"ID1","after":"ID2"}` | Run again on corrected data first. Separate resolved findings from lost coverage. |

Use [the generated schemas](mcp-tools.json) for exact arguments and response fields. Paginated tools accept a zero-based offset and limit from 1 to 50. For scans, findings and skipped entries paginate independently with the same offset. A split summary contains up to 12 priority findings, row counts, checked codes and the gate threshold. Counts omit zero-valued severities. Only the ten most recent reports are retained in process memory. Restarting clears all IDs. Full records, source text and row positions are excluded from tool responses. Metadata including field names, relative filenames and aggregate counts can still be sensitive.

## Scope and troubleshooting

* Use a trusted, stable directory. Directory checks are a guard against accidental access outside the selected tree. They do not isolate a malicious process modifying files concurrently. Keep secrets and sealed holdouts outside this directory. The server rejects absolute paths, parent traversal, hidden paths and symlinks under the selected root.
* Provide UTF-8 CSVs with headers. Each file is limited to 16 MiB, 100,000 rows, 256 columns and two million cells. Header names must be distinct and at most 200 characters. Group and sample ID fields are read as strings during audits to preserve leading zeros. Pandas default missing-value parsing still applies. Use the DataFrame API for custom parsing.
* Each source request accepts up to 500 Python or notebook files totaling 32 MiB. Individual inputs over 5,000,000 bytes are marked skipped. Narrow the subtree if a budget is exceeded.
* Supported presets are standard, quick, strict, medical and timeseries. Use the CLI or Python API for policy files, calibrated similarity, model fitting, image checks, or persistent HTML and JSON reports. The MCP server never changes project files.
* If the client cannot initialize, run the help command with the configured interpreter, verify the root exists, and check stderr. For unknown audit IDs, repeat both audits in one session. Input errors omit raw parser details. Validate problematic files locally.
