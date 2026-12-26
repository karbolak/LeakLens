"""Export machine contracts from the same tool discovery interface used by clients."""

import argparse
import asyncio
import json
from pathlib import Path

from leaklens.mcp_server import create_server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tools = asyncio.run(create_server(Path.cwd()).list_tools())
    content = (
        json.dumps(
            {
                t.name: t.model_dump(mode="json", exclude_none=True, by_alias=True)
                for t in tools
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    path = Path("docs/mcp-tools.json")
    if args.check:
        if path.read_text(encoding="utf8") != content:
            raise SystemExit("MCP schemas changed. Run python scripts/export_mcp.py")
    else:
        path.write_text(content, encoding="utf8")


if __name__ == "__main__":
    main()
