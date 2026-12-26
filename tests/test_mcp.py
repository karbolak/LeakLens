"""Exercise discovery, JSON schemas and tool calls through the SDK's stdio client."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_stdio(tmp_path):
    project = tmp_path / "work"
    project.mkdir()
    a = "id,subject,visit,x,label\n01,private-name,2025-01-03,1,1\n02,B,2025-01-01,2,0\n"
    b = "id,subject,visit,x,label\n03,private-name,2025-01-02,1,0\n04,C,2025-01-05,4,1\n"
    for name, content in [
        ("a.csv", a),
        ("b.csv", b),
        ("c.csv", b.replace("private-name", "D")),
        (".hidden.csv", a),
        ("bad.csv", 'secret\n"private-name'),
        (
            "train.py",
            "train_test_split(x,y)\nopen('pwned','w')\nz=PCA().fit_transform(x)\ncross_validate(m,z,y)\n",
        ),
        ("fake.txt", a),
    ]:
        (project / name).write_text(content)
    outside = tmp_path / "other.csv"
    outside.write_text(a)
    (project / "link.csv").symlink_to(outside)
    (project / "escape").symlink_to(tmp_path, target_is_directory=True)

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-I", "-m", "leaklens.mcp_server", "--root", str(project)],
            cwd=str(tmp_path),
            env={
                k: os.environ[k] for k in ("LD_LIBRARY_PATH", "PATH") if k in os.environ
            },
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert set(tools) == {
                "audit_split",
                "audit_plan",
                "search_checks",
                "scan_source",
                "audit_findings",
                "compare_audits",
            }
            docs = json.loads(Path("docs/mcp-tools.json").read_text())
            for t in tools.values():
                assert set(docs[t.name]["inputSchema"]["properties"]) == set(
                    t.inputSchema["properties"]
                )
                assert set(docs[t.name]["outputSchema"]["properties"]) == set(
                    t.outputSchema["properties"]
                )
                assert t.annotations.readOnlyHint and not t.annotations.openWorldHint
                Draft202012Validator.check_schema(t.inputSchema)
                Draft202012Validator.check_schema(t.outputSchema)

            async def call(name, error=False, **args):
                response = await session.call_tool(name, args)
                assert "private-name" not in response.model_dump_json()
                assert str(tmp_path) not in response.model_dump_json()
                assert response.isError == error, response
                if not error:
                    data = response.structuredContent
                    Draft202012Validator(tools[name].outputSchema).validate(data)
                    return data

            for path in [
                "../other.csv",
                str(outside),
                "link.csv",
                "escape/other.csv",
                "bad.csv",
                ".hidden.csv",
                "fake.txt",
                "missing.csv",
            ]:
                await call("audit_plan", True, path=path)
            plan = await call("audit_plan", path="a.csv")
            assert plan["roles"]["group"] == "subject"
            assert (await call("search_checks", query="group_overlap"))["items"][0][
                "code"
            ] == "group_overlap"
            assert (await call("search_checks", query="hard_auc"))["items"][0][
                "category"
            ] == "Source"
            scan = await call("scan_source", path=".")
            assert scan["findings"][0]["code"] == "unseeded_split"
            assert scan["findings"][1]["related"] == {"line": 4, "cell": None}
            assert (await call("search_checks", query="pre_cv_fit"))["items"][0][
                "sources"
            ]
            await call("scan_source", True, path="escape")
            config = dict(
                train="a.csv",
                target="label",
                group=["subject"],
                timestamp="visit",
                sample_id="id",
            )
            first = await call("audit_split", test="b.csv", **config)
            assert first["failed"] and first["counts"]["critical"] == 2
            assert "positions" not in json.dumps(first)
            assert first["rows"] == {"train": 2, "test": 2}
            assert "group_overlap" in first["checked"]
            assert first["findings"][0]["description"]
            assert first["fail_on"] == "critical"
            pages = [
                await call(
                    "audit_findings", audit_id=first["audit_id"], limit=1, offset=i
                )
                for i in [0, 1]
            ]
            assert pages[0]["items"] != pages[1]["items"]
            assert pages[0]["total"] == sum(first["counts"].values())
            details = await call(
                "audit_findings", audit_id=first["audit_id"], code="group_overlap"
            )
            assert details["total"] == 1 and details["items"][0]["count"] == 1
            second = await call("audit_split", test="c.csv", **config)
            delta = await call(
                "compare_audits", before=first["audit_id"], after=second["audit_id"]
            )
            assert any(
                row["code"] == "group_overlap" and row["change"] == "resolved"
                for row in delta["items"]
            )
            await call("audit_findings", True, audit_id="unknown")
            await call(
                "audit_split", True, train="a.csv", test="b.csv", target="missing"
            )

    asyncio.run(run())
    assert not (tmp_path / "pwned").exists()


def test_small_budget(tmp_path):
    from leaklens.mcp_server import Workspace

    p = tmp_path / "big.csv"
    p.write_text("a\n1\n2\n")
    with pytest.raises(ValueError):
        Workspace(tmp_path, max_bytes=3).table("big.csv")


def test_report_eviction(tmp_path):
    from leaklens import Report
    from leaklens.mcp_server import Workspace

    workspace = Workspace(tmp_path)
    first = workspace.remember(Report(1, 1, ["x"]))
    for _ in range(10):
        workspace.remember(Report(1, 1, ["x"]))
    with pytest.raises(ValueError):
        workspace.report(first)


def test_id_strings(tmp_path):
    from leaklens.mcp_server import Workspace

    (tmp_path / "a.csv").write_text("subject,x\n001,1\n1,2\n")
    assert Workspace(tmp_path).table("a.csv", ["subject"]).subject.tolist() == [
        "001",
        "1",
    ]


def test_reject_ambiguous_headers(tmp_path):
    from leaklens.mcp_server import Workspace

    (tmp_path / "a.csv").write_text("x,x\n1,2\n")
    with pytest.raises(ValueError):
        Workspace(tmp_path).table("a.csv")


def test_source_budget(tmp_path):
    from leaklens.scanner import scan

    for i in range(3):
        (tmp_path / f"{i}.py").write_text("x=12345")
    with pytest.raises(ValueError, match="budget"):
        scan(tmp_path, max_files=2)
    with pytest.raises(ValueError, match="budget"):
        scan(tmp_path, max_bytes=12)


def test_exported_schemas():
    schema = json.loads(Path("docs/mcp-tools.json").read_text())
    assert len(schema) == 6
    for value in schema.values():
        for key in ("inputSchema", "outputSchema"):
            Draft202012Validator.check_schema(value[key])
