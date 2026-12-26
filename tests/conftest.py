"""Opt-in catalog coverage for full-suite runs. Preserve normal focused pytest usage."""

import re
from pathlib import Path

import pytest

from leaklens import Report


def pytest_addoption(parser):
    parser.addoption(
        "--catalog",
        action="store_true",
        help="Require a positive fixture for each documented finding",
    )


@pytest.fixture(scope="session", autouse=True)
def coverage(request):
    if not request.config.getoption("--catalog"):
        yield
        return
    emitted = set()
    original = Report.check

    def observe(report, *args, **kwargs):
        before = len(report.findings)
        original(report, *args, **kwargs)
        emitted.update(f.code for f in report.findings[before:])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Report, "check", observe)
        yield
    doc = (Path(__file__).parents[1] / "CHECKS.md").read_text(encoding="utf8")
    codes = re.findall(r"`([a-z_]+)`", doc)
    assert len(codes) == len(set(codes))
    assert set(codes) == emitted
    print(f"Observed all {len(emitted)} documented findings")
