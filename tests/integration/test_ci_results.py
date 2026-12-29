"""Check that CPU CI accepts passing tests and rejects skips."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("skipped", [False, True])
def test_ci_skip_check(tmp_path: Path, skipped: bool):
    check = Path(__file__).parents[2] / ".github/check_test_results.py"
    unit = tmp_path / "unit.xml"
    integration = tmp_path / "integration.xml"
    unit.write_text('<testsuite><testcase name="unit"/></testsuite>')
    outcome = '<skipped message="missing dependency"/>' if skipped else ""
    integration.write_text(
        f'<testsuite><testcase name="example">{outcome}</testcase></testsuite>'
    )

    result = subprocess.run(
        [sys.executable, check, unit, integration], capture_output=True, text=True
    )
    assert result.returncode == (1 if skipped else 0), result.stderr
    if skipped:
        assert "missing dependency" in result.stderr
