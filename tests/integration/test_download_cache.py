"""A pytest session must leave the user's download cache intact."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


@pytest.mark.parametrize("prune", [None, "0", "false", "1"])
@pytest.mark.parametrize("mode", ["collect", "pass", "fail"])
def test_session_preserves_downloads(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    prune: str | None,
    mode: str,
):
    cache = pytester.path / "cache"
    files = [cache / name / "existing" for name in ("genome", "dataset")]
    for path in files:
        path.parent.mkdir(parents=True)
        path.write_text("preserve me")
    monkeypatch.setenv("CERBERUS_DATA_DIR", str(cache))
    monkeypatch.delenv("RUN_SLOW_TESTS", raising=False)
    if prune is None:
        monkeypatch.delenv("CERBERUS_PRUNE_DOWNLOADS", raising=False)
    else:
        monkeypatch.setenv("CERBERUS_PRUNE_DOWNLOADS", prune)

    pytester.makeconftest((Path(__file__).parents[1] / "conftest.py").read_text())
    pytester.makepyfile(f"def test_local(): assert {mode != 'fail'}")
    args = ["--collect-only"] if mode == "collect" else []
    result = pytester.runpytest_inprocess(*args)
    assert result.ret == (
        pytest.ExitCode.TESTS_FAILED if mode == "fail" else pytest.ExitCode.OK
    )
    for path in files:
        assert path.read_text() == "preserve me"
