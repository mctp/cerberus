"""Isolation of the download cache and CLI logging across pytest cases."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


@pytest.fixture
def session_tests(pytester: pytest.Pytester) -> pytest.Pytester:
    pytester.makeconftest((Path(__file__).parents[1] / "conftest.py").read_text())
    return pytester


@pytest.mark.parametrize("prune", [None, "0", "false", "1"])
@pytest.mark.parametrize("mode", ["collect", "pass", "fail"])
def test_session_preserves_downloads(
    session_tests: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    prune: str | None,
    mode: str,
):
    cache = session_tests.path / "cache"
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

    session_tests.makepyfile(f"def test_local(): assert {mode != 'fail'}")
    args = ["--collect-only"] if mode == "collect" else []
    result = session_tests.runpytest_inprocess(*args)
    assert result.ret == (
        pytest.ExitCode.TESTS_FAILED if mode == "fail" else pytest.ExitCode.OK
    )
    for path in files:
        assert path.read_text() == "preserve me"


def test_logging_from_module_fixture_does_not_hide_later_warnings(
    session_tests: pytest.Pytester,
):
    session_tests.makepyfile(
        test_capture="""
        import logging
        import pytest
        from cerberus import setup_logging

        @pytest.fixture(scope="module")
        def training_run():
            setup_logging()

        def test_train(training_run):
            assert not logging.getLogger("cerberus").propagate

        def test_capture(caplog):
            logging.getLogger("cerberus.scoring").warning("out of bounds")
            assert "out of bounds" in caplog.messages
        """
    )
    result = session_tests.runpytest_inprocess(
        "test_capture.py::test_train", "test_capture.py::test_capture"
    )
    result.assert_outcomes(passed=2)
