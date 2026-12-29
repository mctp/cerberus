import logging
import os
import shutil
from pathlib import Path

import pytest

from cerberus.download import download_dataset, download_reference_genome


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign each test a tier before pytest applies the -m filter."""
    for item in items:
        if isinstance(item, pytest.Function) and "real_data_dir" in item.fixturenames:
            item.add_marker(pytest.mark.real_data)
        elif item.path.parent.name == "integration":
            item.add_marker(pytest.mark.integration)
        elif item.get_closest_marker("integration") is None:
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def cerberus_logger_state():
    """Leave the ``cerberus`` logger as the test found it.

    ``cerberus.setup_logging`` adds a handler and sets ``propagate = False``, which is right
    for a tool but hides every later ``caplog`` assertion in the same process. A test that
    runs a tool's ``main`` therefore used to break tests that ran after it, in file order.
    """
    logger = logging.getLogger("cerberus")
    state = (list(logger.handlers), logger.propagate, logger.level)
    yield
    logger.handlers, logger.propagate, logger.level = state


def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("CERBERUS_PRUNE_DOWNLOADS"):
        base_dir = get_base_dir()
        print(f"\nPruning downloads from {base_dir}...")

        for subdir in ["genome", "dataset"]:
            d = base_dir / subdir
            if d.exists():
                print(f"Removing {d}")
                shutil.rmtree(d)


def get_base_dir():
    return Path(os.environ.get("CERBERUS_DATA_DIR", "tests/data"))


@pytest.fixture(scope="session")
def real_data_dir() -> Path:
    """Gate both cached data and new downloads behind an explicit opt-in."""
    if "RUN_SLOW_TESTS" not in os.environ:
        pytest.skip("Set RUN_SLOW_TESTS=1 to use real data")
    return get_base_dir()


@pytest.fixture(scope="session")
def human_genome(real_data_dir: Path):
    return download_reference_genome(real_data_dir / "genome", genome="hg38")


@pytest.fixture(scope="session")
def mouse_genome(real_data_dir: Path):
    return download_reference_genome(real_data_dir / "genome", genome="mm10")


@pytest.fixture(scope="session")
def mdapca2b_ar_dataset(real_data_dir: Path):
    return download_dataset(real_data_dir / "dataset", name="mdapca2b_ar")


@pytest.fixture
def mock_files(tmp_path):
    """Creates dummy files required for config validation."""
    fasta = tmp_path / "genome.fa"
    fasta.touch()

    exclude = tmp_path / "exclude.bed"
    exclude.touch()

    input_bw = tmp_path / "input.bw"
    input_bw.touch()

    target_bw = tmp_path / "target.bw"
    target_bw.touch()

    return {"fasta": fasta, "exclude": exclude, "input": input_bw, "target": target_bw}
