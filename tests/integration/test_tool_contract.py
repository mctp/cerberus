"""The tool contract of ``docs/experiment_components.md``: what makes a script in ``tools/``
a step of an experiment.

- every tool exposes ``build_parser()`` and ``main(argv=None)``, and its parser can be built
  and asked for ``--help`` without reading a file;
- the pieces the tools share (``tools/_step_cli.py``, ``tools/_heldout_cli.py``): a parser that
  checks flags against each other, the run directory under one spelling, and a result file
  that is written whole.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import pytest
import yaml

from cerberus.experiment import check_steps

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from tools._heldout_cli import trained_folds  # noqa: E402
from tools._step_cli import StepParser, add_run_dir_argument, write_record  # noqa: E402

# Only the runner, docs generation and the two phase-specific workflows are outside
# the step interface. New model choices belong in the experiment configuration.
_NOT_STEPS = {
    "run_experiment.py",
    "generate_llms_txt.py",
    "train_multitask_differential_bpnet.py",
    "train_chrombpnet_multitask_differential.py",
}
STEP_TOOLS = sorted(
    path for path in TOOLS.glob("[!_]*.py") if path.name not in _NOT_STEPS
)
# The tools that read a trained run take its directory as --run-dir.
RUN_TOOLS = [
    "check_attributions",
    "compare_runs",
    "export_bigwig",
    "export_contrast_metrics",
    "export_metrics",
    "export_predictions",
    "export_tfmodisco_inputs",
    "plot_training_results",
    "run_tpcav",
    "score_edit_panel",
    "score_motif_insertions",
    "score_variants",
]


def test_there_are_step_tools():
    assert len(STEP_TOOLS) >= 15
    assert {f"{name}.py" for name in RUN_TOOLS} <= {path.name for path in STEP_TOOLS}


def test_every_step_tool_exposes_its_parser():
    """``build_parser()`` of every tool builds and prints its help in a fresh interpreter,
    the way the entry checks the steps of a configuration."""
    problems, unchecked = check_steps(
        {path.stem: (path, ["--help"]) for path in STEP_TOOLS}
    )
    assert problems == {}
    assert unchecked == []


@pytest.mark.parametrize("path", STEP_TOOLS, ids=lambda path: path.stem)
def test_every_step_tool_runs_through_main_argv(path: Path):
    """``build_parser()`` takes nothing, ``main`` takes the arguments (default: the command
    line), and running the script calls ``main()``."""
    tree = ast.parse(path.read_text())
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert "build_parser" in functions, f"{path.name} has no build_parser()"
    assert not functions["build_parser"].args.args
    assert "main" in functions, f"{path.name} has no main()"
    main = functions["main"].args
    assert [argument.arg for argument in main.args] == ["argv"]
    assert len(main.defaults) == 1 and ast.literal_eval(main.defaults[0]) is None
    guard = tree.body[-1]
    assert isinstance(guard, ast.If) and "__main__" in ast.unparse(guard.test)
    assert ast.unparse(guard.body[0]) == "main()"


@pytest.mark.parametrize("name", RUN_TOOLS)
def test_a_tool_that_reads_a_run_takes_run_dir(name: str):
    source = (TOOLS / f"{name}.py").read_text()
    assert '"--run-dir"' in source or "add_run_dir_argument(" in source


# ---------------------------------------------------------------- tools/_step_cli.py


def _parser() -> StepParser:
    parser = StepParser(prog="tool")
    add_run_dir_argument(parser, "model_path", "The run directory.")
    parser.add_argument("--mode", choices=["a", "b"], default="a")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--tag", action="append", default=[])

    def check(args: argparse.Namespace, written: frozenset[str]) -> None:
        if args.mode == "b" and "window" in written:
            raise ValueError("--window belongs to --mode a")

    parser.add_check(check)
    return parser


def test_run_dir_is_given_once_either_way(capsys: pytest.CaptureFixture[str]):
    for arguments in (["runs/x"], ["--run-dir", "runs/x"]):
        args = _parser().parse_args(arguments)
        assert args.model_path == args.run_dir == Path("runs/x")
    for arguments in ([], ["runs/x", "--run-dir", "runs/y"]):
        with pytest.raises(SystemExit):
            _parser().parse_args(arguments)
        assert "give the run directory once" in capsys.readouterr().err


def test_run_dir_may_have_a_default(capsys: pytest.CaptureFixture[str]):
    """A tool that also runs without a directory names its default."""

    def parser() -> StepParser:
        built = StepParser(prog="tool")
        add_run_dir_argument(built, "run_dir", "The run.", default=Path("runs/demo"))
        return built

    assert parser().parse_args([]).run_dir == Path("runs/demo")
    assert parser().parse_args(["runs/x"]).run_dir == Path("runs/x")
    assert parser().parse_args(["--run-dir", "runs/y"]).run_dir == Path("runs/y")
    with pytest.raises(SystemExit):
        parser().parse_args(["runs/x", "--run-dir", "runs/y"])
    assert "give the run directory once" in capsys.readouterr().err


def test_a_check_sees_which_flags_were_written(capsys: pytest.CaptureFixture[str]):
    """A flag written with its default value is still written: the check tells the two
    apart, which the parsed values alone cannot."""
    args = _parser().parse_args(["runs/x", "--mode", "b", "--tag", "t", "--tag", "u"])
    assert (args.mode, args.window, args.tag) == ("b", 5, ["t", "u"])
    assert _parser().parse_args(["runs/x", "--window", "5"]).window == 5
    with pytest.raises(SystemExit):
        _parser().parse_args(["runs/x", "--mode", "b", "--window", "5"])
    assert "tool: error: --window belongs to --mode a" in capsys.readouterr().err


def test_write_record_is_whole_and_valid_json(tmp_path: Path):
    path = tmp_path / "evaluate" / "result.json"
    record = {"metrics": {"r": 0.5, "nan": float("nan")}, "rows": [1.0, float("inf")]}
    write_record(path, record)
    assert json.loads(path.read_text()) == {
        "metrics": {"r": 0.5, "nan": None},
        "rows": [1.0, None],
    }
    assert [item.name for item in path.parent.iterdir()] == ["result.json"]


def test_trained_folds_reads_the_run_directory(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="is not a run directory"):
        trained_folds(tmp_path)
    (tmp_path / "ensemble_metadata.yaml").write_text(yaml.safe_dump({"folds": [0, 2]}))
    assert trained_folds(tmp_path) == [0, 2]
    assert trained_folds(tmp_path, 2) == [2]
    with pytest.raises(ValueError, match="--fold 1 is not a trained fold"):
        trained_folds(tmp_path, 1)
