"""Prepare named multi-task tracks and a persistent sampling BED for a training run."""

import logging
from collections.abc import Sequence
from pathlib import Path

from _multitask_inputs import prepare_targets
from _step_cli import StepParser

from cerberus.experiment import dump_experiment

logger = logging.getLogger(__name__)


def build_parser() -> StepParser:
    parser = StepParser(description=__doc__)
    parser.add_argument("--targets-json", type=Path, required=True)
    parser.add_argument(
        "--peaks",
        help="Use this shared BED unchanged. Otherwise merge per-task peaks into a consensus.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="YAML fragment for run.handoff."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output = args.output
    data, peaks = prepare_targets(args.targets_json, args.peaks, output.parent)
    targets = data["targets"]
    fragment = {
        "data_config": {
            **data,
            "targets": {
                name: str(Path(path).resolve()) for name, path in targets.items()
            },
        },
        "sampler_config": {
            "sampler_args": {"intervals_path": str(Path(peaks).resolve())}
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dump_experiment(fragment))
    logger.info(
        "Wrote %d tasks and shared regions %s to %s", len(targets), peaks, output
    )


if __name__ == "__main__":
    main()
