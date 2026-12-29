"""Read named targets and keep the exact peak intervals used by a run."""

import json
import logging
from pathlib import Path
from typing import Any

from _tracks_cli import merge_peaks

logger = logging.getLogger(__name__)


def load_targets_json(path: str | Path) -> tuple[dict[str, Any], list[str]]:
    """Return the data fragment in extractor order, and any per-task peak paths."""
    logger.info("Reading multi-task targets from %s", path)
    with Path(path).open() as handle:
        spec = json.load(handle)
    if not isinstance(spec, dict) or not spec:
        raise ValueError("--targets-json must contain a non-empty object")
    targets: dict[str, str] = {}
    peaks: list[str] = []
    channels = sorted((name.replace(" ", "_"), name) for name in spec)
    for channel, name in channels:
        if channel in targets:
            raise ValueError(f"Duplicate sanitised channel name {channel!r}")
        entry = spec[name]
        if isinstance(entry, str):
            targets[channel] = entry
        elif isinstance(entry, dict) and "bigwig" in entry:
            targets[channel] = entry["bigwig"]
            if "peaks" in entry:
                peaks.append(entry["peaks"])
        else:
            raise ValueError(
                f"Expected a BigWig string or an object with a 'bigwig' key for {name!r}"
            )
    if len(targets) < 2:
        raise ValueError("Multi-task training requires at least two targets")
    return {"targets": targets}, peaks


def prepare_peaks(peaks: str | None, paths: list[str], directory: Path) -> Path:
    """Use the shared regions as given, or prepare one consensus for all folds."""
    if peaks:
        return Path(peaks)
    return merge_peaks(
        [Path(path) for path in paths], directory.resolve(), out_name=None
    )


def prepare_targets(
    spec: str | Path, peaks: str | None, directory: Path
) -> tuple[dict[str, Any], str]:
    """An explicit BED overrides the optional peak files in the target specification."""
    data, paths = load_targets_json(spec)
    if not peaks and not paths:
        raise ValueError(
            "No peaks provided: use --peaks or include 'peaks' in --targets-json"
        )
    return data, str(prepare_peaks(peaks, paths, directory))
