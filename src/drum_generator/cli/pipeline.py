"""CLI subcommand: `drumgen pipeline` -- run every raw recording under a directory
through the full pipeline (separate -> split-drums -> transcribe + extract-features
-> build-dataset) in one command.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.dataset import DEFAULT_TEST_FRACTION, DEFAULT_VAL_FRACTION
from drum_generator.pipeline import run_full_pipeline

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("raw_root", type=Path, help="Root directory of raw recordings (e.g. data/raw).")
    parser.add_argument(
        "interim_root", type=Path, help="Root directory to write intermediate stems into (e.g. data/interim)."
    )
    parser.add_argument(
        "processed_root",
        type=Path,
        help="Root directory to write extracted features + transcriptions into (e.g. data/processed).",
    )
    parser.add_argument("manifest_path", type=Path, help="Path to write the dataset manifest CSV to.")
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu).")
    parser.add_argument("--midi", action="store_true", help="Also render a MIDI preview per transcription.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute every stage even if outputs already exist."
    )
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument(
        "--group-by",
        choices=["song", "album", "band"],
        default="album",
        help="Group songs by this key before splitting (default: album).",
    )
    parser.add_argument("--seed", type=int, default=42)


def run(args: argparse.Namespace) -> None:
    summary = run_full_pipeline(
        args.raw_root,
        args.interim_root,
        args.processed_root,
        args.manifest_path,
        device=args.device,
        midi=args.midi,
        overwrite=args.overwrite,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        group_by=args.group_by,
        seed=args.seed,
    )

    print(f"Processed {len(summary.results)} track(s): {len(summary.succeeded)} ok, {len(summary.failed)} failed")
    for result in summary.failed:
        print(f"  FAILED [{result.stage}] {result.raw_path}: {result.error}")


__all__ = ["add_arguments", "run"]
