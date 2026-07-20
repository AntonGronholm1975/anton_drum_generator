"""CLI subcommand: `drumgen build-dataset` — scan processed features/transcriptions
into a dataset manifest CSV with train/val/test split assignment.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from drum_generator.dataset import (
    DEFAULT_TEST_FRACTION,
    DEFAULT_VAL_FRACTION,
    assign_splits,
    build_manifest,
    save_manifest,
)

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "processed_root",
        type=Path,
        help="Root directory to scan for <band>/<album>/<song>/guitar.npz + "
        "drums/transcription.json pairs (e.g. data/processed).",
    )
    parser.add_argument(
        "manifest_path",
        type=Path,
        help="Path to write the dataset manifest CSV to.",
    )
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument(
        "--group-by",
        choices=["song", "album", "band"],
        default="song",
        help="Group songs by this key before splitting, so an entire group lands in "
        "one split together (default: song, i.e. no grouping beyond the song itself).",
    )
    parser.add_argument("--seed", type=int, default=42)


def run(args: argparse.Namespace) -> None:
    entries = build_manifest(args.processed_root)
    if not entries:
        raise SystemExit(
            f"No (guitar.npz, drums/transcription.json) pairs found under {args.processed_root}"
        )

    assign_splits(
        entries,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        group_by=args.group_by,
        seed=args.seed,
    )
    save_manifest(entries, args.manifest_path)

    counts = Counter(entry.split for entry in entries)
    print(f"Wrote {len(entries)} entries to {args.manifest_path}")
    for split in ("train", "val", "test"):
        print(f"  {split}: {counts.get(split, 0)}")


__all__ = ["add_arguments", "run"]
