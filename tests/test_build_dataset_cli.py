"""Tests for drum_generator.cli.build_dataset (argument wiring only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.build_dataset import add_arguments


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["data/processed", "manifest.csv"])

    assert args.processed_root == Path("data/processed")
    assert args.manifest_path == Path("manifest.csv")
    assert args.val_fraction == 0.15
    assert args.test_fraction == 0.15
    assert args.group_by == "song"
    assert args.seed == 42


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        [
            "data/processed",
            "manifest.csv",
            "--val-fraction",
            "0.2",
            "--test-fraction",
            "0.1",
            "--group-by",
            "album",
            "--seed",
            "7",
        ]
    )

    assert args.val_fraction == 0.2
    assert args.test_fraction == 0.1
    assert args.group_by == "album"
    assert args.seed == 7
