"""Tests for drum_generator.cli.pipeline (argument wiring only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.pipeline import add_arguments


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["data/raw", "data/interim", "data/processed", "manifest.csv"])

    assert args.raw_root == Path("data/raw")
    assert args.interim_root == Path("data/interim")
    assert args.processed_root == Path("data/processed")
    assert args.manifest_path == Path("manifest.csv")
    assert args.device is None
    assert args.midi is False
    assert args.overwrite is False
    assert args.group_by == "album"
    assert args.seed == 42


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        [
            "data/raw",
            "data/interim",
            "data/processed",
            "manifest.csv",
            "--device",
            "cpu",
            "--midi",
            "--overwrite",
            "--group-by",
            "song",
            "--seed",
            "7",
        ]
    )

    assert args.device == "cpu"
    assert args.midi is True
    assert args.overwrite is True
    assert args.group_by == "song"
    assert args.seed == 7
