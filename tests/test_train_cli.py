"""Tests for drum_generator.cli.train (argument wiring only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.train import add_arguments
from drum_generator.models import DEFAULT_WINDOW_SECONDS


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["manifest.csv", "model.pt"])

    assert args.manifest_path == Path("manifest.csv")
    assert args.checkpoint_path == Path("model.pt")
    assert args.epochs == 20
    assert args.batch_size == 4
    assert args.window_seconds == DEFAULT_WINDOW_SECONDS
    assert args.learning_rate == 1e-3
    assert args.device is None
    assert args.seed == 42


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        [
            "manifest.csv",
            "model.pt",
            "--epochs",
            "5",
            "--batch-size",
            "8",
            "--window-seconds",
            "6.0",
            "--lr",
            "0.01",
            "--device",
            "cpu",
            "--seed",
            "1",
        ]
    )

    assert args.epochs == 5
    assert args.batch_size == 8
    assert args.window_seconds == 6.0
    assert args.learning_rate == 0.01
    assert args.device == "cpu"
    assert args.seed == 1
