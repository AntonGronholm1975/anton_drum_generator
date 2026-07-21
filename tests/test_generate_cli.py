"""Tests for drum_generator.cli.generate (argument wiring only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.generate import add_arguments
from drum_generator.models import DEFAULT_MIN_GAP_SECONDS, DEFAULT_THRESHOLD


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["guitar.npz", "model.pt", "generated.json"])

    assert args.guitar_features_path == Path("guitar.npz")
    assert args.checkpoint_path == Path("model.pt")
    assert args.output_path == Path("generated.json")
    assert args.threshold == DEFAULT_THRESHOLD
    assert args.piece_threshold == []
    assert args.min_gap_seconds == DEFAULT_MIN_GAP_SECONDS
    assert args.device is None
    assert args.midi is False


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        [
            "guitar.npz",
            "model.pt",
            "generated.json",
            "--threshold",
            "0.6",
            "--piece-threshold",
            "cymbals=0.15",
            "--piece-threshold",
            "toms=0.2",
            "--min-gap-seconds",
            "0.1",
            "--device",
            "cpu",
            "--midi",
        ]
    )

    assert args.threshold == 0.6
    assert args.piece_threshold == ["cymbals=0.15", "toms=0.2"]
    assert args.min_gap_seconds == 0.1
    assert args.device == "cpu"
    assert args.midi is True


def test_parse_piece_thresholds_returns_scalar_when_no_overrides() -> None:
    from drum_generator.cli.generate import _parse_piece_thresholds

    assert _parse_piece_thresholds([], default_threshold=0.4) == 0.4


def test_parse_piece_thresholds_returns_dict_when_overrides_given() -> None:
    from drum_generator.cli.generate import _parse_piece_thresholds

    result = _parse_piece_thresholds(["cymbals=0.15", "toms=0.2"], default_threshold=0.4)
    assert result == {"cymbals": 0.15, "toms": 0.2}
