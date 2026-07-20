"""Tests for drum_generator.cli.build_sample_library (argument wiring only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.build_sample_library import add_arguments
from drum_generator.resynth import DEFAULT_N_VELOCITY_LAYERS, DEFAULT_SAMPLE_SECONDS


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["stems_dir", "transcription.json", "library_dir"])

    assert args.stems_dir == Path("stems_dir")
    assert args.transcription_path == Path("transcription.json")
    assert args.output_dir == Path("library_dir")
    assert args.velocity_layers == DEFAULT_N_VELOCITY_LAYERS
    assert args.sample_seconds == DEFAULT_SAMPLE_SECONDS


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        [
            "stems_dir",
            "transcription.json",
            "library_dir",
            "--velocity-layers",
            "5",
            "--sample-seconds",
            "0.5",
        ]
    )

    assert args.velocity_layers == 5
    assert args.sample_seconds == 0.5
