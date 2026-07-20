"""Tests for drum_generator.cli.render (argument wiring only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.render import add_arguments


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["transcription.json", "library_dir", "output.wav"])

    assert args.transcription_path == Path("transcription.json")
    assert args.sample_library_dir == Path("library_dir")
    assert args.output_path == Path("output.wav")
    assert args.duration is None


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        ["transcription.json", "library_dir", "output.wav", "--duration", "12.5"]
    )

    assert args.duration == 12.5
