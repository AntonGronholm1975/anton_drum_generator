"""Tests for drum_generator.cli.extract_features (pure-Python wiring, no real model)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.extract_features import add_arguments
from drum_generator.features import DEFAULT_HOP_LENGTH, DEFAULT_N_CHROMA, DEFAULT_N_MELS, DEFAULT_SAMPLE_RATE


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["guitar.wav", "out_dir"])

    assert args.input == Path("guitar.wav")
    assert args.output_dir == Path("out_dir")
    assert args.sample_rate == DEFAULT_SAMPLE_RATE
    assert args.hop_length == DEFAULT_HOP_LENGTH
    assert args.n_mels == DEFAULT_N_MELS
    assert args.n_chroma == DEFAULT_N_CHROMA
    assert args.overwrite is False


def test_add_arguments_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        [
            "guitar.wav",
            "out_dir",
            "--sample-rate",
            "44100",
            "--hop-length",
            "256",
            "--n-mels",
            "80",
            "--n-chroma",
            "24",
            "--overwrite",
        ]
    )

    assert args.sample_rate == 44100
    assert args.hop_length == 256
    assert args.n_mels == 80
    assert args.n_chroma == 24
    assert args.overwrite is True
