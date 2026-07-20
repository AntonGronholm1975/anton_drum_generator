"""Tests for drum_generator.cli.split_drums (pure-Python wiring, no real model)."""

from __future__ import annotations

from pathlib import Path

from drum_generator.cli.split_drums import add_arguments, run  # noqa: F401 (import smoke test)


def test_add_arguments_registers_expected_options() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["drums.wav", "out_dir"])
    assert args.input == Path("drums.wav")
    assert args.output_dir == Path("out_dir")
    assert args.stems is None
    assert args.overwrite is False


def test_add_arguments_accepts_stems_and_overwrite() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(
        ["drums.wav", "out_dir", "--stems", "kick", "snare", "--overwrite"]
    )
    assert args.stems == ["kick", "snare"]
    assert args.overwrite is True
