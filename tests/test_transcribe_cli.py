"""Tests for drum_generator.cli.transcribe (directory discovery + CLI wiring)."""

from __future__ import annotations

import argparse
from pathlib import Path

from drum_generator.cli.transcribe import add_arguments, discover_stem_dirs


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake")


def test_discover_stem_dirs_single_song_dir(tmp_path: Path) -> None:
    _touch(tmp_path / "kick.wav")
    _touch(tmp_path / "snare.wav")

    assert discover_stem_dirs(tmp_path) == [tmp_path]


def test_discover_stem_dirs_recurses_into_nested_song_dirs(tmp_path: Path) -> None:
    song1 = tmp_path / "BandA" / "Album1" / "song1" / "drums"
    song2 = tmp_path / "BandA" / "Album2" / "song2" / "drums"
    _touch(song1 / "kick.wav")
    _touch(song2 / "cymbals.wav")
    _touch(tmp_path / "BandA" / "Album1" / "song1" / "guitar.wav")  # not a stem dir

    found = discover_stem_dirs(tmp_path)

    assert sorted(found) == sorted([song1, song2])


def test_discover_stem_dirs_no_matches_returns_empty(tmp_path: Path) -> None:
    _touch(tmp_path / "guitar.wav")
    _touch(tmp_path / "notes.txt")

    assert discover_stem_dirs(tmp_path) == []


def test_add_arguments_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["stems_dir", "out_dir"])

    assert args.input == Path("stems_dir")
    assert args.output_dir == Path("out_dir")
    assert args.midi is False
    assert args.overwrite is False


def test_add_arguments_midi_and_overwrite_flags() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser)

    args = parser.parse_args(["stems_dir", "out_dir", "--midi", "--overwrite"])

    assert args.midi is True
    assert args.overwrite is True
