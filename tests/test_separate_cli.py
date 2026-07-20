"""Tests for drum_generator.cli.separate (audio discovery + CLI wiring).

These tests avoid invoking the actual Demucs model (slow, downloads weights) and
instead cover the pure-Python helper logic. See tests/test_separation_integration.py
for a slower, opt-in end-to-end test that actually runs Demucs.
"""

from __future__ import annotations

from pathlib import Path

from drum_generator.cli.separate import discover_audio_files


def test_discover_audio_files_single_file(tmp_path: Path) -> None:
    audio_file = tmp_path / "song.wav"
    audio_file.write_bytes(b"fake wav data")

    assert discover_audio_files(audio_file) == [audio_file]


def test_discover_audio_files_directory_filters_by_extension(tmp_path: Path) -> None:
    (tmp_path / "song1.wav").write_bytes(b"fake")
    (tmp_path / "song2.flac").write_bytes(b"fake")
    (tmp_path / "notes.txt").write_bytes(b"not audio")
    sub = tmp_path / "session_a"
    sub.mkdir()
    (sub / "song3.mp3").write_bytes(b"fake")

    found = discover_audio_files(tmp_path)

    assert found == sorted([tmp_path / "song1.wav", tmp_path / "song2.flac", sub / "song3.mp3"])


def test_discover_audio_files_empty_directory(tmp_path: Path) -> None:
    assert discover_audio_files(tmp_path) == []
