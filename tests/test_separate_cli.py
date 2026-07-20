"""Tests for drum_generator.cli.separate (audio discovery + CLI wiring).

These tests avoid invoking the actual Demucs model (slow, downloads weights) and
instead cover the pure-Python helper logic. See tests/test_separation_integration.py
for a slower, opt-in end-to-end test that actually runs Demucs.
"""

from __future__ import annotations

from pathlib import Path

from drum_generator.cli.separate import discover_audio_files, track_output_dir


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


def test_discover_audio_files_includes_wma(tmp_path: Path) -> None:
    # Windows Media Audio files (e.g. from older recording sessions) are decoded fine by
    # demucs' ffmpeg-based AudioFile loader, so they should be discovered like any other
    # supported format rather than silently skipped.
    (tmp_path / "song1.wma").write_bytes(b"fake")

    found = discover_audio_files(tmp_path)

    assert found == [tmp_path / "song1.wma"]


def test_discover_audio_files_empty_directory(tmp_path: Path) -> None:
    assert discover_audio_files(tmp_path) == []


def test_track_output_dir_preserves_band_album_structure(tmp_path: Path) -> None:
    input_root = tmp_path / "raw"
    audio_path = input_root / "Skamflack" / "Hata sverige och svenskarna" / "song1.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"fake")
    output_dir = tmp_path / "out"

    result = track_output_dir(audio_path, input_root, output_dir)

    assert result == output_dir / "Skamflack" / "Hata sverige och svenskarna" / "song1"


def test_track_output_dir_single_file_input_uses_stem_only(tmp_path: Path) -> None:
    audio_path = tmp_path / "song1.wav"
    audio_path.write_bytes(b"fake")
    output_dir = tmp_path / "out"

    result = track_output_dir(audio_path, audio_path, output_dir)

    assert result == output_dir / "song1"
