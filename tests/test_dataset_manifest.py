"""Tests for drum_generator.dataset.manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from drum_generator.dataset.manifest import (
    DatasetEntry,
    assign_splits,
    build_manifest,
    load_manifest,
    save_manifest,
)
from drum_generator.features import GuitarFeatures


def _make_song(
    processed_root: Path,
    band: str,
    album: str,
    song: str,
    duration: float = 10.0,
    tempo: float = 120.0,
    num_hits: int = 5,
) -> None:
    song_dir = processed_root / band / album / song
    features = GuitarFeatures(
        sample_rate=22050,
        hop_length=512,
        duration=duration,
        mel_spectrogram=np.zeros((4, 10)),
        chroma=np.zeros((12, 10)),
        onset_envelope=np.zeros(10),
        tempo=tempo,
        beat_times=np.array([0.5, 1.0]),
    )
    features.save_npz(song_dir / "guitar.npz")

    transcription_dir = song_dir / "drums"
    transcription_dir.mkdir(parents=True, exist_ok=True)
    hits = [{"piece": "kick", "time": i * 0.5, "velocity": 0.8} for i in range(num_hits)]
    (transcription_dir / "transcription.json").write_text(
        json.dumps({"source_stems": {}, "hits": hits})
    )


def test_build_manifest_finds_valid_song_pairs(tmp_path: Path) -> None:
    _make_song(tmp_path, "BandA", "Album1", "song1", num_hits=7)

    entries = build_manifest(tmp_path)

    assert len(entries) == 1
    entry = entries[0]
    assert entry.band == "BandA"
    assert entry.album == "Album1"
    assert entry.song == "song1"
    assert entry.num_hits == 7
    assert entry.duration == pytest.approx(10.0)
    assert entry.split == "unassigned"


def test_build_manifest_skips_song_without_transcription(tmp_path: Path) -> None:
    song_dir = tmp_path / "BandA" / "Album1" / "song1"
    features = GuitarFeatures(
        sample_rate=22050,
        hop_length=512,
        duration=5.0,
        mel_spectrogram=np.zeros((4, 5)),
        chroma=np.zeros((12, 5)),
        onset_envelope=np.zeros(5),
        tempo=100.0,
        beat_times=np.array([]),
    )
    features.save_npz(song_dir / "guitar.npz")  # no transcription written

    entries = build_manifest(tmp_path)

    assert entries == []


def test_assign_splits_with_few_groups_forces_all_train(tmp_path: Path) -> None:
    _make_song(tmp_path, "BandA", "Album1", "song1")
    _make_song(tmp_path, "BandA", "Album1", "song2")
    entries = build_manifest(tmp_path)

    assign_splits(entries, group_by="album")

    assert all(entry.split == "train" for entry in entries)


def test_assign_splits_is_deterministic_across_runs(tmp_path: Path) -> None:
    for i in range(10):
        _make_song(tmp_path, f"Band{i}", "Album1", "song1")
    entries = build_manifest(tmp_path)

    assign_splits(list(entries), seed=42)
    splits_1 = [e.split for e in entries]
    assign_splits(list(entries), seed=42)
    splits_2 = [e.split for e in entries]

    assert splits_1 == splits_2
    assert set(splits_1) <= {"train", "val", "test"}
    assert "train" in splits_1  # with 10 groups and default fractions, some should train


def test_save_and_load_manifest_round_trip(tmp_path: Path) -> None:
    _make_song(tmp_path, "BandA", "Album1", "song1")
    entries = build_manifest(tmp_path)
    assign_splits(entries, group_by="album")
    manifest_path = tmp_path / "manifest.csv"

    save_manifest(entries, manifest_path)
    loaded = load_manifest(manifest_path)

    assert len(loaded) == 1
    assert loaded[0].band == entries[0].band
    assert loaded[0].split == entries[0].split


def test_assign_splits_rejects_invalid_group_by() -> None:
    with pytest.raises(ValueError):
        assign_splits([DatasetEntry("b", "a", "s", "g", "t", 1.0, 1.0, 1)], group_by="nope")
