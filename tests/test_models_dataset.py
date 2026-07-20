"""Tests for drum_generator.models.dataset (target roll construction + DrumDataset)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from drum_generator.dataset.manifest import DatasetEntry
from drum_generator.features import GuitarFeatures
from drum_generator.models.dataset import (
    DrumDataset,
    build_target_roll,
    input_channels_for,
    normalize_features,
)


def test_build_target_roll_places_gaussian_bump_at_onset() -> None:
    hits = [{"piece": "kick", "time": 1.0, "velocity": 0.8}]
    frame_rate = 10.0  # 1.0s -> frame 10
    roll = build_target_roll(hits, n_frames=20, frame_rate=frame_rate, pieces=("kick", "snare"))

    assert roll.shape == (2, 20)
    assert roll[0, 10] == pytest.approx(0.8)
    assert roll[1].max() == 0.0  # snare untouched
    assert roll[0, 9] < roll[0, 10]  # bump decays away from center
    assert roll[0, 11] < roll[0, 10]


def test_build_target_roll_ignores_unknown_pieces() -> None:
    hits = [{"piece": "cowbell", "time": 0.5, "velocity": 1.0}]
    roll = build_target_roll(hits, n_frames=10, frame_rate=10.0, pieces=("kick", "snare"))
    assert roll.sum() == 0.0


def _make_features(n_mels: int = 8, n_chroma: int = 12, n_frames: int = 50) -> GuitarFeatures:
    return GuitarFeatures(
        sample_rate=22050,
        hop_length=512,
        duration=n_frames * 512 / 22050,
        mel_spectrogram=np.random.uniform(-80, 0, size=(n_mels, n_frames)).astype(np.float32),
        chroma=np.random.uniform(0, 1, size=(n_chroma, n_frames)).astype(np.float32),
        onset_envelope=np.random.uniform(0, 5, size=n_frames).astype(np.float32),
        tempo=120.0,
        beat_times=np.array([0.5, 1.0]),
    )


def test_normalize_features_shape_and_range() -> None:
    features = _make_features()
    x = normalize_features(features)

    assert x.shape == (8 + 12 + 1, 50)
    assert x.min() >= -1.5  # mel/80 roughly in [-1, 0]
    assert input_channels_for(features) == x.shape[0]


def _write_entry(tmp_path: Path, n_frames: int, hits: list[dict]) -> DatasetEntry:
    features = _make_features(n_frames=n_frames)
    guitar_path = tmp_path / "guitar.npz"
    features.save_npz(guitar_path)

    transcription_path = tmp_path / "drums" / "transcription.json"
    transcription_path.parent.mkdir(parents=True, exist_ok=True)
    transcription_path.write_text(json.dumps({"source_stems": {}, "hits": hits}))

    return DatasetEntry(
        band="BandA",
        album="Album1",
        song="song1",
        guitar_features_path=str(guitar_path),
        transcription_path=str(transcription_path),
        duration=features.duration,
        tempo=features.tempo,
        num_hits=len(hits),
        split="train",
    )


def test_drum_dataset_pads_short_songs_to_window(tmp_path: Path) -> None:
    entry = _write_entry(tmp_path, n_frames=30, hits=[{"piece": "kick", "time": 0.1, "velocity": 1.0}])
    dataset = DrumDataset([entry], window_frames=50, random_crop=False)

    x, target = dataset[0]

    assert isinstance(x, torch.Tensor)
    assert x.shape[1] == 50  # padded from 30 to 50
    assert target.shape[1] == 50


def test_drum_dataset_crops_long_songs_to_window(tmp_path: Path) -> None:
    entry = _write_entry(tmp_path, n_frames=200, hits=[])
    dataset = DrumDataset([entry], window_frames=50, random_crop=False)

    x, target = dataset[0]

    assert x.shape[1] == 50
    assert target.shape[1] == 50


def test_drum_dataset_requires_at_least_one_entry() -> None:
    with pytest.raises(ValueError):
        DrumDataset([], window_frames=10)
