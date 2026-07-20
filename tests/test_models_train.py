"""Tests for drum_generator.models.train (train_model / load_model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drum_generator.dataset.manifest import DatasetEntry, save_manifest
from drum_generator.models.train import load_model, train_model
from tests.test_models_dataset import _make_features


def _write_song(processed_root: Path, band: str, album: str, song: str, n_frames: int, split: str) -> DatasetEntry:
    song_dir = processed_root / band / album / song
    features = _make_features(n_frames=n_frames)
    guitar_path = song_dir / "guitar.npz"
    features.save_npz(guitar_path)

    transcription_dir = song_dir / "drums"
    transcription_dir.mkdir(parents=True, exist_ok=True)
    hits = [{"piece": "kick", "time": i * 0.5, "velocity": 0.7} for i in range(3)]
    (transcription_dir / "transcription.json").write_text(json.dumps({"source_stems": {}, "hits": hits}))

    return DatasetEntry(
        band=band,
        album=album,
        song=song,
        guitar_features_path=str(guitar_path),
        transcription_path=str(transcription_path_for(transcription_dir)),
        duration=features.duration,
        tempo=features.tempo,
        num_hits=len(hits),
        split=split,
    )


def transcription_path_for(transcription_dir: Path) -> Path:
    return transcription_dir / "transcription.json"


def test_train_model_smoke_test_train_only(tmp_path: Path) -> None:
    entry = _write_song(tmp_path, "BandA", "Album1", "song1", n_frames=100, split="train")
    manifest_path = tmp_path / "manifest.csv"
    save_manifest([entry], manifest_path)

    checkpoint_path = tmp_path / "model.pt"
    history = train_model(
        manifest_path,
        checkpoint_path,
        epochs=2,
        batch_size=1,
        window_seconds=0.5,
        device="cpu",
    )

    assert len(history.epochs) == 2
    assert all(e.val_loss is None for e in history.epochs)
    assert checkpoint_path.exists()

    model = load_model(checkpoint_path, device="cpu")
    assert model is not None


def test_train_model_with_val_split_tracks_val_loss(tmp_path: Path) -> None:
    train_entry = _write_song(tmp_path, "BandA", "Album1", "song1", n_frames=100, split="train")
    val_entry = _write_song(tmp_path, "BandB", "Album1", "song2", n_frames=100, split="val")
    manifest_path = tmp_path / "manifest.csv"
    save_manifest([train_entry, val_entry], manifest_path)

    checkpoint_path = tmp_path / "model.pt"
    history = train_model(
        manifest_path,
        checkpoint_path,
        epochs=1,
        batch_size=1,
        window_seconds=0.5,
        device="cpu",
    )

    assert history.epochs[0].val_loss is not None


def test_train_model_raises_if_no_train_split(tmp_path: Path) -> None:
    val_entry = _write_song(tmp_path, "BandA", "Album1", "song1", n_frames=100, split="val")
    manifest_path = tmp_path / "manifest.csv"
    save_manifest([val_entry], manifest_path)

    with pytest.raises(ValueError):
        train_model(manifest_path, tmp_path / "model.pt", epochs=1, device="cpu")
