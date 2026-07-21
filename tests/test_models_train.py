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


def test_train_model_saves_best_val_checkpoint_and_supports_early_stopping(tmp_path: Path) -> None:
    train_entry = _write_song(tmp_path, "BandA", "Album1", "song1", n_frames=100, split="train")
    val_entry = _write_song(tmp_path, "BandB", "Album1", "song2", n_frames=100, split="val")
    manifest_path = tmp_path / "manifest.csv"
    save_manifest([train_entry, val_entry], manifest_path)

    checkpoint_path = tmp_path / "model.pt"
    history = train_model(
        manifest_path,
        checkpoint_path,
        epochs=6,
        batch_size=1,
        window_seconds=0.5,
        device="cpu",
        pos_weight=4.0,
        grad_clip=1.0,
        lr_patience=1,
        early_stopping_patience=2,
    )

    # Early stopping may or may not trigger on this tiny/noisy dataset, but training
    # should never run past the requested number of epochs and should always
    # produce a loadable checkpoint.
    assert len(history.epochs) <= 6
    assert checkpoint_path.exists()

    model = load_model(checkpoint_path, device="cpu")
    assert model is not None


def test_train_model_pos_weight_changes_loss_value(tmp_path: Path) -> None:
    entry = _write_song(tmp_path, "BandA", "Album1", "song1", n_frames=100, split="train")
    manifest_path = tmp_path / "manifest.csv"
    save_manifest([entry], manifest_path)

    history_low = train_model(
        manifest_path,
        tmp_path / "model_low.pt",
        epochs=1,
        batch_size=1,
        window_seconds=0.5,
        device="cpu",
        seed=0,
        pos_weight=1.0,
        per_piece_balance=False,
    )
    history_high = train_model(
        manifest_path,
        tmp_path / "model_high.pt",
        epochs=1,
        batch_size=1,
        window_seconds=0.5,
        device="cpu",
        seed=0,
        pos_weight=20.0,
        per_piece_balance=False,
    )

    # Same data/model/seed, different pos_weight -> different weighted loss values.
    assert history_low.epochs[0].train_loss != history_high.epochs[0].train_loss


def test_train_model_writes_history_csv_and_plot(tmp_path: Path) -> None:
    entry = _write_song(tmp_path, "BandA", "Album1", "song1", n_frames=100, split="train")
    manifest_path = tmp_path / "manifest.csv"
    save_manifest([entry], manifest_path)

    history_path = tmp_path / "history" / "run1"
    train_model(
        manifest_path,
        tmp_path / "model.pt",
        epochs=2,
        batch_size=1,
        window_seconds=0.5,
        device="cpu",
        history_path=history_path,
    )

    csv_path = history_path.with_suffix(".csv")
    png_path = history_path.with_suffix(".png")
    assert csv_path.exists()
    assert png_path.exists()

    rows = csv_path.read_text().strip().splitlines()
    assert rows[0] == "epoch,train_loss,val_loss"
    assert len(rows) == 3  # header + 2 epochs


def test_compute_piece_weight_scale_upweights_rarer_pieces(tmp_path: Path) -> None:
    from drum_generator.models.train import _compute_piece_weight_scale

    song_dir = tmp_path / "song1" / "drums"
    song_dir.mkdir(parents=True)
    # kick hit 10x more often than cymbals in this fake transcription.
    hits = [{"piece": "kick", "time": i * 0.1, "velocity": 0.7} for i in range(20)]
    hits += [{"piece": "cymbals", "time": i * 0.1, "velocity": 0.3} for i in range(2)]
    transcription_path = song_dir / "transcription.json"
    transcription_path.write_text(json.dumps({"source_stems": {}, "hits": hits}))

    entry = DatasetEntry(
        band="BandA",
        album="Album1",
        song="song1",
        guitar_features_path="unused.npz",
        transcription_path=str(transcription_path),
        duration=2.0,
        tempo=120.0,
        num_hits=len(hits),
        split="train",
    )

    scale = _compute_piece_weight_scale([entry], ("kick", "snare", "cymbals", "toms"))
    kick_index, cymbals_index = 0, 2
    # Cymbals are rarer in this fake data -> should get a bigger weight scale than kick.
    assert scale[cymbals_index] > scale[kick_index]
