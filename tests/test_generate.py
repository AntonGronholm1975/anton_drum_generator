"""Tests for drum_generator.models.generate."""

from __future__ import annotations

import numpy as np

from drum_generator.features import GuitarFeatures
from drum_generator.models.cnn import DrumCNN
from drum_generator.models.generate import generate_transcription


def _make_features(n_frames: int = 50) -> GuitarFeatures:
    return GuitarFeatures(
        sample_rate=22050,
        hop_length=512,
        duration=n_frames * 512 / 22050,
        mel_spectrogram=np.random.randn(8, n_frames).astype(np.float32),
        chroma=np.random.rand(12, n_frames).astype(np.float32),
        onset_envelope=np.random.rand(n_frames).astype(np.float32),
        tempo=120.0,
        beat_times=np.array([0.5, 1.0]),
    )


def test_generate_transcription_returns_hits_within_song_duration() -> None:
    features = _make_features(n_frames=100)
    in_channels = features.mel_spectrogram.shape[0] + features.chroma.shape[0] + 1
    model = DrumCNN(in_channels=in_channels, n_pieces=4, channels=8, num_blocks=2)
    pieces = ("kick", "snare", "cymbals", "toms")

    transcription = generate_transcription(model, features, pieces=pieces, threshold=0.0, device="cpu")

    frame_rate = features.sample_rate / features.hop_length
    max_time = features.n_frames / frame_rate
    for hit in transcription.hits:
        assert hit.piece in pieces
        assert 0.0 <= hit.time <= max_time
        assert 0.0 <= hit.velocity <= 1.0


def test_generate_transcription_higher_threshold_yields_fewer_or_equal_hits() -> None:
    features = _make_features(n_frames=100)
    in_channels = features.mel_spectrogram.shape[0] + features.chroma.shape[0] + 1
    model = DrumCNN(in_channels=in_channels, n_pieces=4, channels=8, num_blocks=2)
    pieces = ("kick", "snare", "cymbals", "toms")

    low_threshold = generate_transcription(model, features, pieces=pieces, threshold=0.0, device="cpu")
    high_threshold = generate_transcription(model, features, pieces=pieces, threshold=0.99, device="cpu")

    assert len(high_threshold.hits) <= len(low_threshold.hits)


def test_generate_transcription_hits_are_sorted_by_time() -> None:
    features = _make_features(n_frames=100)
    in_channels = features.mel_spectrogram.shape[0] + features.chroma.shape[0] + 1
    model = DrumCNN(in_channels=in_channels, n_pieces=4, channels=8, num_blocks=2)
    pieces = ("kick", "snare", "cymbals", "toms")

    transcription = generate_transcription(model, features, pieces=pieces, threshold=0.0, device="cpu")

    times = [hit.time for hit in transcription.hits]
    assert times == sorted(times)


def test_generate_transcription_accepts_per_piece_threshold_dict() -> None:
    features = _make_features(n_frames=100)
    in_channels = features.mel_spectrogram.shape[0] + features.chroma.shape[0] + 1
    model = DrumCNN(in_channels=in_channels, n_pieces=4, channels=8, num_blocks=2)
    pieces = ("kick", "snare", "cymbals", "toms")

    # Effectively disable every piece except cymbals (threshold=1.01 > max possible
    # sigmoid output) to confirm only cymbals hits come through.
    per_piece_threshold = {"kick": 1.01, "snare": 1.01, "cymbals": 0.0, "toms": 1.01}
    transcription = generate_transcription(
        model, features, pieces=pieces, threshold=per_piece_threshold, device="cpu"
    )

    assert all(hit.piece == "cymbals" for hit in transcription.hits)
