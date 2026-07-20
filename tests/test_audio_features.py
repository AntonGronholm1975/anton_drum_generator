"""Tests for drum_generator.features.audio_features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from drum_generator.features.audio_features import GuitarFeatureExtractor, GuitarFeatures


def _write_tone_wav(path: Path, seconds: float = 3.0, sample_rate: int = 22050) -> None:
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    # A couple of harmonically related tones + light noise, vaguely guitar-chord-like.
    y = 0.3 * np.sin(2 * np.pi * 220.0 * t) + 0.2 * np.sin(2 * np.pi * 330.0 * t)
    y = y.astype(np.float32)
    sf.write(path, y, sample_rate)


def test_extract_returns_frame_aligned_features(tmp_path: Path) -> None:
    audio_path = tmp_path / "guitar.wav"
    _write_tone_wav(audio_path)

    extractor = GuitarFeatureExtractor(sample_rate=22050, hop_length=512, n_mels=64, n_chroma=12)
    features = extractor.extract(audio_path)

    assert features.mel_spectrogram.shape[0] == 64
    assert features.chroma.shape[0] == 12
    n_frames = features.n_frames
    assert features.mel_spectrogram.shape[1] == n_frames
    assert features.chroma.shape[1] == n_frames
    assert features.onset_envelope.shape[0] == n_frames
    assert features.duration == pytest.approx(3.0, abs=0.1)
    assert features.tempo > 0
    assert len(features.frame_times()) == n_frames


def test_npz_round_trip(tmp_path: Path) -> None:
    audio_path = tmp_path / "guitar.wav"
    _write_tone_wav(audio_path)
    extractor = GuitarFeatureExtractor()
    features = extractor.extract(audio_path)

    npz_path = tmp_path / "out" / "features.npz"
    features.save_npz(npz_path)
    loaded = GuitarFeatures.load_npz(npz_path)

    assert loaded.sample_rate == features.sample_rate
    assert loaded.hop_length == features.hop_length
    assert loaded.duration == pytest.approx(features.duration)
    assert loaded.tempo == pytest.approx(features.tempo)
    np.testing.assert_allclose(loaded.mel_spectrogram, features.mel_spectrogram)
    np.testing.assert_allclose(loaded.chroma, features.chroma)
    np.testing.assert_allclose(loaded.onset_envelope, features.onset_envelope)
    np.testing.assert_allclose(loaded.beat_times, features.beat_times)
