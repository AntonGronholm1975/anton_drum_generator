"""Tests for drum_generator.transcription.onset_detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from drum_generator.transcription.onset_detection import OnsetDetector, estimate_velocities


def _write_drum_hits(
    path: Path,
    hit_times: list[float],
    amplitudes: list[float],
    sample_rate: int = 44100,
    duration: float = 4.0,
) -> None:
    """Write a synthetic mono wav with decaying noise bursts at the given times."""
    rng = np.random.default_rng(0)
    y = np.zeros(int(sample_rate * duration), dtype=np.float32)
    burst_len = int(0.08 * sample_rate)
    envelope = np.exp(-np.linspace(0, 15, burst_len))
    for t, amp in zip(hit_times, amplitudes):
        start = int(t * sample_rate)
        burst = rng.standard_normal(burst_len).astype(np.float32) * envelope * amp
        end = min(len(y), start + burst_len)
        y[start:end] += burst[: end - start]
    sf.write(path, y, sample_rate)


def test_estimate_velocities_normalizes_relative_to_loudest_hit() -> None:
    sr = 1000
    y = np.zeros(sr * 2, dtype=np.float64)
    y[100:110] = 0.5  # quieter hit at 0.1s
    y[1000:1010] = 1.0  # loudest hit at 1.0s
    onset_times = np.array([0.1, 1.0])

    velocities = estimate_velocities(y, sr, onset_times, window_ms=20.0)

    assert velocities[1] == pytest.approx(1.0)
    assert velocities[0] == pytest.approx(0.5, abs=0.05)


def test_estimate_velocities_empty_onsets_returns_empty_array() -> None:
    velocities = estimate_velocities(np.zeros(100), 1000, np.array([]))
    assert len(velocities) == 0


def test_onset_detector_finds_synthetic_drum_hits(tmp_path: Path) -> None:
    audio_path = tmp_path / "kick.wav"
    hit_times = [0.5, 1.0, 1.5, 2.5, 3.0]
    amplitudes = [0.9, 0.4, 0.9, 0.9, 0.6]
    _write_drum_hits(audio_path, hit_times, amplitudes)

    detector = OnsetDetector()
    hits = detector.detect(audio_path, piece="kick")

    assert len(hits) == len(hit_times)
    for hit, expected_time in zip(hits, hit_times):
        assert hit.piece == "kick"
        assert hit.time == pytest.approx(expected_time, abs=0.02)
        assert 0.0 <= hit.velocity <= 1.0
    # The loudest hits (0.9 amplitude) should have higher estimated velocity than
    # the quietest one (0.4 amplitude).
    assert hits[0].velocity > hits[1].velocity
