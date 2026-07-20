"""Tests for drum_generator.resynth.render."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from drum_generator.resynth.render import render_to_file, render_transcription
from drum_generator.resynth.sample_library import DrumSample, DrumSampleLibrary
from drum_generator.transcription import DrumHit, DrumTranscription


def _make_library(sample_rate: int = 8000, channels: int = 1) -> DrumSampleLibrary:
    clip = np.ones((channels, int(0.05 * sample_rate)), dtype=np.float32) * 0.5
    return DrumSampleLibrary(
        sample_rate=sample_rate,
        samples={
            "kick": [DrumSample(piece="kick", velocity=0.5, audio=clip, sample_rate=sample_rate)],
            "snare": [DrumSample(piece="snare", velocity=0.8, audio=clip, sample_rate=sample_rate)],
        },
    )


def test_render_transcription_places_samples_at_hit_times() -> None:
    library = _make_library()
    transcription = DrumTranscription(
        hits=[
            DrumHit(piece="kick", time=0.1, velocity=0.5),
            DrumHit(piece="snare", time=0.3, velocity=0.8),
        ],
        source_stems={},
    )

    audio, sr = render_transcription(transcription, library, duration_seconds=1.0)

    assert sr == 8000
    assert audio.shape[1] == 8000
    start = int(round(0.1 * sr))
    assert np.abs(audio[:, start]).max() > 0


def test_render_transcription_skips_hits_with_no_matching_sample() -> None:
    library = _make_library()
    transcription = DrumTranscription(
        hits=[DrumHit(piece="cymbals", time=0.1, velocity=0.5)],  # not in library
        source_stems={},
    )

    audio, sr = render_transcription(transcription, library, duration_seconds=1.0)

    assert not np.any(audio)


def test_render_transcription_default_duration_covers_last_hit_plus_tail() -> None:
    library = _make_library()
    transcription = DrumTranscription(
        hits=[DrumHit(piece="kick", time=2.0, velocity=0.5)], source_stems={}
    )

    audio, sr = render_transcription(transcription, library, tail_seconds=0.5)

    assert audio.shape[1] == int(round(2.5 * sr))


def test_render_transcription_clips_gain_to_avoid_extreme_scaling() -> None:
    library = _make_library()
    # A hit with a much higher velocity than the sample's reference velocity should
    # still be clamped, not blown up arbitrarily.
    transcription = DrumTranscription(
        hits=[DrumHit(piece="kick", time=0.0, velocity=100.0)], source_stems={}
    )

    audio, sr = render_transcription(transcription, library, duration_seconds=1.0)

    assert np.abs(audio).max() <= 1.0 + 1e-6


def test_render_to_file_writes_a_valid_wav(tmp_path: Path) -> None:
    library = _make_library()
    transcription = DrumTranscription(
        hits=[DrumHit(piece="kick", time=0.1, velocity=0.5)], source_stems={}
    )
    output_path = tmp_path / "out.wav"

    render_to_file(transcription, library, output_path, duration_seconds=0.5)

    assert output_path.exists()
    audio, sr = sf.read(output_path)
    assert sr == 8000
    assert len(audio) == int(round(0.5 * sr))
