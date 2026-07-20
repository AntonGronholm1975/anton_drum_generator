"""Renders a symbolic drum pattern (`DrumTranscription`) to audio, by placing a real
one-shot sample (from a `DrumSampleLibrary`) at each hit's time and velocity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from drum_generator.resynth.sample_library import DrumSampleLibrary
from drum_generator.transcription import DrumTranscription

DEFAULT_TAIL_SECONDS = 1.0
# Gain scaling (predicted/generated velocity vs. the picked sample's own reference
# velocity) is clamped to this range so a big velocity mismatch can't blow up the
# level or invert/silence the sample.
MIN_GAIN = 0.25
MAX_GAIN = 2.0


def render_transcription(
    transcription: DrumTranscription,
    library: DrumSampleLibrary,
    duration_seconds: float | None = None,
    tail_seconds: float = DEFAULT_TAIL_SECONDS,
) -> tuple[np.ndarray, int]:
    """Render `transcription` to audio using `library`'s real one-shot samples.

    Returns:
        `(audio, sample_rate)` where `audio` has shape `(channels, n_samples)`.
    """
    sample_rate = library.sample_rate

    if duration_seconds is None:
        last_hit_time = max((hit.time for hit in transcription.hits), default=0.0)
        duration_seconds = last_hit_time + tail_seconds
    n_samples = max(1, int(round(duration_seconds * sample_rate)))

    channels = 1
    for piece_samples in library.samples.values():
        if piece_samples:
            channels = piece_samples[0].audio.shape[0]
            break

    output = np.zeros((channels, n_samples), dtype=np.float32)

    for hit in transcription.hits:
        sample = library.pick(hit.piece, hit.velocity)
        if sample is None:
            continue

        gain = hit.velocity / max(sample.velocity, 1e-6)
        gain = float(np.clip(gain, MIN_GAIN, MAX_GAIN))

        clip = sample.audio
        if clip.shape[0] != channels:
            clip = np.broadcast_to(clip.mean(axis=0, keepdims=True), (channels, clip.shape[1]))

        start = int(round(hit.time * sample_rate))
        end = min(start + clip.shape[1], n_samples)
        if start >= n_samples:
            continue
        output[:, start:end] += clip[:, : end - start] * gain

    peak = float(np.abs(output).max()) if output.size else 0.0
    if peak > 1.0:
        output = output / peak

    return output, sample_rate


def render_to_file(
    transcription: DrumTranscription,
    library: DrumSampleLibrary,
    output_path: Path,
    duration_seconds: float | None = None,
    tail_seconds: float = DEFAULT_TAIL_SECONDS,
) -> Path:
    audio, sample_rate = render_transcription(
        transcription, library, duration_seconds=duration_seconds, tail_seconds=tail_seconds
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio.T, sample_rate)
    return output_path


__all__ = ["render_transcription", "render_to_file", "DEFAULT_TAIL_SECONDS"]
