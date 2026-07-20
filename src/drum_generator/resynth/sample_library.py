"""Builds a per-session "sample library" of real one-shot drum-hit audio, extracted
from a session's isolated drum-piece stems using its transcription's hit events.

This is the "sound" half of the style/sound split: a library built from one
recording session captures that session's real kick/snare/cymbals/toms *timbre*,
independent of *which* pattern (real or CNN-generated) gets rendered with it later
(see `drum_generator.resynth.render`).

Hits for each piece are bucketed into a handful of velocity layers (soft/medium/
loud/...) so the rendered result has some dynamic variation instead of triggering
the exact same sample at every velocity -- a common technique in drum samplers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from drum_generator.transcription import DrumTranscription, KNOWN_PIECES

DEFAULT_N_VELOCITY_LAYERS = 3
DEFAULT_SAMPLE_SECONDS = 0.35
# Fraction of the sample's tail to fade out, avoiding a click if it's cut off mid-decay.
FADE_OUT_FRACTION = 0.15


@dataclass
class DrumSample:
    """One real one-shot audio clip for a drum piece, at a reference velocity."""

    piece: str
    velocity: float  # the source hit's velocity (0-1), used to pick + scale playback
    audio: np.ndarray  # shape (n_samples,) or (channels, n_samples)
    sample_rate: int


@dataclass
class DrumSampleLibrary:
    """A bank of `DrumSample`s per drum piece, extracted from one recording session."""

    sample_rate: int
    samples: dict[str, list[DrumSample]]

    def pick(self, piece: str, velocity: float) -> DrumSample | None:
        """Return the sample for `piece` whose reference velocity is closest to `velocity`."""
        candidates = self.samples.get(piece)
        if not candidates:
            return None
        return min(candidates, key=lambda s: abs(s.velocity - velocity))

    def save(self, output_dir: Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata: dict[str, list[dict]] = {}
        for piece, piece_samples in self.samples.items():
            metadata[piece] = []
            for index, sample in enumerate(piece_samples):
                filename = f"{piece}_{index:02d}.wav"
                sf.write(output_dir / filename, sample.audio.T, sample.sample_rate)
                metadata[piece].append({"file": filename, "velocity": sample.velocity})
        (output_dir / "library.json").write_text(
            json.dumps({"sample_rate": self.sample_rate, "pieces": metadata}, indent=2)
        )

    @classmethod
    def load(cls, input_dir: Path) -> DrumSampleLibrary:
        input_dir = Path(input_dir)
        data = json.loads((input_dir / "library.json").read_text())
        samples: dict[str, list[DrumSample]] = {}
        for piece, entries in data["pieces"].items():
            piece_samples = []
            for entry in entries:
                audio, sr = sf.read(input_dir / entry["file"], always_2d=False)
                audio = np.asarray(audio).T  # soundfile: (n_samples, channels) -> (channels, n)
                piece_samples.append(
                    DrumSample(
                        piece=piece, velocity=entry["velocity"], audio=audio, sample_rate=sr
                    )
                )
            samples[piece] = piece_samples
        return cls(sample_rate=data["sample_rate"], samples=samples)


def _velocity_bin_centers(n_layers: int) -> list[float]:
    # Evenly spaced bin centers across (0, 1], e.g. n_layers=3 -> [1/6, 1/2, 5/6].
    return [(i + 0.5) / n_layers for i in range(n_layers)]


def build_sample_library(
    stem_paths: dict[str, Path],
    transcription: DrumTranscription,
    n_velocity_layers: int = DEFAULT_N_VELOCITY_LAYERS,
    sample_seconds: float = DEFAULT_SAMPLE_SECONDS,
    pieces: tuple[str, ...] = KNOWN_PIECES,
) -> DrumSampleLibrary:
    """Extract a velocity-layered sample library from one session's drum sub-stems.

    Args:
        stem_paths: `{piece: path}` for that session's isolated drum-piece stems
            (e.g. the output of `drum_generator.separation.DrumSubstemSeparator`).
        transcription: that same session's `DrumTranscription` (hit times + velocities
            used to know *where* in the stem each real hit is).
        n_velocity_layers: number of velocity buckets per piece (e.g. soft/medium/loud).
        sample_seconds: length of each extracted one-shot clip, capped to not run into
            the next hit of the same piece (whichever is shorter).
    """
    hits_by_piece: dict[str, list] = {piece: [] for piece in pieces}
    for hit in transcription.hits:
        if hit.piece in hits_by_piece:
            hits_by_piece[hit.piece].append(hit)
    for piece_hits in hits_by_piece.values():
        piece_hits.sort(key=lambda hit: hit.time)

    bin_centers = _velocity_bin_centers(n_velocity_layers)

    sample_rate: int | None = None
    samples: dict[str, list[DrumSample]] = {}

    for piece, path in stem_paths.items():
        if piece not in hits_by_piece or not hits_by_piece[piece]:
            continue

        audio, sr = sf.read(Path(path), always_2d=False)
        audio = np.asarray(audio).T  # (n_samples,) or (n_samples, ch) -> (ch, n_samples) / (n,)
        if audio.ndim == 1:
            audio = audio[None, :]
        sample_rate = sample_rate or sr

        piece_hits = hits_by_piece[piece]
        piece_samples = []
        for center in bin_centers:
            best_hit = min(piece_hits, key=lambda hit: abs(hit.velocity - center))
            clip = _extract_clip(audio, sr, best_hit, piece_hits, sample_seconds)
            piece_samples.append(
                DrumSample(piece=piece, velocity=best_hit.velocity, audio=clip, sample_rate=sr)
            )
        samples[piece] = piece_samples

    return DrumSampleLibrary(sample_rate=sample_rate or 44100, samples=samples)


def _extract_clip(
    audio: np.ndarray, sr: int, hit, piece_hits: list, sample_seconds: float
) -> np.ndarray:
    start = int(round(hit.time * sr))
    max_end = start + int(round(sample_seconds * sr))

    next_hits = [h for h in piece_hits if h.time > hit.time]
    if next_hits:
        gap_end = int(round(next_hits[0].time * sr))
        max_end = min(max_end, gap_end)

    end = min(max_end, audio.shape[1])
    start = max(0, min(start, end))
    clip = audio[:, start:end].copy()

    fade_len = int(round(clip.shape[1] * FADE_OUT_FRACTION))
    if fade_len > 1:
        fade = np.linspace(1.0, 0.0, fade_len, dtype=clip.dtype)
        clip[:, -fade_len:] *= fade

    return clip


__all__ = [
    "DrumSample",
    "DrumSampleLibrary",
    "build_sample_library",
    "DEFAULT_N_VELOCITY_LAYERS",
    "DEFAULT_SAMPLE_SECONDS",
]
