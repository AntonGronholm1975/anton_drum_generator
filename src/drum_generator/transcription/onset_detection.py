"""Onset detection for a single, already-isolated drum-piece stem.

We rely on the fact that upstream stages have already split the mixed drum kit into
per-piece stems (kick/snare/cymbals/toms — see `drum_generator.separation`), so this
module does *not* need a full multi-class ADT model. Onset detection on an isolated
percussive stem is a much easier, well-studied problem: madmom's pretrained CNN onset
detector (bundled with the package, no extra download needed) gives strong results
out of the box.

Hit velocity (how hard the piece was struck) is estimated separately from onset
*confidence*: we look at the peak absolute sample amplitude in a short window right
after each detected onset. This is normalized to [0, 1] relative to the loudest hit
of that piece in the given recording — i.e. velocities are relative *within a stem*,
not calibrated to an absolute loudness scale across songs/sessions. Revisit if/when
cross-song dynamics calibration becomes important.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from madmom.features.onsets import CNNOnsetProcessor, OnsetPeakPickingProcessor

DEFAULT_FPS = 100
DEFAULT_VELOCITY_WINDOW_MS = 30.0


@dataclass
class DrumHit:
    """A single detected drum hit."""

    piece: str
    time: float  # seconds, from the start of the stem's audio
    velocity: float  # normalized 0.0 (softest) - 1.0 (loudest), relative to this stem


def estimate_velocities(
    y: np.ndarray,
    sr: int,
    onset_times: np.ndarray,
    window_ms: float = DEFAULT_VELOCITY_WINDOW_MS,
) -> np.ndarray:
    """Estimate a relative velocity (0-1) for each onset from local peak amplitude."""
    if len(onset_times) == 0:
        return np.array([], dtype=np.float64)

    window_samples = max(1, int(sr * window_ms / 1000))
    peaks = np.empty(len(onset_times), dtype=np.float64)
    for i, t in enumerate(onset_times):
        start = max(0, int(t * sr))
        end = min(len(y), start + window_samples)
        segment = y[start:end]
        peaks[i] = float(np.max(np.abs(segment))) if segment.size else 0.0

    max_peak = peaks.max() if peaks.size and peaks.max() > 0 else 1.0
    return np.clip(peaks / max_peak, 0.0, 1.0)


class OnsetDetector:
    """Wraps madmom's pretrained CNN onset activation + peak-picking pipeline."""

    def __init__(self, fps: int = DEFAULT_FPS, velocity_window_ms: float = DEFAULT_VELOCITY_WINDOW_MS):
        self.fps = fps
        self.velocity_window_ms = velocity_window_ms
        self._activation_processor = CNNOnsetProcessor()
        self._peak_picker = OnsetPeakPickingProcessor(fps=fps)

    def detect(self, audio_path: Path, piece: str) -> list[DrumHit]:
        """Detect onsets + estimate velocity for one isolated drum-piece stem."""
        audio_path = Path(audio_path)
        activations = self._activation_processor(str(audio_path))
        onset_times = self._peak_picker(activations)

        y, sr = librosa.load(str(audio_path), sr=None, mono=True)
        velocities = estimate_velocities(y, sr, onset_times, self.velocity_window_ms)

        return [
            DrumHit(piece=piece, time=float(t), velocity=float(v))
            for t, v in zip(onset_times, velocities)
        ]
