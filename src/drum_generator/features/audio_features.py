"""Guitar / backing-track feature extraction: audio -> the training *input* features
that condition the drum generation model (paired with the transcription *label* from
`drum_generator.transcription`).

Extracts, on a shared frame grid (same hop length, so all features line up
frame-for-frame):
    - a log-mel spectrogram (timbre / general spectral content)
    - a chroma (constant-Q) representation (harmonic/pitch content — chords, riffs)
    - an onset strength envelope (rhythmic emphasis)
    - a tempo estimate + beat times (for aligning to a bar/beat grid later)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 512
DEFAULT_N_MELS = 128
DEFAULT_N_CHROMA = 12


@dataclass
class GuitarFeatures:
    """Frame-aligned conditioning features extracted from one backing-track stem."""

    sample_rate: int
    hop_length: int
    duration: float  # seconds
    mel_spectrogram: np.ndarray  # (n_mels, n_frames), log-scaled (dB, ref=max)
    chroma: np.ndarray  # (n_chroma, n_frames)
    onset_envelope: np.ndarray  # (n_frames,)
    tempo: float  # estimated BPM
    beat_times: np.ndarray  # (n_beats,) seconds

    @property
    def n_frames(self) -> int:
        return self.mel_spectrogram.shape[1]

    def frame_times(self) -> np.ndarray:
        """Timestamp (seconds) of the center of each feature frame."""
        return librosa.frames_to_time(
            np.arange(self.n_frames), sr=self.sample_rate, hop_length=self.hop_length
        )

    def save_npz(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sample_rate=self.sample_rate,
            hop_length=self.hop_length,
            duration=self.duration,
            mel_spectrogram=self.mel_spectrogram,
            chroma=self.chroma,
            onset_envelope=self.onset_envelope,
            tempo=self.tempo,
            beat_times=self.beat_times,
        )

    @classmethod
    def load_npz(cls, path: Path) -> GuitarFeatures:
        with np.load(Path(path)) as data:
            return cls(
                sample_rate=int(data["sample_rate"]),
                hop_length=int(data["hop_length"]),
                duration=float(data["duration"]),
                mel_spectrogram=data["mel_spectrogram"],
                chroma=data["chroma"],
                onset_envelope=data["onset_envelope"],
                tempo=float(data["tempo"]),
                beat_times=data["beat_times"],
            )


class GuitarFeatureExtractor:
    """Extracts `GuitarFeatures` from a backing-track (typically guitar) stem."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        hop_length: int = DEFAULT_HOP_LENGTH,
        n_mels: int = DEFAULT_N_MELS,
        n_chroma: int = DEFAULT_N_CHROMA,
    ) -> None:
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_chroma = n_chroma

    def extract(self, audio_path: Path) -> GuitarFeatures:
        audio_path = Path(audio_path)
        y, sr = librosa.load(str(audio_path), sr=self.sample_rate, mono=True)

        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, hop_length=self.hop_length, n_mels=self.n_mels
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=self.hop_length)

        onset_envelope = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)

        tempo, beat_frames = librosa.beat.beat_track(
            y=y, sr=sr, hop_length=self.hop_length, onset_envelope=onset_envelope
        )
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=self.hop_length)

        # These librosa calls share the same hop_length so frame counts normally match
        # exactly; trim defensively to the shortest one in case of an edge-case mismatch
        # (e.g. very short or oddly-sized inputs) so downstream code can safely stack them.
        n_frames = min(mel_db.shape[1], chroma.shape[1], onset_envelope.shape[0])
        mel_db = mel_db[:, :n_frames]
        chroma = chroma[:, :n_frames]
        onset_envelope = onset_envelope[:n_frames]

        return GuitarFeatures(
            sample_rate=sr,
            hop_length=self.hop_length,
            duration=len(y) / sr,
            mel_spectrogram=mel_db,
            chroma=chroma,
            onset_envelope=onset_envelope,
            tempo=float(np.atleast_1d(tempo)[0]),
            beat_times=beat_times,
        )
