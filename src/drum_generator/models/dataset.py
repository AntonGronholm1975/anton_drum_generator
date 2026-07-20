"""Torch Dataset: pairs guitar features with a frame-aligned drum "piano-roll" target
built from the transcription's hit events.

The target roll is a *soft* target, not a hard 0/1 grid: each hit places a small
Gaussian bump (height = the hit's velocity) centered on its onset frame, which is the
common trick used for training onset-style detectors — it tolerates a frame or two of
onset-detection jitter instead of demanding pixel-perfect frame alignment, and gives a
smoother regression target than a sparse one-hot grid.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from drum_generator.dataset.manifest import DatasetEntry
from drum_generator.features import GuitarFeatures
from drum_generator.transcription import KNOWN_PIECES

DEFAULT_SIGMA_FRAMES = 1.5
DEFAULT_WINDOW_SECONDS = 12.0


def build_target_roll(
    hits: list[dict],
    n_frames: int,
    frame_rate: float,
    pieces: tuple[str, ...] = KNOWN_PIECES,
    sigma_frames: float = DEFAULT_SIGMA_FRAMES,
) -> np.ndarray:
    """Build a (len(pieces), n_frames) soft hit-strength roll from transcription hits."""
    roll = np.zeros((len(pieces), n_frames), dtype=np.float32)
    piece_to_index = {piece: i for i, piece in enumerate(pieces)}
    half_width = max(1, int(round(3 * sigma_frames)))

    for hit in hits:
        piece_index = piece_to_index.get(hit["piece"])
        if piece_index is None:
            continue
        center = int(round(hit["time"] * frame_rate))
        velocity = float(hit["velocity"])
        for offset in range(-half_width, half_width + 1):
            frame = center + offset
            if 0 <= frame < n_frames:
                weight = np.exp(-0.5 * (offset / sigma_frames) ** 2) * velocity
                roll[piece_index, frame] = max(roll[piece_index, frame], weight)

    return roll


def normalize_features(features: GuitarFeatures) -> np.ndarray:
    """Stack + normalize (mel, chroma, onset envelope) into one (C, T) input array."""
    mel_norm = features.mel_spectrogram / 80.0  # log-mel (ref=max) is roughly -80..0 dB
    chroma_norm = features.chroma  # librosa chroma is already normalized per-frame
    onset_max = float(features.onset_envelope.max()) if features.onset_envelope.size else 0.0
    onset_norm = features.onset_envelope / (onset_max + 1e-8)
    return np.concatenate([mel_norm, chroma_norm, onset_norm[None, :]], axis=0).astype(np.float32)


def input_channels_for(features: GuitarFeatures) -> int:
    return features.mel_spectrogram.shape[0] + features.chroma.shape[0] + 1


class DrumDataset(Dataset):
    """Yields fixed-length (input_features, target_roll) windows for training/eval."""

    def __init__(
        self,
        entries: list[DatasetEntry],
        window_frames: int,
        random_crop: bool = True,
        sigma_frames: float = DEFAULT_SIGMA_FRAMES,
        pieces: tuple[str, ...] = KNOWN_PIECES,
    ) -> None:
        if not entries:
            raise ValueError("DrumDataset requires at least one entry")
        self.entries = entries
        self.window_frames = window_frames
        self.random_crop = random_crop
        self.sigma_frames = sigma_frames
        self.pieces = pieces

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.entries[index]
        features = GuitarFeatures.load_npz(entry.guitar_features_path)
        hits = json.loads(Path(entry.transcription_path).read_text())["hits"]

        frame_rate = features.sample_rate / features.hop_length
        x = normalize_features(features)
        target = build_target_roll(
            hits, features.n_frames, frame_rate, pieces=self.pieces, sigma_frames=self.sigma_frames
        )

        x, target = self._fit_to_window(x, target)
        return torch.from_numpy(x), torch.from_numpy(target)

    def _fit_to_window(self, x: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_frames = x.shape[1]
        window = self.window_frames

        if n_frames <= window:
            pad = window - n_frames
            x = np.pad(x, ((0, 0), (0, pad)))
            target = np.pad(target, ((0, 0), (0, pad)))
            return x, target

        if self.random_crop:
            start = np.random.randint(0, n_frames - window + 1)
        else:
            start = 0
        return x[:, start : start + window], target[:, start : start + window]
