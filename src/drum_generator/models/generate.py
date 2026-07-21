"""Inference: run a trained `DrumCNN` on a guitar track's features to generate a new
symbolic drum pattern (a `DrumTranscription`), in the same representation the model
was trained on -- this is the "given a new guitar track, generate a drum part in
Anton's style" step described in the project plan, sitting between training
(`drum_generator.models.train`) and audio resynthesis (`drum_generator.resynth`).

The model outputs a continuous per-piece "hit strength" roll in `[0, 1]` per frame
(see `drum_generator.models.dataset.build_target_roll` for how it was trained); this
module turns that back into discrete hit events via simple peak-picking.
"""

from __future__ import annotations

import torch
from scipy.signal import find_peaks

from drum_generator.features import GuitarFeatures
from drum_generator.models.cnn import DrumCNN
from drum_generator.models.dataset import normalize_features
from drum_generator.transcription import DrumHit, DrumTranscription

DEFAULT_THRESHOLD = 0.4
DEFAULT_MIN_GAP_SECONDS = 0.05


def generate_transcription(
    model: DrumCNN,
    features: GuitarFeatures,
    pieces: tuple[str, ...],
    threshold: float | dict[str, float] = DEFAULT_THRESHOLD,
    min_gap_seconds: float = DEFAULT_MIN_GAP_SECONDS,
    device: str | None = None,
) -> DrumTranscription:
    """Run `model` on `features` and peak-pick the output roll into discrete hits.

    Args:
        model: a `DrumCNN` loaded via `drum_generator.models.train.load_model[_with_metadata]`.
        features: guitar/backing-track conditioning features for the whole song (any
            length -- the model is fully convolutional, so no fixed-size windowing is
            needed at inference time).
        pieces: drum piece names for each of the model's output channels, in order
            (from the checkpoint's saved metadata -- see `load_model_with_metadata`).
        threshold: minimum predicted hit-strength (0-1) to be considered a hit. Either
            a single float used for every piece, or a ``{piece: threshold}`` dict for
            per-piece thresholds -- useful because different pieces' predicted
            hit-strength ranges aren't directly comparable (e.g. cymbals/hi-hats tend
            to have a much more compressed output range than kick/snare -- see
            docs/model.md's known-limitations note -- so a single global threshold
            tuned for kick/snare can end up filtering out almost all cymbal hits).
            Pieces not present in the dict fall back to `DEFAULT_THRESHOLD`.
        min_gap_seconds: minimum separation between two consecutive detected hits of
            the *same* piece (avoids multiple detections on one wide peak).
        device: torch device to run inference on (default: model's current device).

    Returns:
        A `DrumTranscription` with hit velocity set to the model's predicted
        hit-strength at that peak (already in `[0, 1]`, matching how transcriptions
        of real recordings represent velocity).
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    frame_rate = features.sample_rate / features.hop_length
    x = normalize_features(features)
    x_tensor = torch.from_numpy(x[None]).to(device)

    model.eval()
    with torch.no_grad():
        prediction = model(x_tensor)[0].cpu().numpy()  # (n_pieces, n_frames)

    min_gap_frames = max(1, int(round(min_gap_seconds * frame_rate)))

    hits: list[DrumHit] = []
    for piece_index, piece in enumerate(pieces):
        piece_threshold = threshold.get(piece, DEFAULT_THRESHOLD) if isinstance(threshold, dict) else threshold
        roll = prediction[piece_index]
        peak_indices, _properties = find_peaks(roll, height=piece_threshold, distance=min_gap_frames)
        for frame in peak_indices:
            hits.append(
                DrumHit(piece=piece, time=float(frame / frame_rate), velocity=float(roll[frame]))
            )

    hits.sort(key=lambda hit: hit.time)
    return DrumTranscription(hits=hits, source_stems={})


__all__ = ["generate_transcription", "DEFAULT_THRESHOLD", "DEFAULT_MIN_GAP_SECONDS"]
