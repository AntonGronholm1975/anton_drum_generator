"""CLI subcommand: `drumgen generate` -- run a trained CNN checkpoint on a guitar
track's extracted features to generate a new symbolic drum pattern.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.features import GuitarFeatures
from drum_generator.models import DEFAULT_MIN_GAP_SECONDS, DEFAULT_THRESHOLD, generate_transcription
from drum_generator.models.train import load_model_with_metadata

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "guitar_features_path", type=Path, help="Path to guitar.npz (from `drumgen extract-features`)."
    )
    parser.add_argument("checkpoint_path", type=Path, help="Path to a trained model checkpoint (from `drumgen train`).")
    parser.add_argument(
        "output_path", type=Path, help="Path to write the generated transcription.json to."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Default minimum predicted hit-strength (0-1) to count as a hit, used "
        "for any piece not overridden by --piece-threshold (default: %(default)s).",
    )
    parser.add_argument(
        "--piece-threshold",
        action="append",
        default=[],
        metavar="PIECE=THRESHOLD",
        help="Override the threshold for one drum piece, e.g. --piece-threshold "
        "cymbals=0.15. Repeatable. Useful because cymbals/hi-hats tend to have a "
        "more compressed predicted-confidence range than kick/snare, so a single "
        "global threshold can filter out almost all cymbal hits -- see "
        "docs/model.md.",
    )
    parser.add_argument("--min-gap-seconds", type=float, default=DEFAULT_MIN_GAP_SECONDS)
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu).")
    parser.add_argument("--midi", action="store_true", help="Also render a MIDI preview of the generated pattern.")


def _parse_piece_thresholds(overrides: list[str], default_threshold: float) -> float | dict[str, float]:
    if not overrides:
        return default_threshold

    per_piece: dict[str, float] = {}
    for override in overrides:
        piece, _, value = override.partition("=")
        if not value:
            raise ValueError(f"--piece-threshold expects PIECE=THRESHOLD, got {override!r}")
        per_piece[piece] = float(value)
    return per_piece


def run(args: argparse.Namespace) -> None:
    model, metadata = load_model_with_metadata(args.checkpoint_path, device=args.device)
    features = GuitarFeatures.load_npz(args.guitar_features_path)

    threshold = _parse_piece_thresholds(args.piece_threshold, args.threshold)
    if isinstance(threshold, dict):
        # Fill in any piece not explicitly overridden with the global --threshold.
        threshold = {piece: threshold.get(piece, args.threshold) for piece in metadata["pieces"]}

    transcription = generate_transcription(
        model,
        features,
        pieces=metadata["pieces"],
        threshold=threshold,
        min_gap_seconds=args.min_gap_seconds,
    )
    transcription.save_json(args.output_path)
    print(f"Generated {len(transcription.hits)} hit(s) -> {args.output_path}")

    if args.midi:
        midi_path = Path(args.output_path).with_suffix(".mid")
        transcription.to_midi(midi_path)
        print(f"MIDI preview -> {midi_path}")


__all__ = ["add_arguments", "run"]
