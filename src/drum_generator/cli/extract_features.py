"""CLI subcommand: `drumgen extract-features` — extract conditioning features
(mel-spectrogram, chroma, onset envelope, tempo/beats) from a backing-track stem.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.cli.separate import discover_audio_files, track_output_dir
from drum_generator.features import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_CHROMA,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    GuitarFeatureExtractor,
)

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input",
        type=Path,
        help="A backing-track audio file (e.g. guitar.wav from `drumgen separate`), "
        "or a directory of such files to process.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory to write '<track_name>/features.npz' (or '<name>.npz' for a "
        "single input file) into.",
    )
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--hop-length", type=int, default=DEFAULT_HOP_LENGTH)
    parser.add_argument("--n-mels", type=int, default=DEFAULT_N_MELS)
    parser.add_argument("--n-chroma", type=int, default=DEFAULT_N_CHROMA)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute features even if the output file already exists.",
    )


def run(args: argparse.Namespace) -> None:
    audio_files = discover_audio_files(args.input)
    if not audio_files:
        raise SystemExit(f"No audio files found at {args.input}")

    logger.info("Found %d audio file(s) to extract features from", len(audio_files))
    extractor = GuitarFeatureExtractor(
        sample_rate=args.sample_rate,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        n_chroma=args.n_chroma,
    )

    for audio_path in audio_files:
        track_dir = track_output_dir(audio_path, args.input, args.output_dir)
        output_path = track_dir.parent / f"{track_dir.name}.npz"

        if not args.overwrite and output_path.exists():
            print(f"{audio_path.name}: already exists, skipping -> {output_path}")
            continue

        features = extractor.extract(audio_path)
        features.save_npz(output_path)
        print(
            f"{audio_path.name}: {features.n_frames} frames, "
            f"tempo={features.tempo:.1f} BPM -> {output_path}"
        )


__all__ = ["add_arguments", "run"]
