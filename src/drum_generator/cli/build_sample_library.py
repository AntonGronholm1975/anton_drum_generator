"""CLI subcommand: `drumgen build-sample-library` -- extract a velocity-layered bank
of real one-shot drum-hit samples from a session's isolated drum-piece stems +
transcription (see `drum_generator.resynth.sample_library`).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.resynth import DEFAULT_N_VELOCITY_LAYERS, DEFAULT_SAMPLE_SECONDS, build_sample_library
from drum_generator.transcription import KNOWN_PIECES, DrumTranscription

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "stems_dir",
        type=Path,
        help="Directory containing this session's drum-piece stems "
        "(kick.wav/snare.wav/cymbals.wav/toms.wav, e.g. output of `drumgen split-drums`).",
    )
    parser.add_argument(
        "transcription_path",
        type=Path,
        help="Path to that same session's transcription.json (from `drumgen transcribe`).",
    )
    parser.add_argument("output_dir", type=Path, help="Directory to write the sample library into.")
    parser.add_argument("--velocity-layers", type=int, default=DEFAULT_N_VELOCITY_LAYERS)
    parser.add_argument("--sample-seconds", type=float, default=DEFAULT_SAMPLE_SECONDS)


def run(args: argparse.Namespace) -> None:
    stem_paths = {
        piece: args.stems_dir / f"{piece}.wav"
        for piece in KNOWN_PIECES
        if (args.stems_dir / f"{piece}.wav").exists()
    }
    if not stem_paths:
        raise SystemExit(f"No drum-piece stems found under {args.stems_dir}")

    transcription = DrumTranscription.load_json(args.transcription_path)

    library = build_sample_library(
        stem_paths,
        transcription,
        n_velocity_layers=args.velocity_layers,
        sample_seconds=args.sample_seconds,
    )
    library.save(args.output_dir)

    for piece, samples in library.samples.items():
        print(f"{piece}: {len(samples)} velocity layer(s) -> {args.output_dir}")


__all__ = ["add_arguments", "run"]
