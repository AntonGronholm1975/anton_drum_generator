"""CLI subcommand: `drumgen split-drums` — split an isolated drum stem into
kick/snare/cymbals/toms sub-stems.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.cli.separate import AUDIO_EXTENSIONS, discover_audio_files, track_output_dir
from drum_generator.separation import DRUM_SUBSTEM_MODEL_NAME, DrumSubstemSeparator

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input",
        type=Path,
        help="A single drum stem audio file, or a directory of drum stems "
        "(e.g. output of `drumgen separate`, named `drums.<ext>` or similar) to split.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory to write '<track_name>/<stem>.wav' files into.",
    )
    parser.add_argument(
        "--model",
        default=DRUM_SUBSTEM_MODEL_NAME,
        help=f"drumsep model signature (default: {DRUM_SUBSTEM_MODEL_NAME}).",
    )
    parser.add_argument(
        "--stems",
        nargs="+",
        default=None,
        help="Subset of stems to write (default: all of kick/snare/cymbals/toms).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device to run on (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute stems even if output files already exist.",
    )


def run(args: argparse.Namespace) -> None:
    audio_files = discover_audio_files(args.input)
    if not audio_files:
        raise SystemExit(f"No audio files found at {args.input}")

    logger.info("Found %d drum stem file(s) to split", len(audio_files))
    separator = DrumSubstemSeparator(model_name=args.model, device=args.device)

    for audio_path in audio_files:
        track_dir = track_output_dir(audio_path, args.input, args.output_dir)
        result = separator.separate(
            audio_path, track_dir, stems=args.stems, overwrite=args.overwrite
        )
        for name, stem_path in result.stems.items():
            print(f"{audio_path.name}: {name} -> {stem_path}")


__all__ = ["add_arguments", "run", "AUDIO_EXTENSIONS"]
