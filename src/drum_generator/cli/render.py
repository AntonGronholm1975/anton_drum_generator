"""CLI subcommand: `drumgen render` -- render a symbolic drum transcription (real or
CNN-generated) to audio, using a chosen session's sample library.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.resynth import DrumSampleLibrary, render_to_file
from drum_generator.transcription import DrumTranscription

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "transcription_path",
        type=Path,
        help="Path to a transcription.json (real, from `drumgen transcribe`, or "
        "generated, from `drumgen generate`).",
    )
    parser.add_argument(
        "sample_library_dir",
        type=Path,
        help="Directory of a sample library (from `drumgen build-sample-library`) -- "
        "chooses which recording session's drum *sound* to render with.",
    )
    parser.add_argument("output_path", type=Path, help="Path to write the rendered audio (.wav) to.")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Output duration in seconds (default: last hit's time + a 1s tail).",
    )


def run(args: argparse.Namespace) -> None:
    transcription = DrumTranscription.load_json(args.transcription_path)
    library = DrumSampleLibrary.load(args.sample_library_dir)

    output_path = render_to_file(
        transcription, library, args.output_path, duration_seconds=args.duration
    )
    print(f"Rendered {len(transcription.hits)} hit(s) -> {output_path}")


__all__ = ["add_arguments", "run"]
