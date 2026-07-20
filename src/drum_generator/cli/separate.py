"""CLI subcommand: `drumgen separate` — split mixed recordings into instrument stems."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.separation import DEFAULT_MODEL_NAME, InstrumentSeparator

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".mp3", ".ogg", ".m4a", ".wma"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input",
        type=Path,
        help="A single audio file, or a directory of audio files to separate.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory to write '<track_name>/<stem>.wav' files into.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Demucs model name (default: {DEFAULT_MODEL_NAME}, which separates "
        "drums/bass/other/vocals/guitar/piano).",
    )
    parser.add_argument(
        "--stems",
        nargs="+",
        default=None,
        help="Subset of stems to write (default: all stems the model produces).",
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


def discover_audio_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def track_output_dir(audio_path: Path, input_root: Path, output_dir: Path) -> Path:
    """Build the output directory for one track, preserving band/album subfolders.

    If `input_root` is a directory (e.g. `data/raw/`), the track's path relative to
    it (e.g. `Skamflack/Hata sverige och svenskarna/song`) is mirrored under
    `output_dir`, so tracks with the same filename in different bands/albums don't
    collide and the band/album context is preserved downstream.
    """
    if input_root.is_dir():
        relative = audio_path.relative_to(input_root).with_suffix("")
        return output_dir / relative
    return output_dir / audio_path.stem


def run(args: argparse.Namespace) -> None:
    audio_files = discover_audio_files(args.input)
    if not audio_files:
        raise SystemExit(f"No audio files found at {args.input}")

    logger.info("Found %d audio file(s) to separate", len(audio_files))
    separator = InstrumentSeparator(model_name=args.model, device=args.device)

    for audio_path in audio_files:
        track_dir = track_output_dir(audio_path, args.input, args.output_dir)
        result = separator.separate(
            audio_path, track_dir, stems=args.stems, overwrite=args.overwrite
        )
        for name, stem_path in result.stems.items():
            print(f"{audio_path.name}: {name} -> {stem_path}")
