"""CLI subcommand: `drumgen transcribe` — turn isolated drum-piece stems into a
symbolic transcription (JSON hit events, optionally also a MIDI file).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.transcription import KNOWN_PIECES, DrumTranscriber

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input",
        type=Path,
        help="A directory containing drum-piece stems (kick.wav/snare.wav/"
        "cymbals.wav/toms.wav, e.g. output of `drumgen split-drums`), or a directory "
        "tree containing many such song directories.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory to write 'transcription.json' (and optionally 'transcription.mid') "
        "into, per song, mirroring the input directory structure.",
    )
    parser.add_argument(
        "--midi",
        action="store_true",
        help="Also render each transcription to a General MIDI (.mid) file for listening.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute transcriptions even if output files already exist.",
    )


def discover_stem_dirs(root: Path) -> list[Path]:
    """Find directories containing at least one known drum-piece stem file.

    If `root` itself directly contains a recognized stem file (e.g. `kick.wav`), it is
    treated as a single song's stem directory. Otherwise, `root` is searched
    recursively for such directories (e.g. a whole `data/interim/<band>/<album>/`
    tree containing many `<song>/drums/` folders).
    """
    if _is_stem_dir(root):
        return [root]

    found = []
    for path in sorted(root.rglob("*")):
        if path.is_dir() and _is_stem_dir(path):
            found.append(path)
    return found


def _is_stem_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / f"{piece}.wav").exists() for piece in KNOWN_PIECES)


def _discover_stems(stem_dir: Path) -> dict[str, Path]:
    return {
        piece: stem_dir / f"{piece}.wav"
        for piece in KNOWN_PIECES
        if (stem_dir / f"{piece}.wav").exists()
    }


def run(args: argparse.Namespace) -> None:
    stem_dirs = discover_stem_dirs(args.input)
    if not stem_dirs:
        raise SystemExit(f"No drum-piece stem directories found under {args.input}")

    logger.info("Found %d stem director(y/ies) to transcribe", len(stem_dirs))
    transcriber = DrumTranscriber()

    for stem_dir in stem_dirs:
        relative = stem_dir.relative_to(args.input) if args.input.is_dir() else Path(".")
        out_dir = args.output_dir / relative
        json_path = out_dir / "transcription.json"
        midi_path = out_dir / "transcription.mid"

        if not args.overwrite and json_path.exists() and (not args.midi or midi_path.exists()):
            print(f"{stem_dir}: already transcribed, skipping -> {json_path}")
            continue

        stem_paths = _discover_stems(stem_dir)
        transcription = transcriber.transcribe(stem_paths)
        transcription.save_json(json_path)
        print(f"{stem_dir}: {len(transcription.hits)} hits -> {json_path}")

        if args.midi:
            transcription.to_midi(midi_path)
            print(f"{stem_dir}: midi -> {midi_path}")


__all__ = ["add_arguments", "run", "discover_stem_dirs"]
