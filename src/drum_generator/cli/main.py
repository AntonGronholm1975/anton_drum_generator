"""Command-line entry point for the drum_generator pipeline.

This is a placeholder scaffold. Subcommands (separate, transcribe, extract-features,
build-dataset, train, generate) will be added as each pipeline stage is implemented.
"""

from __future__ import annotations

import argparse
import logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drumgen",
        description="Anton Drum Generator pipeline CLI (work in progress).",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("version", help="Print the drum_generator version.")

    from drum_generator.cli import separate

    separate_parser = subparsers.add_parser(
        "separate", help="Split mixed recordings into per-instrument stems (Demucs)."
    )
    separate.add_arguments(separate_parser)

    from drum_generator.cli import split_drums

    split_drums_parser = subparsers.add_parser(
        "split-drums",
        help="Split an isolated drum stem into kick/snare/cymbals/toms sub-stems.",
    )
    split_drums.add_arguments(split_drums_parser)

    from drum_generator.cli import transcribe

    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe drum-piece stems into symbolic hit events (onset + velocity).",
    )
    transcribe.add_arguments(transcribe_parser)

    from drum_generator.cli import extract_features

    extract_features_parser = subparsers.add_parser(
        "extract-features",
        help="Extract conditioning features (mel/chroma/onsets/tempo) from a backing track.",
    )
    extract_features.add_arguments(extract_features_parser)

    from drum_generator.cli import build_dataset

    build_dataset_parser = subparsers.add_parser(
        "build-dataset",
        help="Build a dataset manifest (train/val/test) from extracted features + transcriptions.",
    )
    build_dataset.add_arguments(build_dataset_parser)

    from drum_generator.cli import train as train_cli

    train_parser = subparsers.add_parser(
        "train", help="Train the CNN baseline model (guitar features -> drum piano-roll)."
    )
    train_cli.add_arguments(train_parser)

    from drum_generator.cli import pipeline as pipeline_cli

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run every raw recording through the full pipeline "
        "(separate -> split-drums -> transcribe + extract-features -> build-dataset).",
    )
    pipeline_cli.add_arguments(pipeline_parser)

    from drum_generator.cli import generate as generate_cli

    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate a new symbolic drum pattern from guitar features using a trained model.",
    )
    generate_cli.add_arguments(generate_parser)

    from drum_generator.cli import build_sample_library

    build_sample_library_parser = subparsers.add_parser(
        "build-sample-library",
        help="Extract a velocity-layered bank of real one-shot drum samples from a session.",
    )
    build_sample_library.add_arguments(build_sample_library_parser)

    from drum_generator.cli import render as render_cli

    render_parser = subparsers.add_parser(
        "render",
        help="Render a symbolic drum transcription to audio using a chosen sample library.",
    )
    render_cli.add_arguments(render_parser)

    return parser


def app() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = build_parser()
    args = parser.parse_args()

    if args.command == "version":
        from drum_generator import __version__

        print(__version__)
        return

    if args.command == "separate":
        from drum_generator.cli import separate

        separate.run(args)
        return

    if args.command == "split-drums":
        from drum_generator.cli import split_drums

        split_drums.run(args)
        return

    if args.command == "transcribe":
        from drum_generator.cli import transcribe

        transcribe.run(args)
        return

    if args.command == "extract-features":
        from drum_generator.cli import extract_features

        extract_features.run(args)
        return

    if args.command == "build-dataset":
        from drum_generator.cli import build_dataset

        build_dataset.run(args)
        return

    if args.command == "train":
        from drum_generator.cli import train as train_cli

        train_cli.run(args)
        return

    if args.command == "pipeline":
        from drum_generator.cli import pipeline as pipeline_cli

        pipeline_cli.run(args)
        return

    if args.command == "generate":
        from drum_generator.cli import generate as generate_cli

        generate_cli.run(args)
        return

    if args.command == "build-sample-library":
        from drum_generator.cli import build_sample_library

        build_sample_library.run(args)
        return

    if args.command == "render":
        from drum_generator.cli import render as render_cli

        render_cli.run(args)
        return

    parser.print_help()


if __name__ == "__main__":
    app()
