"""CLI subcommand: `drumgen train` — train the CNN baseline (guitar features ->
drum piano-roll) from a dataset manifest.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.models import DEFAULT_WINDOW_SECONDS, train_model

logger = logging.getLogger(__name__)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "manifest_path", type=Path, help="Path to the dataset manifest CSV (from `drumgen build-dataset`)."
    )
    parser.add_argument("checkpoint_path", type=Path, help="Path to write the trained model checkpoint (.pt) to.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--lr", type=float, default=1e-3, dest="learning_rate")
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu).")
    parser.add_argument("--seed", type=int, default=42)


def run(args: argparse.Namespace) -> None:
    history = train_model(
        manifest_path=args.manifest_path,
        checkpoint_path=args.checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        window_seconds=args.window_seconds,
        learning_rate=args.learning_rate,
        device=args.device,
        seed=args.seed,
    )

    final = history.epochs[-1]
    print(f"Trained {len(history.epochs)} epoch(s) -> {args.checkpoint_path}")
    if final.val_loss is not None:
        print(f"Final train_loss={final.train_loss:.5f} val_loss={final.val_loss:.5f}")
    else:
        print(f"Final train_loss={final.train_loss:.5f} val_loss=n/a (no val split available)")


__all__ = ["add_arguments", "run"]
