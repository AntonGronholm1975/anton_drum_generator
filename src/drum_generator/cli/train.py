"""CLI subcommand: `drumgen train` — train the CNN baseline (guitar features ->
drum piano-roll) from a dataset manifest.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drum_generator.models import (
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR_PATIENCE,
    DEFAULT_POS_WEIGHT,
    DEFAULT_WINDOW_SECONDS,
    train_model,
)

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
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=DEFAULT_POS_WEIGHT,
        help="How much to upweight hit frames vs. silence in the loss "
        "(corrects class imbalance; default: %(default)s).",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=DEFAULT_GRAD_CLIP,
        help="Max gradient norm, 0 to disable (default: %(default)s).",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=DEFAULT_LR_PATIENCE,
        help="Epochs without val_loss improvement before halving the learning rate, "
        "0 to disable (default: %(default)s).",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Epochs without val_loss improvement before stopping early "
        "(default: disabled -- train for the full --epochs).",
    )
    parser.add_argument(
        "--no-per-piece-balance",
        dest="per_piece_balance",
        action="store_false",
        help="Disable the additional per-drum-piece loss weighting (see docs/model.md) "
        "that upweights under-represented pieces (typically cymbals/toms) beyond the "
        "flat --pos-weight boost. Enabled by default.",
    )
    parser.add_argument(
        "--history-path",
        type=Path,
        default=None,
        help="If given, write '<history-path>.csv' (per-epoch losses) and "
        "'<history-path>.png' (a loss-curve plot) after training -- e.g. "
        "--history-path models/checkpoints/baseline_v4 (default: not written).",
    )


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
        pos_weight=args.pos_weight,
        grad_clip=args.grad_clip if args.grad_clip > 0 else None,
        lr_patience=args.lr_patience if args.lr_patience > 0 else None,
        early_stopping_patience=args.early_stopping_patience,
        per_piece_balance=args.per_piece_balance,
        history_path=args.history_path,
    )

    final = history.epochs[-1]
    print(f"Trained {len(history.epochs)} epoch(s) -> {args.checkpoint_path}")
    if final.val_loss is not None:
        print(f"Final train_loss={final.train_loss:.5f} val_loss={final.val_loss:.5f}")
    else:
        print(f"Final train_loss={final.train_loss:.5f} val_loss=n/a (no val split available)")


__all__ = ["add_arguments", "run"]
