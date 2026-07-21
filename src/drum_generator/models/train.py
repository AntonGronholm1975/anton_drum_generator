"""Training loop for the CNN baseline (guitar features -> drum piano-roll).

Deliberately simple: this is a baseline meant to prove the pipeline end-to-end (see
docs/model.md), not to produce a musically great model — that needs more than one
song's worth of data (see `drum_generator.dataset.manifest`'s val/test-split
fallback behavior for the current 1-song reality).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from drum_generator.dataset.manifest import DatasetEntry, load_manifest
from drum_generator.features import GuitarFeatures
from drum_generator.models.cnn import DrumCNN
from drum_generator.models.dataset import DEFAULT_WINDOW_SECONDS, DrumDataset, input_channels_for
from drum_generator.transcription import KNOWN_PIECES

logger = logging.getLogger(__name__)

DEFAULT_POS_WEIGHT = 8.0
DEFAULT_GRAD_CLIP = 5.0
DEFAULT_LR_PATIENCE = 5


@dataclass
class EpochResult:
    epoch: int
    train_loss: float
    val_loss: float | None = None


@dataclass
class TrainingHistory:
    epochs: list[EpochResult] = field(default_factory=list)


def _weighted_mse_loss(
    prediction: torch.Tensor, target: torch.Tensor, pos_weight: float
) -> torch.Tensor:
    """MSE loss with per-frame weighting that upweights hit frames.

    Drum hits are rare relative to the total number of frames (most frames have a
    near-zero target), so plain unweighted MSE is dominated by the "silence" class
    and the model learns to systematically underpredict hit-strength everywhere
    (see docs/model.md's known-limitations note). Frames closer to a real hit
    (`target` closer to 1) get a weight approaching `pos_weight`; silent frames
    (`target` == 0) keep weight 1.
    """
    weight = 1.0 + (pos_weight - 1.0) * target
    return (weight * (prediction - target) ** 2).mean()


def _run_epoch(
    model: DrumCNN,
    loader: DataLoader,
    device: str,
    optimizer: torch.optim.Optimizer | None,
    pos_weight: float,
    grad_clip: float | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, target in loader:
            x = x.to(device)
            target = target.to(device)

            prediction = model(x)
            loss = _weighted_mse_loss(prediction, target, pos_weight)

            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_size = x.shape[0]
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    return total_loss / max(1, total_examples)


def train_model(
    manifest_path: Path,
    checkpoint_path: Path,
    epochs: int = 20,
    batch_size: int = 4,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    learning_rate: float = 1e-3,
    device: str | None = None,
    seed: int = 42,
    pieces: tuple[str, ...] = KNOWN_PIECES,
    pos_weight: float = DEFAULT_POS_WEIGHT,
    grad_clip: float | None = DEFAULT_GRAD_CLIP,
    lr_patience: int | None = DEFAULT_LR_PATIENCE,
    early_stopping_patience: int | None = None,
) -> TrainingHistory:
    """Train `DrumCNN` on the manifest's `train` split, tracking `val` loss if present.

    Args:
        pos_weight: how much more heavily to weight hit frames vs. silent frames in
            the loss (see `_weighted_mse_loss`) -- corrects the class imbalance that
            otherwise makes the model systematically underpredict hit-strength.
        grad_clip: max gradient norm (``None`` disables clipping). Helps stability
            over longer training runs / with the higher-weighted loss above.
        lr_patience: number of epochs without val-loss improvement before halving
            the learning rate (``None`` disables the scheduler; ignored if there is
            no validation split).
        early_stopping_patience: number of epochs without val-loss improvement
            before stopping training early (``None`` disables early stopping;
            ignored if there is no validation split). The checkpoint saved is
            always the best-val-loss one seen so far, not necessarily the last.
    """
    torch.manual_seed(seed)

    entries = load_manifest(manifest_path)
    train_entries = [entry for entry in entries if entry.split == "train"]
    val_entries = [entry for entry in entries if entry.split == "val"]

    if not train_entries:
        raise ValueError(f"No 'train'-split entries found in manifest {manifest_path}")

    reference_features = GuitarFeatures.load_npz(train_entries[0].guitar_features_path)
    frame_rate = reference_features.sample_rate / reference_features.hop_length
    window_frames = max(1, int(round(window_seconds * frame_rate)))
    in_channels = input_channels_for(reference_features)

    train_loader = _make_loader(
        train_entries, window_frames, batch_size, random_crop=True, pieces=pieces
    )
    val_loader = None
    if val_entries:
        val_loader = _make_loader(
            val_entries, window_frames, batch_size, random_crop=False, pieces=pieces
        )
    else:
        logger.warning(
            "No 'val'-split entries in manifest %s (dataset too small to split yet) — "
            "training without validation. Add more songs/albums and rebuild the "
            "manifest for a meaningful held-out evaluation.",
            manifest_path,
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DrumCNN(in_channels=in_channels, n_pieces=len(pieces)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = None
    if val_loader is not None and lr_patience is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=lr_patience
        )

    best_val_loss = float("inf")
    best_state_dict = None
    epochs_without_improvement = 0

    history = TrainingHistory()
    for epoch in range(epochs):
        train_loss = _run_epoch(
            model, train_loader, device, optimizer, pos_weight=pos_weight, grad_clip=grad_clip
        )
        val_loss = (
            _run_epoch(model, val_loader, device, optimizer=None, pos_weight=pos_weight, grad_clip=None)
            if val_loader is not None
            else None
        )
        history.epochs.append(EpochResult(epoch=epoch, train_loss=train_loss, val_loss=val_loss))
        logger.info(
            "epoch %d/%d: train_loss=%.5f val_loss=%s",
            epoch + 1,
            epochs,
            train_loss,
            f"{val_loss:.5f}" if val_loss is not None else "n/a",
        )

        if val_loss is not None:
            if scheduler is not None:
                scheduler.step(val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if (
                    early_stopping_patience is not None
                    and epochs_without_improvement >= early_stopping_patience
                ):
                    logger.info(
                        "early stopping at epoch %d/%d (no val_loss improvement for %d epochs)",
                        epoch + 1,
                        epochs,
                        epochs_without_improvement,
                    )
                    break

    # If we tracked a best validation checkpoint, save that instead of the final
    # (possibly overfit) epoch's weights.
    final_state_dict = best_state_dict if best_state_dict is not None else model.state_dict()

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": final_state_dict,
            "in_channels": in_channels,
            "n_pieces": len(pieces),
            "pieces": pieces,
            "window_frames": window_frames,
            "frame_rate": frame_rate,
        },
        checkpoint_path,
    )

    return history


def _make_loader(
    entries: list[DatasetEntry],
    window_frames: int,
    batch_size: int,
    random_crop: bool,
    pieces: tuple[str, ...],
) -> DataLoader:
    dataset = DrumDataset(entries, window_frames=window_frames, random_crop=random_crop, pieces=pieces)
    return DataLoader(
        dataset, batch_size=min(batch_size, len(dataset)), shuffle=random_crop, drop_last=False
    )


def load_model(checkpoint_path: Path, device: str | None = None) -> DrumCNN:
    """Load a `DrumCNN` from a checkpoint saved by `train_model`."""
    model, _metadata = load_model_with_metadata(checkpoint_path, device=device)
    return model


def load_model_with_metadata(
    checkpoint_path: Path, device: str | None = None
) -> tuple[DrumCNN, dict]:
    """Load a `DrumCNN` plus its saved metadata (pieces, frame_rate, window_frames, ...).

    Useful for inference (see `drum_generator.models.generate`), which needs to know
    which drum piece each output channel corresponds to and the model's expected
    frame rate.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    model = DrumCNN(in_channels=checkpoint["in_channels"], n_pieces=checkpoint["n_pieces"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    return model, metadata
