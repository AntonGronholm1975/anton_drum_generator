"""CNN baseline model (guitar features -> drum piano-roll) + training loop."""

from drum_generator.models.cnn import DrumCNN
from drum_generator.models.dataset import (
    DEFAULT_SIGMA_FRAMES,
    DEFAULT_WINDOW_SECONDS,
    DrumDataset,
    build_target_roll,
    input_channels_for,
    normalize_features,
)
from drum_generator.models.train import EpochResult, TrainingHistory, load_model, train_model

__all__ = [
    "DrumCNN",
    "DrumDataset",
    "build_target_roll",
    "normalize_features",
    "input_channels_for",
    "DEFAULT_SIGMA_FRAMES",
    "DEFAULT_WINDOW_SECONDS",
    "train_model",
    "load_model",
    "TrainingHistory",
    "EpochResult",
]
