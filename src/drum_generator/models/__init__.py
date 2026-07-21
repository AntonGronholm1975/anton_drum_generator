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
from drum_generator.models.generate import (
    DEFAULT_MIN_GAP_SECONDS,
    DEFAULT_THRESHOLD,
    generate_transcription,
)
from drum_generator.models.train import (
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR_PATIENCE,
    DEFAULT_POS_WEIGHT,
    EpochResult,
    TrainingHistory,
    load_model,
    load_model_with_metadata,
    train_model,
)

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
    "load_model_with_metadata",
    "TrainingHistory",
    "EpochResult",
    "generate_transcription",
    "DEFAULT_THRESHOLD",
    "DEFAULT_MIN_GAP_SECONDS",
    "DEFAULT_POS_WEIGHT",
    "DEFAULT_GRAD_CLIP",
    "DEFAULT_LR_PATIENCE",
]
