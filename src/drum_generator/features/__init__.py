"""Guitar / backing-track feature extraction (the training *input*, paired with
`drum_generator.transcription`'s symbolic hit events as the training *label*)."""

from drum_generator.features.audio_features import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_CHROMA,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    GuitarFeatureExtractor,
    GuitarFeatures,
)

__all__ = [
    "GuitarFeatures",
    "GuitarFeatureExtractor",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_HOP_LENGTH",
    "DEFAULT_N_MELS",
    "DEFAULT_N_CHROMA",
]
