"""Instrument source separation (mixed recordings -> per-instrument stems)."""

from drum_generator.separation.demucs_separator import (
    DEFAULT_MODEL_NAME,
    InstrumentSeparator,
    SeparationResult,
)

__all__ = ["InstrumentSeparator", "SeparationResult", "DEFAULT_MODEL_NAME"]
