"""Instrument source separation (mixed recordings -> per-instrument stems)."""

from drum_generator.separation.demucs_separator import (
    DEFAULT_MODEL_NAME,
    InstrumentSeparator,
    SeparationResult,
)
from drum_generator.separation.drum_substems import (
    DEFAULT_MODEL_NAME as DRUM_SUBSTEM_MODEL_NAME,
    DrumSubstemResult,
    DrumSubstemSeparator,
)

__all__ = [
    "InstrumentSeparator",
    "SeparationResult",
    "DEFAULT_MODEL_NAME",
    "DrumSubstemSeparator",
    "DrumSubstemResult",
    "DRUM_SUBSTEM_MODEL_NAME",
]
