"""Automatic Drum Transcription (ADT): isolated drum-piece stems -> symbolic hit events.

Converts the kick/snare/cymbals/toms stems produced by
`drum_generator.separation.DrumSubstemSeparator` into a `DrumTranscription`: a list of
(piece, onset time, velocity) events forming the training *label* for the drum
generation model (see the guitar/backing-track feature extraction module for the
corresponding training *input*).
"""

from drum_generator.transcription.onset_detection import (
    DEFAULT_FPS,
    DEFAULT_VELOCITY_WINDOW_MS,
    DrumHit,
    OnsetDetector,
    estimate_velocities,
)
from drum_generator.transcription.transcript import (
    GM_DRUM_NOTE_MAP,
    KNOWN_PIECES,
    DrumTranscriber,
    DrumTranscription,
)

__all__ = [
    "DrumHit",
    "OnsetDetector",
    "estimate_velocities",
    "DEFAULT_FPS",
    "DEFAULT_VELOCITY_WINDOW_MS",
    "DrumTranscription",
    "DrumTranscriber",
    "GM_DRUM_NOTE_MAP",
    "KNOWN_PIECES",
]
