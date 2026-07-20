"""Symbolic drum transcription: per-piece stems -> a combined sequence of hit events.

This is the training *label* representation described in the project plan: a list of
(drum piece, onset time, velocity) events, aligned across all pieces on one shared
timeline. Downstream stages (dataset building, model training) consume this via the
JSON format; `to_midi` is provided as a convenient way to *listen* to a transcription
(load the .mid into a DAW with a drum soundfont) as a sanity check.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from drum_generator.transcription.onset_detection import DrumHit, OnsetDetector

# General MIDI percussion note numbers used for `to_midi`. `cymbals` is a lossy stand-in
# for hi-hat/crash/ride combined (see docs/drum_substems.md for why hi-hat isn't split
# out on its own yet) — we map it to a closed hi-hat note as the most common cymbal hit.
GM_DRUM_NOTE_MAP: dict[str, int] = {
    "kick": 36,  # Acoustic Bass Drum
    "snare": 38,  # Acoustic Snare
    "cymbals": 42,  # Closed Hi-Hat (approximation: hi-hat/crash/ride are not distinguished)
    "toms": 45,  # Low Tom
}

# Known drum-piece stem file names produced by drum_generator.separation.DrumSubstemSeparator.
KNOWN_PIECES = tuple(GM_DRUM_NOTE_MAP)


@dataclass
class DrumTranscription:
    """A full symbolic transcription: hit events across all drum pieces of one song."""

    hits: list[DrumHit] = field(default_factory=list)
    # piece name -> source stem file path (str, for provenance/debugging), e.g.
    # {"kick": "data/interim/.../drums/kick.wav", ...}
    source_stems: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source_stems": self.source_stems,
            "hits": [asdict(hit) for hit in self.hits],
        }

    @classmethod
    def from_dict(cls, data: dict) -> DrumTranscription:
        hits = [DrumHit(**hit) for hit in data.get("hits", [])]
        return cls(hits=hits, source_stems=dict(data.get("source_stems", {})))

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path: Path) -> DrumTranscription:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_midi(
        self,
        path: Path,
        note_map: dict[str, int] = GM_DRUM_NOTE_MAP,
        hit_duration: float = 0.05,
        min_velocity: int = 20,
        max_velocity: int = 127,
    ) -> None:
        """Render the transcription to a General MIDI percussion (channel 10) file."""
        import pretty_midi

        pm = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
        for hit in self.hits:
            note_number = note_map.get(hit.piece)
            if note_number is None:
                continue
            velocity = int(round(min_velocity + hit.velocity * (max_velocity - min_velocity)))
            velocity = max(1, min(127, velocity))
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=note_number,
                start=hit.time,
                end=hit.time + hit_duration,
            )
            instrument.notes.append(note)
        pm.instruments.append(instrument)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pm.write(str(path))


class DrumTranscriber:
    """Runs onset detection across a set of per-piece stems and merges the results."""

    def __init__(self, onset_detector: OnsetDetector | None = None) -> None:
        self.onset_detector = onset_detector or OnsetDetector()

    def transcribe(self, stem_paths: dict[str, Path]) -> DrumTranscription:
        """Transcribe a set of isolated drum-piece stems (e.g. kick.wav, snare.wav, ...).

        Args:
            stem_paths: mapping of piece name (e.g. "kick") -> path to that piece's
                isolated audio, typically the output of
                `drum_generator.separation.DrumSubstemSeparator`.
        """
        hits: list[DrumHit] = []
        for piece, audio_path in stem_paths.items():
            hits.extend(self.onset_detector.detect(Path(audio_path), piece))
        hits.sort(key=lambda hit: hit.time)

        return DrumTranscription(
            hits=hits,
            source_stems={piece: str(path) for piece, path in stem_paths.items()},
        )
