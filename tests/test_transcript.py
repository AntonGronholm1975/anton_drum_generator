"""Tests for drum_generator.transcription.transcript (DrumTranscription, DrumTranscriber)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pretty_midi

from drum_generator.transcription.onset_detection import DrumHit
from drum_generator.transcription.transcript import DrumTranscriber, DrumTranscription


def test_json_round_trip(tmp_path: Path) -> None:
    transcription = DrumTranscription(
        hits=[
            DrumHit(piece="kick", time=0.1, velocity=0.8),
            DrumHit(piece="snare", time=0.5, velocity=1.0),
        ],
        source_stems={"kick": "kick.wav", "snare": "snare.wav"},
    )
    json_path = tmp_path / "out" / "transcription.json"

    transcription.save_json(json_path)
    loaded = DrumTranscription.load_json(json_path)

    assert loaded.source_stems == transcription.source_stems
    assert [hit for hit in loaded.hits] == transcription.hits


def test_to_midi_writes_expected_notes(tmp_path: Path) -> None:
    transcription = DrumTranscription(
        hits=[
            DrumHit(piece="kick", time=0.0, velocity=0.0),
            DrumHit(piece="snare", time=1.0, velocity=1.0),
            DrumHit(piece="unknown_piece", time=2.0, velocity=1.0),  # should be skipped
        ]
    )
    midi_path = tmp_path / "transcription.mid"

    transcription.to_midi(midi_path, min_velocity=20, max_velocity=127)

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    assert len(pm.instruments) == 1
    notes = sorted(pm.instruments[0].notes, key=lambda n: n.start)
    assert len(notes) == 2  # "unknown_piece" has no GM mapping and is skipped
    assert notes[0].pitch == 36  # kick
    assert notes[0].velocity == 20  # velocity 0.0 -> min_velocity
    assert notes[1].pitch == 38  # snare
    assert notes[1].velocity == 127  # velocity 1.0 -> max_velocity


def test_transcriber_merges_and_sorts_hits_across_pieces(tmp_path: Path) -> None:
    detector = MagicMock()

    def fake_detect(path: Path, piece: str) -> list[DrumHit]:
        return {
            "kick": [DrumHit("kick", 0.5, 0.9)],
            "snare": [DrumHit("snare", 0.2, 0.7)],
        }[piece]

    detector.detect.side_effect = fake_detect
    transcriber = DrumTranscriber(onset_detector=detector)

    result = transcriber.transcribe({"kick": tmp_path / "kick.wav", "snare": tmp_path / "snare.wav"})

    assert [hit.piece for hit in result.hits] == ["snare", "kick"]  # sorted by time
    assert result.source_stems["kick"].endswith("kick.wav")
