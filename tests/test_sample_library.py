"""Tests for drum_generator.resynth.sample_library."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from drum_generator.resynth.sample_library import DrumSampleLibrary, build_sample_library
from drum_generator.transcription import DrumHit, DrumTranscription


def _write_stem(path: Path, duration: float = 2.0, sample_rate: int = 8000) -> None:
    rng = np.random.default_rng(0)
    y = rng.standard_normal(int(duration * sample_rate)).astype(np.float32) * 0.1
    sf.write(path, y, sample_rate)


def _make_transcription() -> DrumTranscription:
    hits = [
        DrumHit(piece="kick", time=0.1, velocity=0.2),
        DrumHit(piece="kick", time=0.5, velocity=0.5),
        DrumHit(piece="kick", time=0.9, velocity=0.9),
        DrumHit(piece="snare", time=0.3, velocity=0.6),
    ]
    return DrumTranscription(hits=hits, source_stems={})


def test_build_sample_library_creates_velocity_layers_per_piece(tmp_path: Path) -> None:
    kick_path = tmp_path / "kick.wav"
    snare_path = tmp_path / "snare.wav"
    _write_stem(kick_path)
    _write_stem(snare_path)

    library = build_sample_library(
        {"kick": kick_path, "snare": snare_path},
        _make_transcription(),
        n_velocity_layers=3,
    )

    assert set(library.samples.keys()) == {"kick", "snare"}
    assert len(library.samples["kick"]) == 3
    # Only 1 snare hit exists, so every velocity layer picks that same one hit --
    # still yields 3 layers (possibly with duplicate velocities), never crashes.
    assert len(library.samples["snare"]) == 3


def test_build_sample_library_skips_pieces_with_no_hits(tmp_path: Path) -> None:
    kick_path = tmp_path / "kick.wav"
    toms_path = tmp_path / "toms.wav"
    _write_stem(kick_path)
    _write_stem(toms_path)

    library = build_sample_library(
        {"kick": kick_path, "toms": toms_path},  # no "toms" hits in the transcription
        _make_transcription(),
    )

    assert "kick" in library.samples
    assert "toms" not in library.samples


def test_sample_library_pick_returns_closest_velocity_match(tmp_path: Path) -> None:
    kick_path = tmp_path / "kick.wav"
    _write_stem(kick_path)

    library = build_sample_library({"kick": kick_path}, _make_transcription(), n_velocity_layers=3)

    picked = library.pick("kick", velocity=0.85)
    assert picked is not None
    assert abs(picked.velocity - 0.9) < 0.2  # should pick the loud layer


def test_sample_library_pick_returns_none_for_unknown_piece(tmp_path: Path) -> None:
    kick_path = tmp_path / "kick.wav"
    _write_stem(kick_path)
    library = build_sample_library({"kick": kick_path}, _make_transcription())

    assert library.pick("cymbals", velocity=0.5) is None


def test_sample_library_save_and_load_roundtrip(tmp_path: Path) -> None:
    kick_path = tmp_path / "kick.wav"
    _write_stem(kick_path)
    library = build_sample_library({"kick": kick_path}, _make_transcription(), n_velocity_layers=2)

    save_dir = tmp_path / "library"
    library.save(save_dir)
    loaded = DrumSampleLibrary.load(save_dir)

    assert loaded.sample_rate == library.sample_rate
    assert set(loaded.samples.keys()) == set(library.samples.keys())
    assert len(loaded.samples["kick"]) == len(library.samples["kick"])
    for original, reloaded in zip(library.samples["kick"], loaded.samples["kick"]):
        assert abs(original.velocity - reloaded.velocity) < 1e-6
        assert reloaded.audio.shape[-1] == original.audio.shape[-1]
