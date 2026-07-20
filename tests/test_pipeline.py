"""Tests for drum_generator.pipeline (run_full_pipeline orchestration).

Uses lightweight fake separator/extractor/transcriber stand-ins (injected via the
optional parameters on `run_full_pipeline`) so this test doesn't load any real ML
models or touch the GPU -- it only exercises the orchestration logic (looping,
skip-if-exists, per-song error isolation, manifest building).
"""

from __future__ import annotations

from pathlib import Path

from drum_generator.features import GuitarFeatures
from drum_generator.pipeline import run_full_pipeline
from drum_generator.separation import DrumSubstemResult, SeparationResult
from drum_generator.transcription import DrumHit, DrumTranscription


class FakeInstrumentSeparator:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def separate(self, audio_path, output_dir, stems=None, overwrite=False):
        self.calls.append(Path(audio_path))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem_paths = {}
        for name in stems or ["drums", "guitar"]:
            path = output_dir / f"{name}.wav"
            path.write_bytes(b"fake wav")
            stem_paths[name] = path
        return SeparationResult(Path(audio_path), output_dir, stem_paths)


class FakeDrumSubstemSeparator:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def separate(self, audio_path, output_dir, stems=None, overwrite=False):
        self.calls.append(Path(audio_path))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem_paths = {}
        for name in stems or ["kick", "snare", "cymbals", "toms"]:
            path = output_dir / f"{name}.wav"
            path.write_bytes(b"fake wav")
            stem_paths[name] = path
        return DrumSubstemResult(Path(audio_path), output_dir, stem_paths)


class FakeGuitarFeatureExtractor:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def extract(self, audio_path) -> GuitarFeatures:
        self.calls.append(Path(audio_path))
        import numpy as np

        return GuitarFeatures(
            sample_rate=22050,
            hop_length=512,
            duration=10.0,
            mel_spectrogram=np.zeros((4, 20)),
            chroma=np.zeros((12, 20)),
            onset_envelope=np.zeros(20),
            tempo=120.0,
            beat_times=np.array([0.5, 1.0]),
        )


class FakeDrumTranscriber:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, stem_paths) -> DrumTranscription:
        self.calls.append(dict(stem_paths))
        return DrumTranscription(
            hits=[DrumHit(piece="kick", time=0.1, velocity=0.8)],
            source_stems={k: str(v) for k, v in stem_paths.items()},
        )


class FailingInstrumentSeparator(FakeInstrumentSeparator):
    def separate(self, audio_path, output_dir, stems=None, overwrite=False):
        if "bad" in str(audio_path):
            raise RuntimeError("boom")
        return super().separate(audio_path, output_dir, stems=stems, overwrite=overwrite)


def _make_raw_song(raw_root: Path, band: str, album: str, song: str) -> Path:
    path = raw_root / band / album / f"{song}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake raw audio")
    return path


def test_run_full_pipeline_processes_all_songs_and_writes_manifest(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    _make_raw_song(raw_root, "BandA", "Album1", "song1")
    _make_raw_song(raw_root, "BandB", "Album1", "song2")

    summary = run_full_pipeline(
        raw_root,
        tmp_path / "interim",
        tmp_path / "processed",
        tmp_path / "manifest.csv",
        instrument_separator=FakeInstrumentSeparator(),
        drum_substem_separator=FakeDrumSubstemSeparator(),
        feature_extractor=FakeGuitarFeatureExtractor(),
        transcriber=FakeDrumTranscriber(),
    )

    assert len(summary.results) == 2
    assert len(summary.succeeded) == 2
    assert len(summary.failed) == 0
    assert (tmp_path / "manifest.csv").exists()
    assert (tmp_path / "processed" / "BandA" / "Album1" / "song1" / "guitar.npz").exists()
    assert (
        tmp_path / "processed" / "BandA" / "Album1" / "song1" / "drums" / "transcription.json"
    ).exists()


def test_run_full_pipeline_isolates_per_song_failures(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    _make_raw_song(raw_root, "BandA", "Album1", "good_song")
    _make_raw_song(raw_root, "BandA", "Album1", "bad_song")

    summary = run_full_pipeline(
        raw_root,
        tmp_path / "interim",
        tmp_path / "processed",
        tmp_path / "manifest.csv",
        instrument_separator=FailingInstrumentSeparator(),
        drum_substem_separator=FakeDrumSubstemSeparator(),
        feature_extractor=FakeGuitarFeatureExtractor(),
        transcriber=FakeDrumTranscriber(),
    )

    assert len(summary.results) == 2
    assert len(summary.succeeded) == 1
    assert len(summary.failed) == 1
    assert "bad_song" in str(summary.failed[0].raw_path)
    # The good song should still have been fully processed despite the other failing.
    assert (tmp_path / "processed" / "BandA" / "Album1" / "good_song" / "guitar.npz").exists()


def test_run_full_pipeline_skips_existing_outputs_without_overwrite(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    _make_raw_song(raw_root, "BandA", "Album1", "song1")

    separator = FakeInstrumentSeparator()
    extractor = FakeGuitarFeatureExtractor()
    transcriber = FakeDrumTranscriber()

    for _ in range(2):
        run_full_pipeline(
            raw_root,
            tmp_path / "interim",
            tmp_path / "processed",
            tmp_path / "manifest.csv",
            instrument_separator=separator,
            drum_substem_separator=FakeDrumSubstemSeparator(),
            feature_extractor=extractor,
            transcriber=transcriber,
        )

    # Guitar features + transcription are only (re)computed once across both runs since
    # their outputs already exist on the second pass.
    assert len(extractor.calls) == 1
    assert len(transcriber.calls) == 1
    # The (fake) instrument separator itself is always invoked -- overwrite skipping for
    # instrument separation is handled inside the real InstrumentSeparator, not tested here.
    assert len(separator.calls) == 2
