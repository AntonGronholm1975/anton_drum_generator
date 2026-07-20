"""End-to-end batch pipeline: raw recordings -> trainable dataset manifest.

Ties together every existing pipeline stage
(separate -> split-drums -> transcribe + extract-features -> build-dataset)
so many songs can be processed in one call, with:

- **Per-song error isolation**: an exception on one track (corrupt file, oddly short
  clip, etc.) is logged and that track is skipped, without aborting the whole batch.
- **Resumability**: every stage already skips work if its output exists (unless
  ``overwrite=True``), so re-running this on a partially-completed batch (e.g. after a
  crash, or after dropping in new songs) only does the missing work.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from drum_generator.cli.separate import discover_audio_files, track_output_dir
from drum_generator.dataset import (
    DEFAULT_TEST_FRACTION,
    DEFAULT_VAL_FRACTION,
    assign_splits,
    build_manifest,
    save_manifest,
)
from drum_generator.features import GuitarFeatureExtractor
from drum_generator.separation import DrumSubstemSeparator, InstrumentSeparator
from drum_generator.transcription import DrumTranscriber

logger = logging.getLogger(__name__)


@dataclass
class SongResult:
    """Outcome of running one raw track through the pipeline."""

    raw_path: Path
    stage: str  # furthest stage reached: separate/split-drums/transcribe/features/done
    error: str | None = None


@dataclass
class PipelineSummary:
    results: list[SongResult] = field(default_factory=list)

    @property
    def succeeded(self) -> list[SongResult]:
        return [r for r in self.results if r.error is None]

    @property
    def failed(self) -> list[SongResult]:
        return [r for r in self.results if r.error is not None]


def run_full_pipeline(
    raw_root: Path,
    interim_root: Path,
    processed_root: Path,
    manifest_path: Path,
    *,
    device: str | None = None,
    midi: bool = False,
    overwrite: bool = False,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    group_by: str = "album",
    seed: int = 42,
    instrument_separator: InstrumentSeparator | None = None,
    drum_substem_separator: DrumSubstemSeparator | None = None,
    feature_extractor: GuitarFeatureExtractor | None = None,
    transcriber: DrumTranscriber | None = None,
) -> PipelineSummary:
    """Run every raw track under `raw_root` through the full pipeline.

    Only the `drums` and `guitar` stems are kept from instrument separation (the
    other stems -- bass/vocals/other/piano -- aren't needed downstream and would
    otherwise multiply disk usage for no benefit); the model still separates all
    sources internally in one pass, so this doesn't save compute, just disk space.

    The four `*_separator`/`*_extractor`/`transcriber` parameters are normally left as
    `None` (real implementations are constructed automatically) -- they exist mainly
    so tests can inject lightweight fakes without loading real ML models.
    """
    raw_root = Path(raw_root)
    interim_root = Path(interim_root)
    processed_root = Path(processed_root)
    manifest_path = Path(manifest_path)

    raw_files = discover_audio_files(raw_root)
    if not raw_files:
        raise SystemExit(f"No audio files found under {raw_root}")
    logger.info("Found %d raw track(s) to process", len(raw_files))

    instrument_separator = instrument_separator or InstrumentSeparator(device=device)
    drum_substem_separator = drum_substem_separator or DrumSubstemSeparator(device=device)
    feature_extractor = feature_extractor or GuitarFeatureExtractor()
    transcriber = transcriber or DrumTranscriber()

    summary = PipelineSummary()

    for index, raw_path in enumerate(raw_files, start=1):
        result = SongResult(raw_path=raw_path, stage="start")
        logger.info("[%d/%d] Processing %s", index, len(raw_files), raw_path)
        try:
            song_interim_dir = track_output_dir(raw_path, raw_root, interim_root)
            song_processed_dir = track_output_dir(raw_path, raw_root, processed_root)

            separation = instrument_separator.separate(
                raw_path, song_interim_dir, stems=["drums", "guitar"], overwrite=overwrite
            )
            result.stage = "separate"

            drums_wav = separation.stems.get("drums")
            guitar_wav = separation.stems.get("guitar")

            if drums_wav and drums_wav.exists():
                substems_dir = song_interim_dir / "drums"
                substem_result = drum_substem_separator.separate(
                    drums_wav, substems_dir, overwrite=overwrite
                )
                result.stage = "split-drums"

                transcription_path = song_processed_dir / "drums" / "transcription.json"
                if overwrite or not transcription_path.exists():
                    transcription = transcriber.transcribe(substem_result.stems)
                    transcription.save_json(transcription_path)
                    if midi:
                        transcription.to_midi(transcription_path.with_suffix(".mid"))
                result.stage = "transcribe"

            if guitar_wav and guitar_wav.exists():
                guitar_features_path = song_processed_dir / "guitar.npz"
                if overwrite or not guitar_features_path.exists():
                    features = feature_extractor.extract(guitar_wav)
                    features.save_npz(guitar_features_path)
                result.stage = "features"

            result.stage = "done"
            logger.info("[%d/%d] Done: %s -> %s", index, len(raw_files), raw_path, song_processed_dir)
        except Exception as exc:  # noqa: BLE001 - isolate per-song failures, keep batch going
            result.error = f"{result.stage}: {exc}"
            logger.exception("[%d/%d] Failed processing %s at stage %s", index, len(raw_files), raw_path, result.stage)
        summary.results.append(result)

    entries = build_manifest(processed_root)
    if entries:
        assign_splits(
            entries,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            group_by=group_by,
            seed=seed,
        )
        save_manifest(entries, manifest_path)
        logger.info("Wrote manifest with %d entries to %s", len(entries), manifest_path)
    else:
        logger.warning("No processable (guitar + transcription) pairs found; manifest not written")

    return summary


__all__ = ["SongResult", "PipelineSummary", "run_full_pipeline"]
