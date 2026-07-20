"""Instrument source separation using pretrained Demucs models.

This module wraps Demucs (a pretrained deep-learning source separator — we do NOT
train this part ourselves) to split a mixed stereo recording into per-instrument
stems. We use the 6-source model (`htdemucs_6s`), which separates:

    drums, bass, other, vocals, guitar, piano

`guitar` being a first-class stem (rather than lumped into `other`) is exactly what
the drum_generator training pipeline needs: guitar audio is the conditioning input,
and the drums stem (further split by drum_generator.separation.drum_substems) is the
training label.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from demucs.apply import apply_model
from demucs.audio import AudioFile, save_audio
from demucs.pretrained import get_model

logger = logging.getLogger(__name__)

# htdemucs_6s is the only bundled Demucs model that separates guitar/piano as their
# own stems; the default 4-source models (htdemucs, htdemucs_ft) fold guitar into
# "other". See https://github.com/facebookresearch/demucs for details.
DEFAULT_MODEL_NAME = "htdemucs_6s"


@dataclass
class SeparationResult:
    """Paths to the separated stem files produced for one input recording."""

    source_path: Path
    output_dir: Path
    stems: dict[str, Path]


class InstrumentSeparator:
    """Splits mixed recordings into per-instrument stems via a pretrained Demucs model.

    Example:
        >>> separator = InstrumentSeparator()
        >>> result = separator.separate(Path("song.wav"), Path("out/song"))
        >>> result.stems["drums"]
        PosixPath('out/song/drums.wav')
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        shifts: int = 1,
        overlap: float = 0.25,
        segment: float | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.shifts = shifts
        self.overlap = overlap
        self.segment = segment

        logger.info("Loading Demucs model '%s' onto %s", model_name, self.device)
        self.model = get_model(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.sample_rate = self.model.samplerate
        self.audio_channels = self.model.audio_channels
        self.sources: list[str] = list(self.model.sources)

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        stems: list[str] | None = None,
        overwrite: bool = False,
    ) -> SeparationResult:
        """Separate a single mixed recording into stems.

        Args:
            audio_path: Path to the mixed input recording (any format ffmpeg reads).
            output_dir: Directory to write `<stem>.wav` files into (created if needed).
            stems: Subset of stems to keep (default: all stems the model produces,
                e.g. drums/bass/other/vocals/guitar/piano). Unrequested stems are
                still computed (Demucs separates all sources in one pass) but not
                written to disk.
            overwrite: If False (default) and all requested stem files already exist,
                separation is skipped and the existing files are returned.

        Returns:
            SeparationResult with paths to each written stem file.
        """
        audio_path = Path(audio_path)
        output_dir = Path(output_dir)
        wanted_stems = stems or self.sources
        unknown = set(wanted_stems) - set(self.sources)
        if unknown:
            raise ValueError(
                f"Unknown stem(s) {sorted(unknown)} for model '{self.model_name}'; "
                f"available stems are {self.sources}"
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        stem_paths = {name: output_dir / f"{name}.wav" for name in wanted_stems}

        if not overwrite and all(p.exists() for p in stem_paths.values()):
            logger.info("All requested stems already exist for %s, skipping", audio_path)
            return SeparationResult(audio_path, output_dir, stem_paths)

        logger.info("Separating %s -> %s", audio_path, output_dir)
        wav = self._load_audio(audio_path)

        with torch.no_grad():
            sources = apply_model(
                self.model,
                wav[None],
                shifts=self.shifts,
                split=True,
                overlap=self.overlap,
                segment=self.segment,
                device=self.device,
                progress=True,
            )[0]

        for name, path in stem_paths.items():
            index = self.sources.index(name)
            save_audio(sources[index].cpu(), path, samplerate=self.sample_rate)

        return SeparationResult(audio_path, output_dir, stem_paths)

    def separate_batch(
        self,
        audio_paths: list[Path],
        output_root: Path,
        stems: list[str] | None = None,
        overwrite: bool = False,
    ) -> list[SeparationResult]:
        """Separate many recordings, one subdirectory per input file (by stem name)."""
        results = []
        for audio_path in audio_paths:
            audio_path = Path(audio_path)
            track_dir = Path(output_root) / audio_path.stem
            results.append(self.separate(audio_path, track_dir, stems=stems, overwrite=overwrite))
        return results

    def _load_audio(self, audio_path: Path) -> torch.Tensor:
        wav = AudioFile(audio_path).read(
            streams=0, samplerate=self.sample_rate, channels=self.audio_channels
        )
        return wav
