"""Drum sub-stem splitting: an isolated `drums` stem -> kick/snare/cymbals/toms.

Wraps a **pretrained**, community-trained Hybrid Demucs model ("drumsep" by inagoy,
2022 — https://github.com/inagoy/drumsep, MIT licensed, from the thesis "Separación de
fuentes en grabaciones de batería mediante aprendizaje automático"). We do not train
this part ourselves, same as `drum_generator.separation.demucs_separator`.

Known limitation: this model produces 4 sources, not 5 — hi-hat is not separated as
its own stem and ends up folded into `cymbals`. Treated as a documented v1 limitation
(see docs/drum_substems.md); a dedicated hi-hat split can be revisited later (e.g. a
fine-tuned model, or a spectral/heuristic post-split of `cymbals`).
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from demucs.apply import apply_model
from demucs.audio import AudioFile, save_audio
from demucs.pretrained import get_model

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "49469ca8"
# models/ lives at the repo root, three levels above this file
# (src/drum_generator/separation/drum_substems.py).
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "drumsep"
MODEL_GDRIVE_ID = "1-Dm666ScPkg8Gt2-lK3Ua0xOudWHZBGC"

# The drumsep model's native (Spanish) source names -> friendly English stem names
# used throughout the rest of this project.
SOURCE_NAME_MAP = {
    "bombo": "kick",
    "redoblante": "snare",
    "platillos": "cymbals",
    "toms": "toms",
}


@dataclass
class DrumSubstemResult:
    """Paths to the separated drum sub-stem files produced for one drum stem."""

    source_path: Path
    output_dir: Path
    stems: dict[str, Path]


def ensure_model_downloaded(
    model_dir: Path = DEFAULT_MODEL_DIR, model_name: str = DEFAULT_MODEL_NAME
) -> Path:
    """Download the drumsep checkpoint into `model_dir` if not already present.

    The checkpoint (~160MB) is hosted on Google Drive by the model author; we don't
    redistribute it. Requires the `gdown` package.
    """
    checkpoint_path = model_dir / f"{model_name}.th"
    if checkpoint_path.exists():
        return checkpoint_path

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "gdown is required to auto-download the drumsep model checkpoint the "
            "first time it's used. Install it with `pip install gdown`, or place the "
            f"checkpoint manually at {checkpoint_path} "
            "(see https://github.com/inagoy/drumsep)."
        ) from exc

    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading drumsep model checkpoint to %s (one-time, ~160MB)", checkpoint_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / f"{model_name}.th"
        gdown.download(id=MODEL_GDRIVE_ID, output=str(tmp_path), quiet=False)
        shutil.move(str(tmp_path), checkpoint_path)
    return checkpoint_path


class DrumSubstemSeparator:
    """Splits an isolated drum stem into kick/snare/cymbals/toms sub-stems.

    Example:
        >>> separator = DrumSubstemSeparator()
        >>> result = separator.separate(Path("drums.wav"), Path("out/song"))
        >>> result.stems["kick"]
        PosixPath('out/song/kick.wav')
    """

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        shifts: int = 1,
        overlap: float = 0.25,
        segment: float | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.shifts = shifts
        self.overlap = overlap
        self.segment = segment

        ensure_model_downloaded(self.model_dir, self.model_name)

        logger.info("Loading drumsep model '%s' onto %s", model_name, self.device)
        self.model = get_model(model_name, repo=self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        self.sample_rate = self.model.samplerate
        self.audio_channels = self.model.audio_channels
        self.native_sources: list[str] = list(self.model.sources)
        self.sources: list[str] = [SOURCE_NAME_MAP.get(s, s) for s in self.native_sources]

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        stems: list[str] | None = None,
        overwrite: bool = False,
    ) -> DrumSubstemResult:
        """Separate a single isolated drum stem into kick/snare/cymbals/toms.

        Args:
            audio_path: Path to the isolated drum audio (e.g. the `drums.wav` produced
                by `drum_generator.separation.InstrumentSeparator`).
            output_dir: Directory to write `<stem>.wav` files into (created if needed).
            stems: Subset of friendly stem names to keep (default: all of kick/snare/
                cymbals/toms). The model still separates all sources internally in one
                pass; unrequested stems are just not written to disk.
            overwrite: If False (default) and all requested stem files already exist,
                separation is skipped and the existing files are returned.

        Returns:
            DrumSubstemResult with paths to each written stem file.
        """
        audio_path = Path(audio_path)
        output_dir = Path(output_dir)
        wanted_stems = stems or self.sources
        unknown = set(wanted_stems) - set(self.sources)
        if unknown:
            raise ValueError(
                f"Unknown drum sub-stem(s) {sorted(unknown)}; available stems are "
                f"{self.sources}"
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        stem_paths = {name: output_dir / f"{name}.wav" for name in wanted_stems}

        if not overwrite and all(p.exists() for p in stem_paths.values()):
            logger.info("All requested drum sub-stems already exist for %s, skipping", audio_path)
            return DrumSubstemResult(audio_path, output_dir, stem_paths)

        logger.info("Splitting drum stem %s -> %s", audio_path, output_dir)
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

        friendly_to_index = {
            SOURCE_NAME_MAP.get(name, name): index for index, name in enumerate(self.native_sources)
        }
        for name, path in stem_paths.items():
            index = friendly_to_index[name]
            save_audio(sources[index].cpu(), path, samplerate=self.sample_rate)

        return DrumSubstemResult(audio_path, output_dir, stem_paths)

    def _load_audio(self, audio_path: Path) -> torch.Tensor:
        wav = AudioFile(audio_path).read(
            streams=0, samplerate=self.sample_rate, channels=self.audio_channels
        )
        return wav
