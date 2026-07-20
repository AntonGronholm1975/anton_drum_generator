"""Dataset manifest building: ties guitar features (input) + drum transcriptions
(label) + band/album/song metadata together into one table of trainable examples,
with a deterministic train/val/test split assignment.

A "song" is considered a usable dataset entry once it has both:
    <processed_root>/<band>/<album>/<song>/guitar.npz
    <processed_root>/<band>/<album>/<song>/drums/transcription.json

(the outputs of `drumgen extract-features` and `drumgen transcribe` respectively,
following the band/album/song convention in docs/dataset.md).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from drum_generator.features import GuitarFeatures

logger = logging.getLogger(__name__)

DEFAULT_VAL_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15
VALID_GROUP_BY = ("song", "album", "band")


@dataclass
class DatasetEntry:
    """One (guitar features, drum transcription) training example."""

    band: str
    album: str
    song: str
    guitar_features_path: str
    transcription_path: str
    duration: float
    tempo: float
    num_hits: int
    split: str = "unassigned"


def _group_key(entry: DatasetEntry, group_by: str) -> str:
    if group_by == "band":
        return entry.band
    if group_by == "album":
        return f"{entry.band}/{entry.album}"
    if group_by == "song":
        return f"{entry.band}/{entry.album}/{entry.song}"
    raise ValueError(f"group_by must be one of {VALID_GROUP_BY}, got {group_by!r}")


def _stable_unit_interval(key: str, seed: int) -> float:
    """Deterministically map a string key to a value in [0, 1), seeded."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(digest[:16], 16) / 0xFFFFFFFFFFFFFFFF


def build_manifest(processed_root: Path) -> list[DatasetEntry]:
    """Scan `processed_root` for songs with both guitar features and a transcription."""
    processed_root = Path(processed_root)
    entries: list[DatasetEntry] = []

    for guitar_path in sorted(processed_root.rglob("guitar.npz")):
        song_dir = guitar_path.parent
        transcription_path = song_dir / "drums" / "transcription.json"
        if not transcription_path.exists():
            logger.warning(
                "Skipping %s: no transcription found at %s", song_dir, transcription_path
            )
            continue

        relative_parts = song_dir.relative_to(processed_root).parts
        if len(relative_parts) < 3:
            logger.warning(
                "Skipping %s: expected <band>/<album>/<song> structure relative to %s",
                song_dir,
                processed_root,
            )
            continue
        band, album = relative_parts[0], relative_parts[1]
        song = "/".join(relative_parts[2:])

        features = GuitarFeatures.load_npz(guitar_path)
        hits = json.loads(transcription_path.read_text()).get("hits", [])

        entries.append(
            DatasetEntry(
                band=band,
                album=album,
                song=song,
                guitar_features_path=str(guitar_path),
                transcription_path=str(transcription_path),
                duration=features.duration,
                tempo=features.tempo,
                num_hits=len(hits),
            )
        )

    return entries


def assign_splits(
    entries: list[DatasetEntry],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    group_by: str = "song",
    seed: int = 42,
) -> list[DatasetEntry]:
    """Assign each entry a train/val/test split, in place, and return `entries`.

    Splitting is grouped by `group_by` (default: "song") and deterministic (hash of
    the group key + seed) so that re-running with the same data and seed always
    produces the same split, and adding new songs/albums doesn't reshuffle existing
    assignments. Grouping by "album" or "band" keeps all songs from the same
    recording session/band together in one split, avoiding train/val leakage of a
    very similar drum sound or performance style.
    """
    if group_by not in VALID_GROUP_BY:
        raise ValueError(f"group_by must be one of {VALID_GROUP_BY}, got {group_by!r}")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1.0")

    groups = sorted({_group_key(entry, group_by) for entry in entries})
    if len(groups) < 3 and groups:
        logger.warning(
            "Only %d distinct %s group(s) found — not enough to meaningfully split "
            "into train/val/test. Assigning everything to 'train' until more data is "
            "added.",
            len(groups),
            group_by,
        )
        for entry in entries:
            entry.split = "train"
        return entries

    for entry in entries:
        key = _group_key(entry, group_by)
        position = _stable_unit_interval(key, seed)
        if position < test_fraction:
            entry.split = "test"
        elif position < test_fraction + val_fraction:
            entry.split = "val"
        else:
            entry.split = "train"

    return entries


def save_manifest(entries: list[DatasetEntry], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(entry) for entry in entries])
    df.to_csv(path, index=False)


def load_manifest(path: Path) -> list[DatasetEntry]:
    df = pd.read_csv(Path(path))
    return [DatasetEntry(**row) for row in df.to_dict(orient="records")]


__all__ = [
    "DatasetEntry",
    "build_manifest",
    "assign_splits",
    "save_manifest",
    "load_manifest",
    "DEFAULT_VAL_FRACTION",
    "DEFAULT_TEST_FRACTION",
    "VALID_GROUP_BY",
]
