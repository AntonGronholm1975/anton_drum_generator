# Dataset Manifest

Location: `src/drum_generator/dataset/`

## What it does

Scans `data/processed/` for songs that have **both**:
- `<band>/<album>/<song>/guitar.npz` (from [guitar feature extraction](guitar_features.md))
- `<band>/<album>/<song>/drums/transcription.json` (from [drum transcription](transcription.md))

...and builds one manifest row per usable training example, with a deterministic
train/val/test split assignment. This is what the (not yet built) training loop will
read to know which examples exist and which split each belongs to.

## Usage

### CLI

```bash
drumgen build-dataset data/processed data/processed/manifest.csv
```

Options:
- `--val-fraction` / `--test-fraction` (default 0.15 / 0.15)
- `--group-by {song,album,band}` (default `song`) — see below
- `--seed` (default 42) — controls the deterministic split hash

### Python API

```python
from drum_generator.dataset import build_manifest, assign_splits, save_manifest

entries = build_manifest("data/processed")
assign_splits(entries, group_by="album")
save_manifest(entries, "data/processed/manifest.csv")
```

## Split assignment

Splitting is **deterministic**: each group (song/album/band, depending on
`--group-by`) is hashed together with the seed into a stable value in `[0, 1)`, which
decides train/val/test membership. This means:
- Re-running with the same data and seed always reproduces the same split.
- Adding new songs later doesn't reshuffle existing songs' split assignments.
- Grouping by `album` or `band` keeps all songs from the same recording
  session/band together in one split — avoids leaking a very similar drum
  sound/performance style between train and val/test.

**With fewer than 3 distinct groups** (e.g. right now, with just one song), there
isn't enough data to meaningfully divide into three splits — everything is assigned
to `train` and a warning is logged. This is expected and not an error; add more
songs/albums over time and re-run `build-dataset` to get real val/test splits.

## Manifest format (`manifest.csv`)

| column | meaning |
|---|---|
| `band`, `album`, `song` | metadata parsed from the `data/processed/<band>/<album>/<song>/` path |
| `guitar_features_path` | path to that song's `guitar.npz` |
| `transcription_path` | path to that song's `drums/transcription.json` |
| `duration` | song duration in seconds (from the guitar features) |
| `tempo` | estimated BPM (from the guitar features) |
| `num_hits` | total drum hit count across all pieces (from the transcription) |
| `split` | `train` / `val` / `test` |
