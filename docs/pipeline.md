# Full Pipeline (batch)

Location: `src/drum_generator/pipeline.py`, CLI: `src/drum_generator/cli/pipeline.py`

## What it does

Runs every raw recording under a directory through the entire pipeline in one
command, instead of invoking `separate` / `split-drums` / `transcribe` /
`extract-features` / `build-dataset` one stage at a time per song:

```
data/raw/<band>/<album>/<song>.<ext>
        │  InstrumentSeparator (drums + guitar only, to save disk)
        ▼
data/interim/<band>/<album>/<song>/{drums,guitar}.wav
        │  DrumSubstemSeparator (on drums.wav)      GuitarFeatureExtractor (on guitar.wav)
        ▼                                                    ▼
data/interim/.../drums/{kick,snare,cymbals,toms}.wav   data/processed/.../guitar.npz
        │  DrumTranscriber
        ▼
data/processed/.../drums/transcription.json
        │
        ▼ (after every song)
build_manifest + assign_splits -> data/processed/manifest.csv
```

Only the `drums` and `guitar` stems are kept from instrument separation — the
other stems (bass/vocals/other/piano) aren't needed downstream and would
otherwise multiply disk usage for no benefit. The Demucs model still separates
all sources internally in one pass, so this doesn't save compute, just disk.

## Usage

```bash
drumgen pipeline data/raw data/interim data/processed data/processed/manifest.csv
```

Options:
- `--device` (default: cuda if available, else cpu)
- `--midi` — also render a MIDI preview per transcription
- `--overwrite` — recompute every stage even if outputs already exist
- `--val-fraction` / `--test-fraction` (default 0.15 / 0.15)
- `--group-by {song,album,band}` (default `album`, unlike `build-dataset`'s default
  of `song` — grouping by album is a better default for a big batch run so that an
  entire recording session stays together in one split)
- `--seed` (default 42)

## Resumability & error isolation

- **Skip-if-exists**: every stage only recomputes if its output is missing (unless
  `--overwrite`), so re-running this on a partially-completed batch (e.g. after
  adding new songs, or after a crash partway through) only does the missing work.
- **Per-song error isolation**: if one track fails (corrupt file, unreadable format,
  etc.) it's logged and skipped — the rest of the batch keeps going. Failures are
  reported in the final summary printed by the CLI.

## Windows Media Audio (`.wma`) support

Some older recording sessions may only exist as `.wma` files. No conversion step is
needed — Demucs' `AudioFile` loader decodes audio via `ffmpeg` (bundled in the
`drumgen` conda env), which reads `.wma` natively. `.wma` was previously missing
from `drumgen separate`'s file-discovery extension allowlist (a real bug, now
fixed) — it's picked up automatically by this pipeline like any other format.
