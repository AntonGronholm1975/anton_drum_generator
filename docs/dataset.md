# Dataset layout

All real audio lives under the gitignored `data/` directory (never committed) and is
organized by **band → album → song**, so metadata about where a recording came from is
always recoverable from its path — this is what lets resynthesis later filter drum
samples by recording session.

```
data/
  raw/                          # original mixed stereo recordings, exactly as recorded
    <band>/
      <album>/
        <song>.wav
  interim/                      # intermediate pipeline outputs (mirrors raw/ structure)
    <band>/<album>/<song>/
      drums.wav, bass.wav, ...  # Demucs instrument stems
      kick.wav, snare.wav, ...  # drum sub-stem split (once implemented)
  processed/                    # final training-ready artifacts (features, transcriptions)
    <band>/<album>/<song>/
  sample_libraries/             # per-session drum hit samples, used at resynthesis time
    <band>/<album>/
```

Example, for the first song being added:

```
data/raw/Skamflack/Hata sverige och svenskarna/<song file>.wav
```

## Running separation on this layout

`drumgen separate` accepts a directory and recurses into it, mirroring the band/album
subfolder structure into the output directory (so filenames don't collide across
albums):

```bash
drumgen separate data/raw data/interim
# -> data/interim/Skamflack/Hata sverige och svenskarna/<song>/drums.wav, bass.wav, ...
```

## Adding more bands/albums later

Just add more `data/raw/<band>/<album>/<song>.wav` files — no code changes needed.
`data/` is gitignored, so these files stay local only; only the folder structure and
this convention are documented/committed.
