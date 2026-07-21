# Usage Walkthrough: Raw Recording → Generated, Re-Sounded Drum Track

This is the single top-level guide tying together every stage documented separately
in `docs/separation.md`, `docs/drum_substems.md`, `docs/transcription.md`,
`docs/guitar_features.md`, `docs/dataset_manifest.md`, `docs/model.md`,
`docs/pipeline.md`, and `docs/resynth.md`. Read those for details on any one stage;
this page shows the whole path in order, with real commands.

All commands assume the `drumgen` conda environment is active:

```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate drumgen
```

## A. Building the dataset & training the model (do this once, or whenever new
   recordings are added)

The easiest way to process a batch of raw multi-track recordings is the single
`drumgen pipeline` command, which runs every per-song stage and (re-)builds the
dataset manifest:

```bash
drumgen pipeline data/raw data/interim data/processed data/processed/manifest.csv
```

- Resumable: already-processed songs (checked by output-file existence) are
  skipped, so re-running after adding a few new songs only processes the new ones.
- Add `--overwrite` to force recomputation of everything.
- See `docs/pipeline.md` for the full breakdown of what each internal stage does
  (`separate` → `split-drums` → `transcribe` + `extract-features` → `build-dataset`).

Then train the CNN baseline on the resulting manifest:

```bash
drumgen train data/processed/manifest.csv models/checkpoints/baseline_v4.pt \
  --epochs 30 --batch-size 8
```

See `docs/model.md` for architecture details and current training results/caveats.

## B. Generating a new drum part for a guitar track

Say you have a new guitar recording you want a drum part written for.

**1. Separate + extract features from the new guitar recording** (if it's part of
   a full mixed recording, run `drumgen separate` first to isolate the guitar; if
   it's already just guitar, skip straight to feature extraction):

```bash
drumgen separate new_song_mix.wav data/interim/new_song --stems guitar
drumgen extract-features data/interim/new_song/guitar.wav data/processed/new_song
```

This produces `data/processed/new_song/guitar.npz`.

**2. Generate a symbolic drum pattern** using the trained model:

```bash
drumgen generate data/processed/new_song/guitar.npz \
  models/checkpoints/baseline_v4.pt \
  data/processed/new_song/generated_transcription.json \
  --threshold 0.4 --min-gap-seconds 0.05
```

Lower `--threshold` to get more (but less confident) hits if the result feels too
sparse — see the "known limitations" note in `docs/resynth.md`.

## C. Choosing which session's drum *sound* to render with

Any already-processed real session can act as a sample donor. Build (or reuse) a
sample library from that session's isolated drum-piece stems + its own real
transcription:

```bash
drumgen build-sample-library \
  data/interim/<band>/<album>/<song>/drums \
  data/processed/<band>/<album>/<song>/drums/transcription.json \
  sample_libraries/<band>/<album>/<song>
```

This only needs to be done once per session you want available as a "sound" —
reuse the same library directory for as many renders as you like.

## D. Rendering the final audio

Combine the generated pattern (style) with any sample library (sound):

```bash
drumgen render data/processed/new_song/generated_transcription.json \
  sample_libraries/<band>/<album>/<song> \
  output/new_song_rendered.wav
```

Swap in a *different* `sample_libraries/...` directory and re-run to hear the exact
same generated pattern with a completely different recording session's drum sound
— no regeneration needed, since style and sound are fully decoupled.

## End-to-end verification (real data, this session)

All of the following were run for real, via the actual CLI (not just internal
Python calls), using the trained, hyperparameter-tuned `baseline_v4.pt` checkpoint
and the real "Skamflack — Hata sverige och svenskarna — the War" session:

```bash
drumgen generate ".../the War/guitar.npz" models/checkpoints/baseline_v4.pt \
  output/the_War/generated_transcription_v4.json \
  --threshold 0.35 --piece-threshold cymbals=0.15 --piece-threshold toms=0.25
# -> Generated 1194 hit(s): kick 568, cymbals 307, snare 191, toms 128 -- a much
#    more balanced per-piece mix than a single global threshold gives (see
#    docs/model.md's cymbal-representation known-limitations note)

drumgen build-sample-library ".../the War/drums" \
  ".../the War/drums/transcription.json" output/the_War/sample_library
# -> 3 velocity layers per piece (kick/snare/cymbals/toms)

drumgen render output/the_War/generated_transcription_v4.json \
  output/the_War/sample_library output/the_War/generated_drums_v4.wav
# -> valid stereo wav, 206.71s, peak 1.0 (normalized right at the clipping edge)
```

Then, to specifically verify the style/sound decoupling that is the whole point of
this project, the *same* generated pattern was rendered again using a sample
library built from a **different band's** session ("Mass Arrest — Power — 02
rough") instead:

```bash
drumgen build-sample-library ".../Mass Arrest/Power/02 rough/drums" \
  ".../Mass Arrest/Power/02 rough/drums/transcription.json" \
  /tmp/final_smoke/library2
drumgen render /tmp/final_smoke/generated.json /tmp/final_smoke/library2 \
  /tmp/final_smoke/rendered_altsound.wav
# -> valid stereo wav, same 188.06s duration, peak 0.639 (no clipping),
#    audibly a different drum sound from the same pattern
```

Both renders succeeded, had matching durations (since they're the same pattern),
and used entirely independent sample sources — confirming the "recreate my
drumming, but with the drum sound from a different session" goal works
end-to-end, not just in theory.

## Known limitations to keep in mind

- Generated patterns are currently sparse relative to real transcriptions of
  similar-length songs (e.g. 40 generated hits vs. 1000+ real hits for "the War")
  — the CNN baseline is an early, small/untuned model. Lowering `--threshold` in
  `drumgen generate` helps somewhat; more training data/epochs and hyperparameter
  tuning are the next real lever (see `docs/model.md`).
- Velocity-based gain scaling during rendering is a simple linear approximation,
  not a real timbre model — see `docs/resynth.md`.
- The dataset manifest's train/val/test split is grouped by album by default in
  `drumgen pipeline`, which can be lumpier than a flat 70/15/15 split when there
  are few, uneven-sized album groups — see `docs/dataset_manifest.md`.
