# Anton Drum Generator

**Primary goal:** given the guitar (or other backing instrument) tracks of a brand
new song, generate a full drum part that sounds like **Anton actually played it** —
both the pattern/style *and* the drum sound/timbre should be recognizably his,
trained from his own real multi-track recordings with various bands over the years.

Being able to pick *which recording session's* drum sound (kick/snare/hat/tom/cymbal
timbre) to render the result with is a **nice-to-have flexibility**, not the main
requirement — by default, generated drums should just sound like Anton on drums,
using his own real samples. (This is naturally what the pipeline already does if you
render with a sample library built from one of Anton's own sessions — the
session-selection feature described below is an extra option on top of that, not a
prerequisite.)

This is not a raw audio-to-audio GAN. It is a **symbolic transcription + conditioned
generation + sample-based resynthesis** pipeline:

```
mixed stereo recording
       │
       ▼
 ┌───────────────┐   Demucs (pretrained)
 │  separation    │──────────────────────▶ drums / bass / vocals / guitar+other stems
 └───────────────┘
       │
       ▼
 ┌───────────────┐
 │ drum sub-split │──▶ kick / snare / hi-hat / toms / cymbals stems
 └───────────────┘
       │
       ▼
 ┌───────────────┐
 │ transcription  │──▶ symbolic hit events (onset time + velocity per drum piece)  = LABEL
 │   (ADT)        │
 └───────────────┘

 guitar/other stem
       │
       ▼
 ┌───────────────┐
 │   features     │──▶ mel-spec / chroma / onset envelope / tempo grid              = INPUT
 └───────────────┘

  INPUT + LABEL, across many songs/sessions
       │
       ▼
 ┌───────────────┐
 │  CNN model     │──▶ learns guitar features → drum pattern (Anton's "style")
 └───────────────┘
       │
       ▼ (new guitar track, at inference time)
 ┌───────────────┐
 │  CNN model     │──▶ generated drum pattern (symbolic)
 └───────────────┘
       │
       ▼  + chosen recording session's real drum samples ("sound")
 ┌───────────────┐
 │   resynth      │──▶ final generated drum audio
 └───────────────┘
```

Why this design instead of a raw audio GAN? Separating **style** (the CNN-generated
pattern) from **sound** (the audio samples used to render it) is far more tractable
to train with a personal-sized dataset on a single GPU than a raw audio model would
be — and as a side effect, it also happens to make "recreate my drumming, but with
the drum sound from Studio X" possible if you ever want that. But the primary
purpose of the split is tractability, not the session-picking feature itself: by
default, rendering with a sample library built from one of Anton's own sessions is
exactly "generate drums that sound like Anton played them."

## Status

> 📌 **New to this project, or picking it up in a fresh chat session?** Read
> [docs/project_status.md](docs/project_status.md) first — it's a living
> hand-off note covering the clarified primary goal, current state, and what
> matters most to work on next.

- ✅ [Instrument separation](docs/separation.md) — Demucs-based stem splitting (drums/
  bass/vocals/guitar/other/piano) is implemented and tested (`drumgen separate`).
- ✅ [Drum sub-stem splitting](docs/drum_substems.md) — drumsep-based kick/snare/
  cymbals/toms splitting of the `drums` stem is implemented and tested
  (`drumgen split-drums`). Note: hi-hat is folded into `cymbals` (model limitation).
- ✅ [Automatic drum transcription](docs/transcription.md) — per-piece onset detection
  (madmom CNN) + relative velocity estimation, producing symbolic hit events (JSON) and
  an optional MIDI preview, is implemented and tested (`drumgen transcribe`).
- ✅ [Guitar/backing-track feature extraction](docs/guitar_features.md) — mel-
  spectrogram, chroma, onset envelope, and tempo/beat grid extraction is implemented
  and tested (`drumgen extract-features`).
- ✅ [Dataset manifest](docs/dataset_manifest.md) — scans extracted features +
  transcriptions into a manifest CSV with a deterministic train/val/test split
  (`drumgen build-dataset`).
- ✅ [CNN baseline model](docs/model.md) — dilated 1D-CNN mapping guitar features →
  per-drum-piece hit-strength rolls, plus the training loop (`drumgen train`).
  Verified end-to-end on the single available song; meaningful training needs more
  songs (currently in progress).
- ✅ [Full batch pipeline](docs/pipeline.md) — a single `drumgen pipeline` command
  ties every stage together (separate → split-drums → transcribe + extract-features
  → build-dataset) with resumable/skip-if-exists behavior and per-song error
  isolation, for processing many raw recordings at once. Verified on the full real
  dataset: 211 tracks across 7 bands/13 albums processed with zero failures
  (~27GB intermediate data), producing a 210-entry manifest (130 train / 68 val /
  12 test).
- ✅ First real CNN training run — with the full dataset now available, retrained
  the baseline (30 epochs, batch size 8): train_loss=0.0192, val_loss=0.0198. A
  first working sanity-check baseline, not yet a tuned/evaluated final model.
- ✅ Hyperparameter-tuned retraining — added a class-imbalance-aware weighted loss
  (`--pos-weight`), gradient clipping, an LR-plateau scheduler, best-checkpoint
  tracking, and early stopping. Retrained on the full 222-track dataset: early
  stopped at epoch 60/150, train_loss=0.0409, best val_loss=0.0644. This directly
  fixed a real sparsity problem found during generation (the model was
  systematically under-predicting hit-strength due to plain MSE on a mostly-silent
  target) — generated patterns are now comparable in density to real transcriptions
  using the CLI's default threshold, instead of needing an artificially low one.
  See [docs/model.md](docs/model.md) for details.
- ✅ Per-piece loss balancing + per-piece generation thresholds — real drumming has
  far fewer/quieter cymbal and tom hits than kick/snare, so a single flat
  `--pos-weight` still left generated patterns nearly cymbal-free. Added automatic
  per-piece loss weight scaling (`baseline_v4.pt`: kick x0.7, snare x0.8, cymbals
  x1.33, toms x1.75) plus a `drumgen generate --piece-threshold PIECE=THRESHOLD`
  option to independently tune each piece's detection threshold. Together these
  brought "the War"'s generated cymbal count from 84/1220 hits (~7%) up to
  307/1194 (~26%, close to the real ~22% cymbal share of that dataset). Training
  now also supports `--history-path` (writes a loss-curve `.csv` + `.png`) and can
  be run/debugged directly from PyCharm (`src/drum_generator/cli/main.py` has a
  runnable `__main__` guard) — see [docs/model.md](docs/model.md).
- ✅ [Generation + sample-based resynthesis](docs/resynth.md) — `drumgen generate`
  runs the trained CNN on new guitar features to produce a symbolic drum pattern;
  `drumgen build-sample-library` extracts a velocity-layered bank of real one-shot
  drum samples from a chosen recording session; `drumgen render` renders any
  pattern (real or generated) using any session's sample library — completing the
  "generate a drum part, choose which session's drum sound to render it with"
  goal end-to-end. Verified on real data.
- ✅ [End-to-end usage walkthrough](docs/usage.md) — the full path from raw
  recording to a generated, re-sounded drum track, in one place, with real
  commands. Verified end-to-end: generated a pattern from one song's guitar
  track, then rendered it with two *different* bands' sample libraries to
  confirm the drum pattern (style) and drum sound (timbre) are fully decoupled,
  as originally designed.
- 🚧 Everything else — see `docs/` as it is built out, and the project todo list for
  current progress.

## Repository layout

```
src/drum_generator/
  separation/     # Demucs-based instrument + drum sub-stem separation
  transcription/  # Automatic Drum Transcription (audio -> symbolic hit events)
  features/       # Feature extraction for backing-track conditioning (guitar, etc.)
  dataset/        # Dataset manifest building, train/val/test splitting
  models/         # CNN architectures + training loops (PyTorch)
  resynth/        # Session-selectable sample library + pattern-to-audio rendering
  cli/            # Command-line entry points tying the pipeline stages together
tests/            # Unit / integration tests
docs/             # Architecture, dataset, model, and usage documentation
notebooks/        # Exploratory analysis / listening checks
data/             # Gitignored — raw & processed audio, never committed
```

## Setup

A dedicated conda environment (`drumgen`) is used to keep dependencies isolated:

```bash
./setup.sh
conda activate drumgen
```

See [`docs/environment.md`](docs/environment.md) for details (including a couple of
manual install quirks around `madmom`) and [`docs/usage.md`](docs/usage.md) for the full
pipeline walkthrough once available.

## License

MIT — see [LICENSE](LICENSE).
