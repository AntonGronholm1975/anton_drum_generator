# Project Status / Hand-off Notes

This file is a living "resume point" for this project, meant to let a new chat
session (or a different assistant/person) pick up exactly where things left off
without re-reading the entire git history. Update it at major milestones.

## Primary goal (clarified — read this first)

The **main goal** of this project is: given the guitar (or other backing
instrument) tracks of a brand new song, generate a full drum part that sounds like
**Anton actually played it** — both the *pattern/style* and the *drum sound/timbre*
should be recognizably his, trained from his own real multi-track recordings with
various bands over the years.

Being able to pick *which recording session's* drum sound to render with (the
"resynthesis" module's session-selection feature) is a **nice-to-have flexibility,
not a necessity**. By default, generating drums using a sample library built from
one of Anton's own sessions already satisfies the primary goal — the multi-session
picker is an extra option on top, not a prerequisite. Keep this priority ordering in
mind when deciding what to work on next: **generation quality/authenticity of "does
this sound like Anton" matters more than resynthesis flexibility.**

## Current state (as of this note)

The full pipeline is implemented and working end-to-end on real data:

```
raw recording → separate (Demucs) → split-drums → transcribe (ADT)      = LABEL
                                                  → extract-features     = INPUT (guitar)
              → build-dataset (manifest.csv, train/val/test split)
              → train (CNN baseline, guitar features -> drum piano-roll)
              → generate (trained model + new guitar features -> symbolic pattern)
              → build-sample-library (a session's real drum-hit audio -> sample bank)
              → render (symbolic pattern + sample library -> final audio)
```

- **Dataset**: 222 real tracks processed across 7 bands / 13 albums (all of
  Anton's past recordings currently available). `data/processed/manifest.csv`
  (141 train / 68 val / 12 test, grouped by album).
- **Model**: `models/checkpoints/baseline_v4.pt` — a small dilated 1D-CNN
  (`src/drum_generator/models/cnn.py`), trained with a class-imbalance-aware
  weighted loss (see below), gradient clipping, LR-plateau scheduling, and
  early stopping. Latest run: early-stopped at epoch 55/150,
  train_loss=0.0411, val_loss=0.0704.
- **Known limitation (actively being improved)**: cymbal/hi-hat hits are still
  under-represented in generated patterns relative to kick/snare, even after a
  per-piece loss-weighting fix (see `docs/model.md`'s known-limitations
  section) — mitigated with `drumgen generate --piece-threshold
  cymbals=0.15`, but not fully solved. This is probably the single biggest
  remaining "does it actually sound like Anton" quality gap.
- **No more raw training data currently available** — Anton has processed all
  recordings he currently has; more data would be the highest-leverage lever
  for improving generation quality, but isn't available right now. Live-video
  recordings were discussed as a possible data source (see `docs/model.md`) —
  technically usable via the same pipeline (ffmpeg decodes audio from video
  containers fine), but expected to be lower-quality-per-example due to crowd
  noise/room reverb/single-mic recording compared to studio multi-tracks.
- Every stage has its own `docs/*.md` file; **`docs/usage.md` is the top-level
  walkthrough** tying them all together with real commands and real results.
- Full test suite: 77 tests passing (2 skipped), lint clean (`ruff check src
  tests`), as of the last commit.

## What "done" looks like from here, given the clarified primary goal

Reframing the remaining/future work through the "sounds like Anton" lens
(not the previously-emphasized "session-picker flexibility" framing):

1. **Generation quality/authenticity is the main open problem.** Concretely:
   - Cymbal/hi-hat under-representation (see above) — the next most promising
     angle here specifically is probably a smarter per-piece output
     normalization inside the model itself (e.g. per-piece batch-norm/learned
     scale on the output head) rather than more post-hoc threshold tuning,
     since thresholds are a band-aid, not a fix to the model's actual
     per-piece confidence calibration.
   - No listening-quality/musicality evaluation has been done yet beyond loss
     numbers and hit-count sanity checks — worth periodically generating a
     song and just *listening* to whether it sounds plausible as Anton's
     drumming, not just checking hit-count statistics.
   - Hyperparameter search has been manual/one-shot so far (pos_weight=8.0,
     lr=1e-3, batch_size=16, window_seconds=12.0 defaults) — a more
     systematic sweep (especially of pos_weight and window_seconds) hasn't
     been done.
   - More training data isn't available right now, but if/when it becomes
     available (more songs, or live-video-derived data treated as
     lower-confidence), retraining is a single `drumgen pipeline` +
     `drumgen train` command away (see `docs/usage.md`).
2. **Resynthesis / session-picker feature is functionally complete** and
   should be treated as done/lower-priority relative to (1) above, unless
   Anton specifically asks for more work there (e.g. nonlinear
   velocity-to-timbre modeling, currently a simple linear gain approximation
   — see `docs/resynth.md`'s known-limitations section).
3. **Infrastructure/tooling is in a good place**: `drumgen pipeline` (full
   batch processing), `drumgen train` (with `--history-path` loss-curve
   plotting, PyCharm-runnable via `src/drum_generator/cli/main.py`'s
   `__main__` guard), and the full generate → build-sample-library → render
   chain are all implemented, tested, and documented. No major tooling gaps
   are currently known.

## Key files to read first in a new session

- `README.md` — top-level pipeline diagram + Status section (chronological
  log of what's been built, most recent entries at the bottom of the list).
- `docs/usage.md` — the one-page usage walkthrough with real commands.
- `docs/model.md` — CNN architecture, training hyperparameters, and the
  cymbal-representation known-limitations section (most relevant open
  problem right now).
- `docs/resynth.md` — generation + sample-library + rendering details.
- `docs/pipeline.md` — the full batch `drumgen pipeline` orchestration.
- `data/processed/manifest.csv` — the real dataset manifest.
- `models/checkpoints/baseline_v4.pt` (+ `.csv`/`.png` loss curves) — the
  current best checkpoint.

## How to resume work in a new chat session

Since each chat session gets its own private session-state folder, this file
(committed to the git repo itself) is the durable hand-off point — a new
session's assistant should read this file plus the `docs/` folder and recent
`git log` to reconstruct full context, rather than relying on any particular
chat's session state being available.
