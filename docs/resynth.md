# Resynthesis: Generation + Sample-Based Rendering

Location: `src/drum_generator/models/generate.py` (inference), `src/drum_generator/resynth/`
(sample library + rendering).

## What it does

Completes the last two steps of the pipeline described in the top-level README
diagram: given a new guitar track, **generate** a drum pattern in Anton's style
(using the trained CNN), then **render** it to audio using real one-shot samples
extracted from a *user-chosen* recording session — this is what lets you say
"recreate my drumming, but with the drum sound from Session X".

```
guitar.npz + trained model checkpoint
        │  generate_transcription (peak-picking on the model's output roll)
        ▼
generated transcription.json (symbolic hits: piece + time + velocity)

chosen session's drum sub-stems + that session's transcription.json
        │  build_sample_library
        ▼
sample library (velocity-layered real one-shot samples per piece)

generated (or real) transcription.json + sample library
        │  render_transcription
        ▼
rendered audio (.wav)
```

## 1. Generation (`drumgen generate`)

Runs a trained `DrumCNN` checkpoint on a song's guitar features and peak-picks the
model's continuous per-piece "hit strength" output (see [docs/model.md](model.md))
back into discrete hit events, using `scipy.signal.find_peaks`. The model is fully
convolutional, so inference runs on the whole song at once — no fixed-size windowing
like during training.

```bash
drumgen generate data/processed/.../guitar.npz models/checkpoints/baseline_v4.pt \
  generated_transcription.json [--threshold 0.4] [--min-gap-seconds 0.05] [--midi]
```

- `--threshold`: default minimum predicted hit-strength (0-1) to count as a hit for
  any piece not overridden below. Higher = fewer, more confident hits.
- `--piece-threshold PIECE=THRESHOLD` (repeatable): override the threshold for one
  specific drum piece, e.g. `--piece-threshold cymbals=0.15`. Useful because
  cymbals/hi-hats tend to have a more compressed predicted-confidence range than
  kick/snare (see [docs/model.md](model.md)'s known-limitations section) -- a
  single global threshold tuned for kick/snare density can end up filtering out
  almost all cymbal hits. Example that gave a much more balanced-sounding pattern
  in practice:
  ```bash
  drumgen generate guitar.npz models/checkpoints/baseline_v4.pt out.json \
    --threshold 0.35 --piece-threshold cymbals=0.15 --piece-threshold toms=0.25
  ```
- `--min-gap-seconds`: minimum time between two detected hits of the *same* piece,
  so one wide peak isn't double-counted.

The output is a `transcription.json` in exactly the same format as real transcriptions
(from `drumgen transcribe`), so it can be fed into `drumgen render` (or even
`drumgen build-dataset` tooling) identically.

## 2. Sample library (`drumgen build-sample-library`)

Extracts a small bank of real one-shot drum-hit audio clips from one session's
isolated drum-piece stems, using that session's own transcription to know *where*
each real hit is. Hits are bucketed into velocity layers (default 3: soft/medium/
loud) per piece, so playback has some dynamic variation instead of one fixed sample
per piece.

```bash
drumgen build-sample-library data/interim/.../drums \
  data/processed/.../drums/transcription.json \
  sample_libraries/<band>/<album>/<song>
```

Each clip is capped to `--sample-seconds` (default 0.35s) or the gap to the next hit
of the same piece, whichever is shorter, with a short fade-out to avoid a click if
cut off mid-decay. Saved as `<piece>_<NN>.wav` files + a `library.json` manifest
(`sample_rate` + per-piece `{file, velocity}` entries) so it can be reloaded later.

## 3. Rendering (`drumgen render`)

Places each hit's matching sample (closest velocity layer, gain-scaled by the ratio
of the hit's velocity to the sample's reference velocity, clamped to `0.25x-2x` to
avoid extreme scaling) at its onset time into an output buffer, then normalizes the
peak level if it would otherwise clip.

```bash
drumgen render generated_transcription.json sample_libraries/<band>/<album>/<song> \
  output.wav [--duration SECONDS]
```

Any transcription (real or generated) can be paired with any session's sample
library — that's the whole point: the symbolic pattern (style) and the sample
library (sound) are fully decoupled.

## Verified end-to-end

Using the real dataset: `drumgen generate` on a real song's guitar features +
`models/checkpoints/baseline_v4.pt` produced a valid transcription; a sample library
was built from that same session's drum sub-stems (3 velocity layers × 4 pieces);
`drumgen render` produced a valid stereo `.wav` from both the generated pattern and,
as a sanity check, the session's own real transcription (no clipping, correct
duration in both cases).

## Known limitations

- Velocity gain-scaling when rendering is a simple linear approximation (real drum
  timbre changes nonlinearly with velocity — a harder hit isn't just "louder", the
  attack/spectral content changes too). Fine for a first pass; a nicer version would
  pick from *more* velocity layers or crossfade between neighboring layers.
- The generated patterns' musical quality directly reflects the CNN baseline's
  current (early, small-scale-tuned) training state — see [docs/model.md](model.md)'s
  caveats. This module works correctly regardless, but "how good the generated
  pattern sounds" is a separate, ongoing concern from "does the plumbing work".
