# Automatic Drum Transcription (ADT)

Location: `src/drum_generator/transcription/`

## What it does

Converts the isolated `kick`/`snare`/`cymbals`/`toms` stems produced by
[drum sub-stem splitting](drum_substems.md) into a **symbolic transcription**: a list
of `(piece, onset time, velocity)` hit events. This is the training *label* described
in the top-level project plan — the guitar/backing-track feature extraction module
(not yet built) produces the corresponding training *input*.

Because the drum kit is already split into isolated per-piece stems, this is **not** a
full multi-class ADT model — it's per-stem onset detection, which is a much easier,
well-studied problem:

1. **Onset detection**: madmom's pretrained CNN onset activation function +
   peak-picking (bundled with madmom, no extra model download needed).
2. **Velocity estimation**: independent of onset *confidence* — we look at the peak
   absolute sample amplitude in a short window (default 30ms) right after each onset,
   normalized to `[0, 1]` relative to the loudest hit **of that piece, in that song**.
   This is a relative measure, not calibrated to an absolute loudness scale across
   songs/sessions — a documented v1 simplification.

## Usage

### Python API

```python
from pathlib import Path
from drum_generator.transcription import DrumTranscriber

transcriber = DrumTranscriber()
transcription = transcriber.transcribe({
    "kick": Path("data/interim/.../drums/kick.wav"),
    "snare": Path("data/interim/.../drums/snare.wav"),
    "cymbals": Path("data/interim/.../drums/cymbals.wav"),
    "toms": Path("data/interim/.../drums/toms.wav"),
})

transcription.hits            # list[DrumHit(piece, time, velocity)], sorted by time
transcription.save_json(Path("data/processed/.../transcription.json"))
transcription.to_midi(Path("data/processed/.../transcription.mid"))  # for listening
```

### CLI

```bash
# Typically chained after `drumgen split-drums`
drumgen separate data/raw data/interim
drumgen split-drums "data/interim/<band>/<album>/<song>/drums.wav" "data/interim/<band>/<album>/<song>/drums"
drumgen transcribe data/interim data/processed --midi
```

`drumgen transcribe` recurses through `data/interim`, finds every directory that looks
like a drum-piece stem folder (contains at least one of `kick.wav`/`snare.wav`/
`cymbals.wav`/`toms.wav`), and writes `transcription.json` (+ `transcription.mid` if
`--midi` is passed) to the mirrored path under the output directory — following the
same band/album/song convention as [`docs/dataset.md`](dataset.md).

## Output format (`transcription.json`)

```json
{
  "source_stems": {"kick": "...", "snare": "...", "cymbals": "...", "toms": "..."},
  "hits": [
    {"piece": "kick", "time": 2.26, "velocity": 0.78},
    {"piece": "snare", "time": 2.46, "velocity": 0.70},
    ...
  ]
}
```

## MIDI preview

`to_midi()` / `--midi` renders the transcription to a General MIDI percussion track
for quick listening (load into a DAW with a drum soundfont). Note the mapping is lossy:
`cymbals` (hi-hat + crash + ride combined, see [`docs/drum_substems.md`](drum_substems.md))
is mapped to a single closed hi-hat note (GM 42) since there's no single GM note that
represents "some cymbal, unspecified which".

## Notes / known limitations

- Velocity is relative per-piece-per-song, not absolute/calibrated across recordings.
- `cymbals` combines hi-hat + crash + ride — the transcription can't currently tell
  them apart (inherited from the drum sub-stem splitting limitation).
- Onset detection quality depends on how clean the upstream stem separation is;
  bleed from other drum pieces can occasionally cause spurious or missed onsets.
