# Instrument Separation

Location: `src/drum_generator/separation/`

## What it does

Wraps a **pretrained** Demucs model (we do not train this part — it's an
off-the-shelf source separator) to split a mixed stereo recording into
per-instrument stems.

We use `htdemucs_6s`, the only bundled Demucs model that separates **guitar** and
**piano** as their own stems (the default 4-source models fold everything besides
drums/bass/vocals into a single "other" stem). That matters for this project because
guitar audio is the conditioning input to the drum-generation model.

Stems produced: `drums`, `bass`, `other`, `vocals`, `guitar`, `piano`.

## Usage

### Python API

```python
from pathlib import Path
from drum_generator.separation import InstrumentSeparator

separator = InstrumentSeparator()  # loads htdemucs_6s onto GPU if available
result = separator.separate(Path("recordings/song1.wav"), Path("data/interim/song1"))

result.stems["drums"]   # -> data/interim/song1/drums.wav
result.stems["guitar"]  # -> data/interim/song1/guitar.wav
```

Only need a couple of stems? Pass `stems=["drums", "guitar"]` — Demucs still separates
all sources internally in one pass, but only the requested stems are written to disk.

### CLI

```bash
# Single file
drumgen separate recordings/song1.wav data/interim --stems drums guitar

# Whole folder of recordings (recurses, filters by audio extension)
drumgen separate recordings/ data/interim
```

Each input file `<name>.<ext>` gets its own output folder `data/interim/<name>/` with
one `<stem>.wav` per requested stem.

## Notes

- First run downloads the ~150MB `htdemucs_6s` weights from Hugging Face (set `HF_TOKEN`
  to avoid unauthenticated rate limits, though it's not required for typical hobby use).
- Separation is skipped (fast no-op) if all requested stem files already exist; pass
  `--overwrite` / `overwrite=True` to force recomputation.
- Runs on GPU automatically if `torch.cuda.is_available()`; override with `--device cpu`
  or `InstrumentSeparator(device="cpu")`.
- On this project's dev machine (RTX 4080), separating a real song takes well under a
  minute.

## What's next

The `drums` stem this module produces is itself a mix of kick/snare/hi-hat/toms/
cymbals. The next pipeline stage (`drum_generator.separation` drum sub-stem splitter,
not yet implemented) will split it further so the transcription stage can work
per-drum-piece.
