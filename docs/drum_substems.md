# Drum Sub-Stem Splitting

Location: `src/drum_generator/separation/drum_substems.py`

## What it does

Takes the `drums` stem produced by [instrument separation](separation.md) and splits
it further into individual drum pieces, so the transcription stage can detect onsets
per-piece instead of on the mixed drum kit.

We use **drumsep** — a **pretrained**, community-trained Hybrid Demucs model by inagoy
(2022), from the thesis *"Separación de fuentes en grabaciones de batería mediante
aprendizaje automático"* ([GitHub](https://github.com/inagoy/drumsep), MIT licensed).
Like the instrument separator, we do not train this part ourselves.

Stems produced: `kick`, `snare`, `cymbals`, `toms`.

## Known limitation: no dedicated hi-hat stem

drumsep separates 4 sources, not 5 — **hi-hat is folded into `cymbals`**, it is not
split out on its own. This is a v1 limitation of the pretrained model, not a design
choice. Options to revisit later (not blocking anything right now):
- Train/fine-tune a 5-source model ourselves.
- Post-split `cymbals` heuristically (e.g. spectral/onset-based hi-hat vs.
  crash/ride separation).
- Accept combined "cymbals" (hi-hat + crash/ride) as the working label going forward.

## Usage

### Python API

```python
from pathlib import Path
from drum_generator.separation import DrumSubstemSeparator

separator = DrumSubstemSeparator()  # downloads drumsep weights on first use, loads onto GPU
result = separator.separate(Path("data/interim/song1/drums.wav"), Path("data/interim/song1"))

result.stems["kick"]     # -> data/interim/song1/kick.wav
result.stems["snare"]    # -> data/interim/song1/snare.wav
result.stems["cymbals"]  # -> data/interim/song1/cymbals.wav (includes hi-hat)
result.stems["toms"]     # -> data/interim/song1/toms.wav
```

### CLI

```bash
# Typically chained after `drumgen separate`, pointed at the specific drums.wav files
# it produced (not the whole data/interim tree, which also contains bass/guitar/other/
# vocals/piano stems that drumsep has no reason to process).
drumgen separate data/raw data/interim
drumgen split-drums "data/interim/<band>/<album>/<song>/drums.wav" "data/interim/<band>/<album>/<song>/drums"
```

`drumgen split-drums` recurses into directories the same way `drumgen separate` does,
mirroring band/album/song subfolders into the output directory (see
[`docs/dataset.md`](dataset.md)).

## Model weights

The drumsep checkpoint (~160MB, hosted by the model author on Google Drive) is
auto-downloaded on first use into `models/drumsep/49469ca8.th` via `gdown`. `models/`
is gitignored — nothing is committed, the same way `data/` isn't.

## Notes

- Runs on GPU automatically if `torch.cuda.is_available()`; override with
  `--device cpu` or `DrumSubstemSeparator(device="cpu")`.
- Separation is skipped (fast no-op) if all requested stem files already exist; pass
  `--overwrite` / `overwrite=True` to force recomputation.
