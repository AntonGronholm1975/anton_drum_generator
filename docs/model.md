# CNN Baseline Model

Location: `src/drum_generator/models/`

## What it does

Learns a mapping from **guitar/backing-track features** (input) to a **per-drum-piece
"hit strength" roll** (label), i.e. Anton's drumming style conditioned on the backing
track. This is the "style" half of the pipeline — see the top-level README diagram; the
"sound" (which recording session's actual samples to render with) is handled separately
by the (not yet built) resynthesis module.

## Input / target representation

- **Input**: per-frame concatenation of `[log-mel spectrogram, chroma, onset envelope]`
  from [guitar feature extraction](guitar_features.md), z-score normalized per-song
  (`normalize_features`). Shape `(in_channels, n_frames)`, `in_channels = n_mels +
  n_chroma + 1` (default 128 + 12 + 1 = 141).
- **Target**: one "roll" per drum piece (kick/snare/cymbals/toms), shape `(n_pieces,
  n_frames)`, built from the transcription's symbolic hit events by
  `build_target_roll()`. Each hit places a **soft Gaussian bump** (not a hard 0/1 spike)
  of height = hit velocity and width `sigma_frames` (default 1.5 frames) centered on the
  hit's frame — this gives the network some timing tolerance and a smoother training
  signal than one-hot targets.

## Dataset windowing (`DrumDataset`)

Songs vary in length, so training uses fixed-length windows
(`window_seconds`, default 12.0s → `window_frames = round(window_seconds *
frame_rate)`):
- Songs **shorter** than the window are zero-padded.
- Songs **longer** than the window are randomly cropped (a new random crop each time
  `__getitem__` is called, for a touch of data augmentation once multiple/longer songs
  are available).

## Model architecture (`DrumCNN`)

A stack of dilated 1D convolutions (`Conv1d` + `BatchNorm1d` + `ReLU`), doubling
dilation each block (1, 2, 4, 8, 16, 32 for the default 6 blocks) to grow the receptive
field without pooling/downsampling — output stays at the same frame rate as the input,
so predictions align 1:1 with input frames. A final 1x1 `Conv1d` head maps to
`n_pieces` channels, followed by a `sigmoid` to output hit-strength in `[0, 1]` per
piece per frame.

Defaults: `channels=128`, `num_blocks=6`, `kernel_size=5`.

## Training (`train_model`)

- Loads the manifest ([dataset manifest](dataset_manifest.md)), builds `train`/`val`
  `DrumDataset`s + `DataLoader`s (batch size auto-capped to the dataset size, so this
  works even with a single training song).
- Adam optimizer + MSE loss between predicted and target rolls.
- If no `val`-split entries exist yet (current real-world case: only 1 song, forced to
  `train` — see [dataset manifest](dataset_manifest.md#split-assignment)), validation is
  skipped with a warning instead of erroring.
- Saves a checkpoint (`torch.save`) containing the model state dict plus metadata
  (`in_channels`, `n_pieces`, `pieces`, `window_frames`, `frame_rate`) needed to
  reconstruct the model via `load_model()`.

## Usage

### CLI

```bash
drumgen train data/processed/manifest.csv models/checkpoints/baseline_v1.pt \
  --epochs 20 --batch-size 4
```

Options: `--epochs` (20), `--batch-size` (4), `--window-seconds` (12.0), `--lr` (1e-3),
`--device` (default: cuda if available, else cpu), `--seed` (42).

### Python API

```python
from drum_generator.models import train_model, load_model

history = train_model("data/processed/manifest.csv", "models/checkpoints/baseline_v1.pt",
                       epochs=20, batch_size=4)
model = load_model("models/checkpoints/baseline_v1.pt")
```

## Known limitation: one song is not enough to actually learn anything

Update (real dataset): with 211 tracks now processed (130 train / 68 val / 12 test,
grouped by album), a real training run (30 epochs, batch size 8) converges with
train_loss=0.0192 and val_loss=0.0198 — close together, i.e. no dramatic
overfitting for this simple baseline. This is a first working baseline, not a
tuned final model: no hyperparameter search, no data augmentation beyond random
window cropping, and no listening-quality evaluation have been done yet. Treat
`models/checkpoints/baseline_v2.pt` as a sanity-check checkpoint proving the
whole pipeline learns *something*, not as a finished model.

The rest of this section (below) describes the earlier 1-song smoke test, kept for
context on how the initial implementation was verified before more data existed.

The model, dataset windowing, and training loop are fully implemented and verified
end-to-end (real smoke test: 5 epochs on the single available song completes and
produces a loadable checkpoint), but **training is not meaningful yet** — with a single
song there's no validation split and no way for the network to generalize; it can only
memorize. This is expected, not a bug. As more songs/albums are transcribed and added to
the manifest, retrain (`drumgen build-dataset` then `drumgen train`) to get a real
train/val split and an actually useful model.
