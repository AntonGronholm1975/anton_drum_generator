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
`--device` (default: cuda if available, else cpu), `--seed` (42), `--pos-weight` (8.0),
`--grad-clip` (5.0), `--lr-patience` (5), `--early-stopping-patience` (disabled by
default).

### Python API

```python
from drum_generator.models import train_model, load_model

history = train_model("data/processed/manifest.csv", "models/checkpoints/baseline_v1.pt",
                       epochs=20, batch_size=4)
model = load_model("models/checkpoints/baseline_v1.pt")
```

## Known limitation: one song is not enough to actually learn anything

Update (real dataset, hyperparameter-tuned run): with 222 tracks processed (141 train /
68 val / 12 test, grouped by album), a longer, tuned training run converges with
train_loss=0.0409 and best val_loss=0.0644 (early-stopped at epoch 60/150 after 20
epochs without improvement; the *best* validation-loss epoch's weights are the ones
saved to the checkpoint, not necessarily the final epoch's). Compared to the first
real run (30 epochs, plain MSE, train_loss=0.0192/val_loss=0.0198 -- deceptively low
because unweighted MSE on a mostly-silent target rewards under-predicting
everywhere), this run used:

- **Class-imbalance-aware loss** (`--pos-weight 8.0`): drum hits are a small minority
  of frames; plain MSE lets the model minimize loss by predicting near-zero hit
  strength almost everywhere, which is exactly the sparsity problem observed in the
  first real generation smoke test (39 hits generated vs. 1000+ real hits for the
  same song). Upweighting hit frames in the loss fixed this -- the retrained model's
  peak per-piece confidence roughly doubled (e.g. kick: ~0.46 -> ~0.68 max) and using
  the CLI's *default* `--threshold 0.4` now produces a plausible hit count, instead
  of needing an artificially low threshold as a workaround.
- **Gradient clipping** (`--grad-clip 5.0`) and a **plateau LR scheduler**
  (`--lr-patience 6`, halves the learning rate after 6 stagnant epochs) for training
  stability over a much longer run.
- **Best-checkpoint tracking + early stopping** (`--early-stopping-patience 20`):
  the checkpoint saved is always the best validation-loss epoch's weights, and
  training stops automatically once val_loss stops improving, rather than
  overfitting for the full requested epoch budget or wasting compute in a fixed
  large epoch count.

This is still a first pass at hyperparameter tuning (no formal search over
pos_weight/lr/window-size), and no listening-quality/musicality evaluation has been
done -- but it directly fixes the previously-documented sparsity problem in
generation, and is a meaningfully better checkpoint than the first real run, not
just a differently-tuned one.

The rest of this section (below) describes the earlier 1-song smoke test, kept for
context on how the initial implementation was verified before more data existed.


The model, dataset windowing, and training loop are fully implemented and verified
end-to-end (real smoke test: 5 epochs on the single available song completes and
produces a loadable checkpoint), but **training is not meaningful yet** — with a single
song there's no validation split and no way for the network to generalize; it can only
memorize. This is expected, not a bug. As more songs/albums are transcribed and added to
the manifest, retrain (`drumgen build-dataset` then `drumgen train`) to get a real
train/val split and an actually useful model.
