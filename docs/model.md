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
default), `--no-per-piece-balance` (disables the automatic per-piece loss weighting,
enabled by default), `--history-path` (writes `<path>.csv` + `<path>.png` loss curves).

### Running from PyCharm

There's no separate GUI needed -- `src/drum_generator/cli/main.py` has a normal
`if __name__ == "__main__":` guard, so you can run/debug it directly as a Python
script from PyCharm, with full breakpoint/step-through support:

1. **Interpreter**: Settings -> Project -> Python Interpreter -> Add Interpreter ->
   Conda Environment -> Use existing environment -> pick `drumgen`
   (`~/anaconda3/envs/drumgen`).
2. **Run/Debug configuration**: Run -> Edit Configurations -> + -> Python.
   - Script path: `src/drum_generator/cli/main.py`
   - Parameters: e.g.
     `train data/processed/manifest.csv models/checkpoints/baseline_v5.pt --epochs 150 --batch-size 16 --history-path models/checkpoints/baseline_v5`
   - Working directory: the repo root (`anton_drum_generator/`).
3. Run or Debug as normal -- epoch-by-epoch progress prints to PyCharm's Run panel
   (logging is configured in `app()`), and you can set breakpoints anywhere in
   `drum_generator.models.train` to inspect a batch/loss value mid-epoch.

### Loss curves / graphs

Pass `--history-path some/path/run1` to `drumgen train` (or the `history_path=`
argument to `train_model()` directly) to get, alongside the checkpoint:

- `some/path/run1.csv` -- one row per epoch (`epoch,train_loss,val_loss`), easy to
  open in Excel/PyCharm's built-in CSV viewer or re-plot yourself.
- `some/path/run1.png` -- a train/val loss-vs-epoch plot (matplotlib, headless-safe
  `Agg` backend, so it works over SSH / without a display too).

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

### Known limitation: cymbals/hi-hat are still under-represented in generated output

Real recordings have far fewer, and quieter, cymbal/hi-hat hits than kick/snare
(dataset-wide: kick 79k / snare 70k / toms 41k / cymbals 36k hits, with cymbals'
*average velocity* also the lowest of the four pieces). A flat `--pos-weight` alone
doesn't fully correct this, because the weighting is itself proportional to the
target value -- a piece whose real hits have systematically lower velocity gets less
of a weight boost even at the same hit count. `train_model` now (default-enabled,
`--no-per-piece-balance` to disable) additionally scales `pos_weight` per piece
based on that piece's real hit-count in the training split
(`_compute_piece_weight_scale` in `train.py`), so cymbals/toms get proportionally
more weight than kick/snare (in the `baseline_v4` run: kick x0.7, snare x0.8,
cymbals x1.33, toms x1.75). This measurably improved cymbal representation (from
needing to check ~14x fewer cymbal hits than kick at a fixed threshold, down to
~5.5x), but did **not** fully equalize it -- cymbals' predicted-confidence range is
still more compressed than kick/snare's (max ~0.38 vs ~0.7+).

The practical workaround, until a better fix (e.g. per-piece output normalization in
the model itself, or a proper focal loss) is implemented: use **per-piece generation
thresholds** via `drumgen generate --piece-threshold cymbals=0.15` (repeatable,
`PIECE=THRESHOLD`) instead of one global `--threshold` for every piece -- see
[docs/resynth.md](resynth.md). This isn't a substitute for a genuinely better model,
but it's an immediate, no-retraining lever to get a more balanced-sounding generated
pattern today.

This is still a first pass at hyperparameter tuning (no formal search over
pos_weight/lr/window-size), and no listening-quality/musicality evaluation has been
done -- but it directly fixes the previously-documented sparsity problem in
generation, and is a meaningfully better checkpoint than the first real run, not
just a differently-tuned one.

### More training data

The current checkpoint is trained on all real recordings available so far (222
tracks / ~7 bands). More data is the single highest-leverage lever for improving
generation quality (over further hyperparameter tuning on the same data). A couple
of options if you don't have more multi-track studio recordings on hand:

- **Live show videos/recordings**: technically usable (the pipeline's `separate`
  step already decodes audio out of any ffmpeg-readable container, including
  video, and doesn't care about the source), *but* expect meaningfully worse
  separation/transcription quality: a single (often distant, phone-mic-quality)
  recording of a live show mixes in crowd noise, room reverb, and PA bleed in ways
  a multi-track studio recording doesn't -- Demucs' source separation and the ADT
  transcription step were both effectively "trained"/tuned against studio-quality
  stems, not live-audience recordings. Worth trying as a volume play (more data
  usually helps even if individually noisier), but treat any live-recording-derived
  training examples as lower-confidence than the studio recordings, and consider
  visually/audibly spot-checking a few of their generated transcriptions before
  fully trusting them the way we did with the "dårar och monster" duplicate-file
  mixup earlier this project.
- **More songs from bands/sessions already in the dataset**: safest option quality
  -wise, since the recording setup/mic'ing is presumably consistent with what's
  already been verified to work well.

The rest of this section (below) describes the earlier 1-song smoke test, kept for
context on how the initial implementation was verified before more data existed.


The model, dataset windowing, and training loop are fully implemented and verified
end-to-end (real smoke test: 5 epochs on the single available song completes and
produces a loadable checkpoint), but **training is not meaningful yet** — with a single
song there's no validation split and no way for the network to generalize; it can only
memorize. This is expected, not a bug. As more songs/albums are transcribed and added to
the manifest, retrain (`drumgen build-dataset` then `drumgen train`) to get a real
train/val split and an actually useful model.
