# Guitar / Backing-Track Feature Extraction

Location: `src/drum_generator/features/`

## What it does

Extracts the training **input** features (paired with
[automatic drum transcription](transcription.md)'s hit events as the training
**label**) from a backing-track stem — typically `guitar.wav` from
[instrument separation](separation.md).

All features share the same hop length, so they line up frame-for-frame:

- **Log-mel spectrogram** (128 mel bins by default) — general spectral/timbre content.
- **Chroma (constant-Q)** — harmonic/pitch content (chords, riffs), robust to timbre.
- **Onset strength envelope** — rhythmic emphasis / note attacks.
- **Tempo estimate + beat times** — for aligning features to a bar/beat grid later
  (dataset-building stage, not yet implemented).

## Usage

### Python API

```python
from pathlib import Path
from drum_generator.features import GuitarFeatureExtractor, GuitarFeatures

extractor = GuitarFeatureExtractor()
features = extractor.extract(Path("data/interim/.../guitar.wav"))

features.mel_spectrogram   # (n_mels, n_frames)
features.chroma            # (n_chroma, n_frames)
features.onset_envelope    # (n_frames,)
features.tempo              # estimated BPM
features.beat_times         # (n_beats,) seconds
features.frame_times()      # (n_frames,) seconds, aligned with all the arrays above

features.save_npz(Path("data/processed/.../guitar.npz"))
GuitarFeatures.load_npz(Path("data/processed/.../guitar.npz"))
```

### CLI

```bash
# Point at the specific guitar stem file (not the whole data/interim tree, which also
# contains bass/drums/vocals/other/piano stems that aren't backing-track conditioning
# input).
drumgen extract-features "data/interim/<band>/<album>/<song>/guitar.wav" data/processed
```

`drumgen extract-features` mirrors the band/album/song structure (see
[`docs/dataset.md`](dataset.md)) into the output directory, writing one
`<track_name>.npz` file per input.

## Notes

- Default sample rate is 22050 Hz (standard for MIR feature extraction, not full audio
  quality — this is conditioning input for a model, not something you listen to).
- Features are stored as `.npz` (numpy compressed) rather than JSON, since they're
  numeric arrays, not lightweight event lists like the transcription output.
- Tempo/beat detection is a per-song estimate and can be inaccurate for songs with
  tempo changes or ambiguous rhythmic content; not yet validated against real backing
  tracks with known tempo.
