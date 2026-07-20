# Development Environment

## Quick start

```bash
./setup.sh
conda activate drumgen
```

This creates (or updates) a dedicated conda environment named `drumgen`, kept separate
from any other conda environments on this machine, and installs `drum_generator` itself
in editable mode so `import drum_generator` and the `drumgen` CLI command both work.

## What's in the environment

- **Python 3.12**
- **PyTorch 2.6.0 + torchaudio 2.6.0**, CUDA 12.6 wheels (verified working with an
  RTX 4080 on this machine's driver — see `torch.cuda.is_available()`)
- **Demucs** — pretrained source separation (splits a mixed recording into
  drums/bass/vocals/other stems)
- **librosa, soundfile, pretty_midi, mido, pyloudnorm** — audio I/O, feature extraction,
  and MIDI/symbolic event handling
- **madmom** — onset detection / automatic drum transcription building blocks
- **ffmpeg, libsndfile** — native audio codecs required by the above
- **jupyter, pytest, black, ruff** — notebooks, tests, formatting, linting

## Why `environment.yml` doesn't just work with plain `conda env create`

Two packages need special handling, both automated by `setup.sh`:

1. **madmom** has a legacy `setup.py` that imports Cython/NumPy directly at build time
   without declaring them via PEP 517 `build-system.requires`. It must be installed with
   `pip install --no-build-isolation` *after* Cython/NumPy are already present — conda's
   `env create` pip integration can't express that ordering, so it's left out of
   `environment.yml` and installed as a follow-up step.
2. The latest released version of madmom on PyPI (0.16.1) still uses
   `collections.MutableSequence`, which Python removed in 3.10. We install straight from
   the `CPJKU/madmom` GitHub `main` branch instead, which has the fix. It also needs
   `pkg_resources` at import time, so `setuptools<81` is installed first (newer
   setuptools versions dropped `pkg_resources`).

See the comment block at the bottom of `environment.yml` for the exact commands, and
`setup.sh` for the automated version.

## Updating the environment

After editing `environment.yml`, re-run `./setup.sh` — it detects the existing `drumgen`
env and runs `conda env update --prune` instead of recreating it from scratch.
