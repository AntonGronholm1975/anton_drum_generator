"""Slow, opt-in end-to-end test that actually runs the Demucs separator.

Skipped by default (downloads a ~150MB pretrained model on first run and takes
significantly longer than the rest of the test suite). Run explicitly with:

    RUN_SLOW_TESTS=1 pytest tests/test_separation_integration.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_SLOW_TESTS"),
    reason="Set RUN_SLOW_TESTS=1 to run slow Demucs integration tests.",
)


def _write_sine_wav(path: Path, seconds: float = 2.0, sample_rate: int = 44100) -> None:
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    left = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    right = 0.2 * np.sin(2 * np.pi * 330.0 * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    sf.write(path, stereo, sample_rate)


def test_separate_produces_all_stems(tmp_path: Path) -> None:
    from drum_generator.separation import InstrumentSeparator

    audio_path = tmp_path / "test_tone.wav"
    _write_sine_wav(audio_path)

    separator = InstrumentSeparator()
    result = separator.separate(audio_path, tmp_path / "out")

    assert set(result.stems) == set(separator.sources)
    for stem_path in result.stems.values():
        assert stem_path.exists()
        assert stem_path.stat().st_size > 0
