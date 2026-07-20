"""Tests for drum_generator.models.cnn (DrumCNN)."""

from __future__ import annotations

import torch

from drum_generator.models.cnn import DrumCNN


def test_forward_pass_output_shape_and_range() -> None:
    model = DrumCNN(in_channels=16, n_pieces=4, channels=8, num_blocks=2, kernel_size=3)
    x = torch.randn(2, 16, 40)  # (batch, channels, time)

    output = model(x)

    assert output.shape == (2, 4, 40)
    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)


def test_forward_pass_is_deterministic_in_eval_mode() -> None:
    model = DrumCNN(in_channels=8, n_pieces=4, channels=8, num_blocks=2)
    model.eval()
    x = torch.randn(1, 8, 20)

    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)

    assert torch.allclose(out1, out2)
