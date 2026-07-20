"""CNN baseline model: guitar/backing-track features -> drum piano-roll.

A small dilated 1D-convolutional stack over the time axis. Dilation doubles each
block so the receptive field grows quickly with depth (cheap way to give the model
context over roughly a beat or two without huge kernels), matching the "CNN baseline"
called for in the project plan (a Transformer/GAN hybrid is documented as future work,
not needed for v1).
"""

from __future__ import annotations

import torch
from torch import nn


class DrumCNN(nn.Module):
    """Maps (batch, in_channels, n_frames) features -> (batch, n_pieces, n_frames)
    predicted hit-strength rolls in [0, 1] (see `drum_generator.models.dataset`'s soft
    target roll for what this is trained to reproduce).
    """

    def __init__(
        self,
        in_channels: int,
        n_pieces: int = 4,
        channels: int = 128,
        num_blocks: int = 6,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dilation = 1
        block_in_channels = in_channels
        for _ in range(num_blocks):
            padding = ((kernel_size - 1) // 2) * dilation
            layers.append(
                nn.Conv1d(
                    block_in_channels, channels, kernel_size, padding=padding, dilation=dilation
                )
            )
            layers.append(nn.BatchNorm1d(channels))
            layers.append(nn.ReLU(inplace=True))
            block_in_channels = channels
            dilation *= 2

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv1d(channels, n_pieces, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(x)
        return torch.sigmoid(self.head(hidden))
