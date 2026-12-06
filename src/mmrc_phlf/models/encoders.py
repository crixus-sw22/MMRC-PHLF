"""Within-phase CT and clinical feature encoders."""

from __future__ import annotations

import torch
from torch import nn

from .blocks import ResidualBlock3D, norm3d


class HybridVolumeEncoder(nn.Module):
    def __init__(self, token_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1, bias=False),
            norm3d(16),
            nn.GELU(),
        )
        self.stage1 = ResidualBlock3D(16, 24, stride=2)
        self.stage2 = ResidualBlock3D(24, 32, stride=2)
        self.stage3 = ResidualBlock3D(32, 48, stride=2)
        self.token_proj = nn.Conv3d(48, token_dim, kernel_size=1, bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, token_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=token_dim * 4,
            dropout=0.10,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        tokens = self.token_proj(x).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, : tokens.shape[1]]
        tokens = self.transformer(tokens)
        return self.norm(tokens)


class ClinicalEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
