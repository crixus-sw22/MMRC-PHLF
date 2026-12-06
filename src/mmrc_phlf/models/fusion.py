"""Fusion of CT phases and anatomical branches."""

from __future__ import annotations

import torch
from torch import nn

from ..config import ROI_ORDER
from .encoders import HybridVolumeEncoder


class DualPhaseBranchEncoder(nn.Module):
    def __init__(self, token_dim: int = 64) -> None:
        super().__init__()
        self.phase_encoder = HybridVolumeEncoder(token_dim=token_dim)
        self.phase_embed = nn.Embedding(2, token_dim)
        self.phase_attn = nn.MultiheadAttention(token_dim, num_heads=4, dropout=0.10, batch_first=True)
        self.phase_norm = nn.LayerNorm(token_dim)
        self.phase_gate = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, 2),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.delta_norm = nn.LayerNorm(token_dim)
        self.synergy_proj = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.synergy_norm = nn.LayerNorm(token_dim)

    def forward(self, x: torch.Tensor, phase_mode: str = "ap") -> torch.Tensor:
        phase_tokens = []
        phase_indices = [0, 1]
        if phase_mode == "portal_only":
            phase_indices = [1]
        elif phase_mode == "arterial_only":
            phase_indices = [0]

        for phase_idx in phase_indices:
            tokens = self.phase_encoder(x[:, phase_idx : phase_idx + 1])
            phase_token = tokens.mean(dim=1) + self.phase_embed.weight[phase_idx][None, :]
            phase_tokens.append(phase_token)

        if len(phase_tokens) == 1:
            return phase_tokens[0]

        token_stack = torch.stack(phase_tokens, dim=1)
        attn_out, _ = self.phase_attn(token_stack, token_stack, token_stack)
        token_stack = self.phase_norm(token_stack + attn_out)
        pooled = token_stack.mean(dim=1)
        gate_logits = self.phase_gate(torch.cat([token_stack[:, 0], token_stack[:, 1]], dim=1))
        gate = torch.softmax(gate_logits, dim=1)
        gated = gate[:, 0:1] * token_stack[:, 0] + gate[:, 1:2] * token_stack[:, 1]
        delta = self.delta_norm(self.delta_proj(torch.abs(token_stack[:, 1] - token_stack[:, 0])))
        synergy = self.synergy_norm(self.synergy_proj(token_stack[:, 0] * token_stack[:, 1]))
        arterial_residual = token_stack[:, 0]
        return 0.18 * pooled + 0.22 * gated + 0.24 * delta + 0.20 * synergy + 0.16 * arterial_residual


class MultiBranchImageBackbone(nn.Module):
    def __init__(self, branches: list[str], token_dim: int = 64) -> None:
        super().__init__()
        self.branches = list(branches)
        self.branch_indices = [ROI_ORDER.index(b) for b in self.branches]
        self.branch_encoders = nn.ModuleDict({b: DualPhaseBranchEncoder(token_dim=token_dim) for b in self.branches})
        self.branch_embed = nn.Embedding(len(ROI_ORDER), token_dim)
        self.register_buffer("branch_prior", torch.tensor([0.85, 1.55, 1.00, 0.90, 0.60], dtype=torch.float32))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=token_dim * 4,
            dropout=0.10,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.branch_transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.branch_norm = nn.LayerNorm(token_dim)
        self.branch_gate = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Linear(token_dim // 2, 1),
        )

    def forward(self, image: torch.Tensor, phase_mode: str = "ap") -> tuple[torch.Tensor, torch.Tensor]:
        branch_tokens = []
        device = image.device
        for branch_name, branch_idx in zip(self.branches, self.branch_indices):
            branch_input = image[:, branch_idx]
            branch_token = self.branch_encoders[branch_name](branch_input, phase_mode=phase_mode)
            embed_idx = torch.full((image.size(0),), branch_idx, device=device, dtype=torch.long)
            branch_token = branch_token + self.branch_embed(embed_idx)
            branch_tokens.append(branch_token)

        tokens = torch.stack(branch_tokens, dim=1)
        tokens = self.branch_norm(self.branch_transformer(tokens))
        gate_logits = self.branch_gate(tokens).squeeze(-1)
        prior = self.branch_prior[torch.tensor(self.branch_indices, device=device, dtype=torch.long)][None, :]
        gate = torch.softmax(gate_logits + prior, dim=1)
        pooled = (gate.unsqueeze(-1) * tokens).sum(dim=1)
        return pooled, tokens
