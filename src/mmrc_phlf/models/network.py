"""Complete MMRC-PHLF classifier and model factory."""

from __future__ import annotations

import torch
from torch import nn

from ..config import REFERENCE_CLINICAL_DIM, ROI_ORDER
from .encoders import ClinicalEncoder
from .fusion import MultiBranchImageBackbone


class FormalPHLFNet(nn.Module):
    """Fuse ROI-level CT representations with encoded preoperative clinical features."""

    def __init__(
        self,
        clinical_dim: int,
        branches: list[str],
        use_clinical: bool,
        attention: bool,
        phase_mode: str = "ap",
        token_dim: int = 64,
    ) -> None:
        super().__init__()
        self.use_image = len(branches) > 0
        self.use_clinical = use_clinical
        self.attention = attention and self.use_image and self.use_clinical
        self.phase_mode = phase_mode
        self.token_dim = token_dim

        if self.use_image:
            self.image_backbone = MultiBranchImageBackbone(branches=branches, token_dim=token_dim)
        if self.use_clinical:
            self.clinical_encoder = ClinicalEncoder(clinical_dim, out_dim=token_dim)
        if self.attention:
            self.cross_attn = nn.MultiheadAttention(token_dim, num_heads=4, dropout=0.10, batch_first=True)
            self.cross_norm = nn.LayerNorm(token_dim)
            self.cross_proj = nn.Sequential(
                nn.Linear(token_dim * 2, token_dim),
                nn.LayerNorm(token_dim),
                nn.GELU(),
                nn.Dropout(0.10),
            )
            self.interaction_proj = nn.Sequential(
                nn.Linear(token_dim * 3, token_dim),
                nn.LayerNorm(token_dim),
                nn.GELU(),
                nn.Dropout(0.10),
            )

        fused_dim = 0
        if self.use_image:
            fused_dim += token_dim
        if self.use_clinical:
            fused_dim += token_dim
        if self.use_image and self.use_clinical:
            fused_dim += 0 if not self.attention else token_dim * 2

        self.head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def forward(self, image: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        image_vec = None
        branch_tokens = None
        clinical_vec = None
        parts = []

        if self.use_image:
            image_vec, branch_tokens = self.image_backbone(image, phase_mode=self.phase_mode)
            parts.append(image_vec)

        if self.use_clinical:
            clinical_vec = self.clinical_encoder(clinical)
            parts.insert(0, clinical_vec)

        if self.use_image and self.use_clinical:
            if self.attention and branch_tokens is not None and clinical_vec is not None:
                query = clinical_vec.unsqueeze(1)
                attn_out, _ = self.cross_attn(query, branch_tokens, branch_tokens)
                cross_token = self.cross_norm(attn_out.squeeze(1) + clinical_vec)
                fused_image = self.cross_proj(torch.cat([image_vec, cross_token], dim=1))
                interaction = self.interaction_proj(
                    torch.cat([clinical_vec * fused_image, image_vec, cross_token], dim=1)
                )
                fused_parts = [clinical_vec, image_vec, fused_image, interaction]
            else:
                fused_parts = [clinical_vec, image_vec]
            fused = torch.cat(fused_parts, dim=1)
        else:
            fused = torch.cat(parts, dim=1)
        return self.head(fused).squeeze(1)


def build_mmrc_phlf(clinical_dim: int = REFERENCE_CLINICAL_DIM) -> FormalPHLFNet:
    """Build the full dual-phase, five-ROI MMRC-PHLF model with fresh weights."""
    if clinical_dim < 1:
        raise ValueError("clinical_dim must be the positive width of the encoded clinical input")
    return FormalPHLFNet(
        clinical_dim=clinical_dim,
        branches=list(ROI_ORDER),
        use_clinical=True,
        attention=True,
        phase_mode="ap",
    )
