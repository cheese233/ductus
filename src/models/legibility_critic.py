"""
Post-Training Character Legibility Critic (Reward Model).

Trained on real DeepWriting character stroke vectors (CHAR_DIM -> 70 classes).
Used during post-training / distillation for:
  1. Best-of-N / Rejection Sampling of Teacher-generated characters (eliminating
     confused or collapsed samples such as 'w' looking like 'o' or noisy rare chars).
  2. Post-Quantization Codebook Verification: checks every quantized character variant
     recipe [s_1, s_2, s_3] and repairs any stroke whose codebook merge causes the
     character to be misclassified!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.deepwriting import CHAR_DIM


class StrokeLegibilityCritic(nn.Module):
    """Fast residual MLP + stroke-point encoder for character legibility scoring."""

    def __init__(self, vocab_size: int = 70, char_dim: int = CHAR_DIM, hidden: int = 384):
        super().__init__()
        self.vocab_size = vocab_size
        self.in_proj = nn.Sequential(
            nn.Linear(char_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            for _ in range(3)
        ])
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, char_vecs: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(char_vecs)
        for blk in self.blocks:
            h = F.gelu(h + blk(h))
        return self.head(h)

    @torch.no_grad()
    def score_legibility(self, char_vecs: torch.Tensor, target_cids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          - true_prob: P(target_cid | char_vec) in [0, 1]
          - pred_cid: argmax predicted character ID
        """
        logits = self.forward(char_vecs)
        probs = F.softmax(logits, dim=-1)
        pred_cid = logits.argmax(dim=-1)
        true_prob = probs.gather(-1, target_cids.unsqueeze(-1)).squeeze(-1)
        return true_prob, pred_cid
