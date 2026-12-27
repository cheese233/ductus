"""
Stage 2B: OpenType-Isomorphic Discrete Flow Matching Student.

Every learnable tensor in this PyTorch module compiles 1-to-1 into OpenType GSUB v1.1:
  - init_A [B_seed, V_char, S_A]  -> FeatureVariations (rvrn) MultipleSubst init hA_0
  - init_B [B_seed, V_char, S_B]  -> FeatureVariations (rvrn) MultipleSubst init hB_0
  - flow_AL [T, S_A, S_A, S_A]    -> ccmp ChainContextSubst Left->Center pass on hA
  - flow_AR [T, S_A, S_A, S_A]    -> ccmp ChainContextSubst Right->Center pass on hA
  - flow_BL [T, S_B, S_B, S_B]    -> ccmp ChainContextSubst Left->Center pass on hB
  - readout [V_char, S_A, S_B, V] -> ccmp LigatureSubst [char, hA, hB] -> variant glyph

Trained with Straight-Through Gumbel-Softmax so that argmax export achieves 100%
exact parity between PyTorch discrete inference and HarfBuzz/CoreText shaping.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscreteFlowStudent(nn.Module):
    def __init__(
        self,
        vocab_size: int = 70,
        num_seed_bins: int = 32,
        num_states_a: int = 32,
        num_states_b: int = 16,
        num_steps: int = 6,
        num_variants: int = 8,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_seed_bins = num_seed_bins
        self.num_states_a = num_states_a
        self.num_states_b = num_states_b
        self.num_steps = num_steps
        self.num_variants = num_variants

        # Initial discrete state distributions conditioned on (seed_bin, char_id)
        self.init_A = nn.Parameter(torch.randn(num_seed_bins, vocab_size, num_states_a) * 0.5)
        self.init_B = nn.Parameter(torch.randn(num_seed_bins, vocab_size, num_states_b) * 0.5)

        # Factorized bidirectional flow transition logits
        # Initialize close to identity on current state + small noise for smooth gradient flow
        eye_a = torch.eye(num_states_a).unsqueeze(0).unsqueeze(0)  # [1, 1, S_A, S_A]
        eye_b = torch.eye(num_states_b).unsqueeze(0).unsqueeze(0)  # [1, 1, S_B, S_B]

        # flow_AL[t, prev_a, cur_a, next_a]
        self.flow_AL = nn.Parameter(
            eye_a.expand(num_steps, num_states_a, num_states_a, num_states_a).clone() * 1.5
            + torch.randn(num_steps, num_states_a, num_states_a, num_states_a) * 0.3
        )
        # flow_AR[t, cur_a, right_a, next_a]
        self.flow_AR = nn.Parameter(
            eye_a.permute(0, 2, 1, 3).expand(num_steps, num_states_a, num_states_a, num_states_a).clone() * 1.5
            + torch.randn(num_steps, num_states_a, num_states_a, num_states_a) * 0.3
        )
        # flow_BL[t, prev_b, cur_b, next_b] — anti-repetition rhythm head!
        # Initialize with cyclic shift bias (+1 mod S_B) when prev_b == cur_b so repeated letters diverge!
        init_bl = torch.randn(num_steps, num_states_b, num_states_b, num_states_b) * 0.3
        for t in range(num_steps):
            for p in range(num_states_b):
                for c in range(num_states_b):
                    target = (c + 1) % num_states_b if p == c else c
                    init_bl[t, p, c, target] += 1.5
        self.flow_BL = nn.Parameter(init_bl)

        # Readout logits: [vocab_size, S_A, S_B, num_variants]
        self.readout = nn.Parameter(torch.randn(vocab_size, num_states_a, num_states_b, num_variants) * 0.2)

    def _st_sample(self, logits: torch.Tensor, tau: float, hard: bool = True) -> torch.Tensor:
        if self.training:
            return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        idx = logits.argmax(dim=-1)
        return F.one_hot(idx, num_classes=logits.shape[-1]).to(logits.dtype)

    def forward(
        self,
        char_ids: torch.Tensor,      # [B, L] int64
        seed_bins: torch.Tensor,     # [B] int64
        valid_mask: torch.Tensor,    # [B, L] bool
        tau: float = 1.0,
    ) -> torch.Tensor:
        """
        Differentiable forward pass mirroring exact OpenType GSUB left-to-right pass order.
        Returns variant logits [B, L, num_variants].
        """
        B, L = char_ids.shape
        device = char_ids.device

        # 1. rvrn FeatureVariations init: [B, L, S_A], [B, L, S_B]
        sb = seed_bins[:, None].expand(B, L)
        hA_logits = self.init_A[sb, char_ids]
        hB_logits = self.init_B[sb, char_ids]
        hA = self._st_sample(hA_logits, tau=tau, hard=True)  # [B, L, S_A]
        hB = self._st_sample(hB_logits, tau=tau, hard=True)  # [B, L, S_B]

        # 2. T bidirectional Discrete Flow Matching steps
        # Note: in OpenType GSUB, Left->Center runs sequentially left-to-right (so position i sees
        # the UPDATED state of i-1), and Right->Center sees the state of i+1 (still un-updated
        # because GSUB scans left-to-right!). We mirror this EXACT scan semantics!
        for t in range(self.num_steps):
            # --- Head A: Left -> Center (sequential L->R scan, pos 0 unchanged because no backtrack) ---
            new_hA_list = [hA[:, 0]]
            W_AL = self.flow_AL[t]  # [S_A_prev, S_A_cur, S_A_out]
            for i in range(1, L):
                prev_a = new_hA_list[-1]  # [B, S_A]
                cur_a = hA[:, i]          # [B, S_A]
                logits_i = torch.einsum("bp,bc,pco->bo", prev_a, cur_a, W_AL)
                upd_i = self._st_sample(logits_i, tau=tau, hard=True)
                # Keep original if previous char wasn't valid
                m = valid_mask[:, i - 1 : i].to(upd_i.dtype)
                new_hA_list.append(m * upd_i + (1.0 - m) * cur_a)
            hA = torch.stack(new_hA_list, dim=1)

            # --- Head A: Right -> Center (pos i sees hA[i+1] from BEFORE update -> fully parallel!) ---
            W_AR = self.flow_AR[t]  # [S_A_cur, S_A_right, S_A_out]
            if L > 1:
                cur_a_all = hA[:, :-1]    # [B, L-1, S_A]
                right_a_all = hA[:, 1:]   # [B, L-1, S_A]
                logits_r = torch.einsum("blc,blr,cro->blo", cur_a_all, right_a_all, W_AR)
                upd_r = self._st_sample(logits_r, tau=tau, hard=True)
                m_r = valid_mask[:, 1:].unsqueeze(-1).to(upd_r.dtype)
                hA_left = m_r * upd_r + (1.0 - m_r) * cur_a_all
                hA = torch.cat([hA_left, hA[:, -1:]], dim=1)

            # --- Head B: Left -> Center (rhythm / anti-repetition) ---
            new_hB_list = [hB[:, 0]]
            W_BL = self.flow_BL[t]  # [S_B_prev, S_B_cur, S_B_out]
            for i in range(1, L):
                prev_b = new_hB_list[-1]
                cur_b = hB[:, i]
                logits_bi = torch.einsum("bp,bc,pco->bo", prev_b, cur_b, W_BL)
                upd_bi = self._st_sample(logits_bi, tau=tau, hard=True)
                m = valid_mask[:, i - 1 : i].to(upd_bi.dtype)
                new_hB_list.append(m * upd_bi + (1.0 - m) * cur_b)
            hB = torch.stack(new_hB_list, dim=1)

        # 3. Readout: [char_id, hA, hB] -> variant logits [B, L, num_variants]
        # readout_c: [B, L, S_A, S_B, V]
        R_c = self.readout[char_ids]
        variant_logits = torch.einsum("nla,nlb,nlabv->nlv", hA, hB, R_c)
        return variant_logits

    @torch.no_grad()
    def export_discrete_tables(self) -> Dict[str, np.ndarray]:
        """Export exact argmax integer tables for lossless OpenType GSUB compilation."""
        return {
            "init_A": self.init_A.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "init_B": self.init_B.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "flow_AL": self.flow_AL.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "flow_AR": self.flow_AR.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "flow_BL": self.flow_BL.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "readout": self.readout.argmax(dim=-1).cpu().numpy().astype(np.uint8),
        }
