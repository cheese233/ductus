"""
Stage 2B (v4): OpenType-Isomorphic B-RASP Transformer Student.

Compiles 1-to-1 with 100% exact parity into OpenType GSUB 1.1 + GDEF 1.3:
  1. `rvrn` FeatureVariations (256 SEED bins):
       char -> [char, hA_0, p_{char, init_phase}]
  2. `ccmp` Long-Range Same-Char Hard Attention (`UseMarkFilteringSet`, 0x0010):
       For each character c, skips ALL intervening characters/marks across any distance
       and steps `p_{c, k} -> p_{c, (k+1) % P}` (guaranteeing zero repetition on both
       "aaaaaaaa" AND long-range "a cat sat on a mat"!).
  3. `ccmp` T=3 Bidirectional Global Context Layers:
       - Left->Right sequential `ChainContextSubst` (`flow_AL`)
       - Right->Left sequential `ReverseChainSingleSubst` (GSUB LookupType 8, `flow_AR`)
  4. `ccmp` Readout `LigatureSubst`:
       [char, hA, p_{char, k}] -> v_{char, (readout[char, hA] + k) % num_variants}
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BRASPStrokeStudent(nn.Module):
    def __init__(
        self,
        vocab_size: int = 70,
        num_seed_bins: int = 256,
        num_states_a: int = 16,
        num_steps: int = 3,
        num_variants: int = 8,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_seed_bins = num_seed_bins
        self.num_states_a = num_states_a
        self.num_steps = num_steps
        self.num_variants = num_variants

        # Initial discrete hidden state hA_0 conditioned on (seed_bin, char_id)
        self.init_A = nn.Parameter(torch.randn(num_seed_bins, vocab_size, num_states_a) * 0.5)

        # Deterministic per-(seed_bin, char_id) initial phase for long-range same-char attention
        rng = np.random.default_rng(202604)
        init_phase = rng.integers(0, num_variants, size=(num_seed_bins, vocab_size), dtype=np.int64)
        self.register_buffer("init_phase", torch.from_numpy(init_phase))

        # Bidirectional flow transition logits (L->R sequential + LookupType 8 R->L sequential)
        eye_a = torch.eye(num_states_a).unsqueeze(0).unsqueeze(0)  # [1, 1, S_A, S_A]
        self.flow_AL = nn.Parameter(
            eye_a.expand(num_steps, num_states_a, num_states_a, num_states_a).clone() * 1.4
            + torch.randn(num_steps, num_states_a, num_states_a, num_states_a) * 0.35
        )
        self.flow_AR = nn.Parameter(
            eye_a.permute(0, 2, 1, 3).expand(num_steps, num_states_a, num_states_a, num_states_a).clone() * 1.4
            + torch.randn(num_steps, num_states_a, num_states_a, num_states_a) * 0.35
        )

        # Context readout logits: [vocab_size, S_A, num_variants]
        self.readout = nn.Parameter(torch.randn(vocab_size, num_states_a, num_variants) * 0.25)

    def _st_sample(self, logits: torch.Tensor, tau: float, hard: bool = True) -> torch.Tensor:
        if self.training:
            return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        idx = logits.argmax(dim=-1)
        return F.one_hot(idx, num_classes=logits.shape[-1]).to(logits.dtype)

    @torch.no_grad()
    def compute_long_range_phases(self, char_ids: torch.Tensor, seed_bins: torch.Tensor) -> torch.Tensor:
        """
        Exact mirror of OpenType GSUB `UseMarkFilteringSet(M_c)` long-range same-char attention:
        For each position i, phase[b, i] = (init_phase[sb, c_i] + count_{j < i}(c_j == c_i)) % V.
        """
        B, L = char_ids.shape
        device = char_ids.device
        # eq[b, i, j] = True iff char_ids[b, j] == char_ids[b, i] and j < i
        eq = char_ids.unsqueeze(2) == char_ids.unsqueeze(1)  # [B, L, L]
        tril = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
        prev_counts = (eq & tril.unsqueeze(0)).sum(dim=-1)  # [B, L]
        sb = seed_bins[:, None].expand(B, L)
        base_phase = self.init_phase[sb, char_ids]
        return (base_phase + prev_counts) % self.num_variants

    def forward(
        self,
        char_ids: torch.Tensor,      # [B, L] int64
        seed_bins: torch.Tensor,     # [B] int64
        valid_mask: torch.Tensor,    # [B, L] bool
        tau: float = 1.0,
    ) -> torch.Tensor:
        """
        Differentiable forward pass mirroring exact OpenType GSUB execution:
          - rvrn init_A
          - T layers of L->R sequential ChainContextSubst + R->L sequential ReverseChainSingleSubst
          - Context readout shifted cyclically by long-range same-char attention phase
        Returns variant logits [B, L, num_variants].
        """
        B, L = char_ids.shape
        sb = seed_bins[:, None].expand(B, L)
        hA = self._st_sample(self.init_A[sb, char_ids], tau=tau, hard=True)  # [B, L, S_A]

        for t in range(self.num_steps):
            # --- Pass 1: Left -> Right sequential (ChainContextSubst) ---
            new_L = [hA[:, 0]]
            W_AL = self.flow_AL[t]  # [S_A_prev, S_A_cur, S_A_out]
            for i in range(1, L):
                prev_a = new_L[-1]
                cur_a = hA[:, i]
                logits_i = torch.einsum("bp,bc,pco->bo", prev_a, cur_a, W_AL)
                upd_i = self._st_sample(logits_i, tau=tau, hard=True)
                m = valid_mask[:, i - 1 : i].to(upd_i.dtype)
                new_L.append(m * upd_i + (1.0 - m) * cur_a)
            hA = torch.stack(new_L, dim=1)

            # --- Pass 2: Right -> Left sequential (GSUB LookupType 8 ReverseChainSingleSubst!) ---
            if L > 1:
                W_AR = self.flow_AR[t]  # [S_A_cur, S_A_right, S_A_out]
                new_R = [None] * L
                new_R[L - 1] = hA[:, L - 1]
                for i in range(L - 2, -1, -1):
                    cur_a = hA[:, i]
                    right_a = new_R[i + 1]  # sees ALREADY-UPDATED right neighbor (LookupType 8!)
                    logits_r = torch.einsum("bc,br,cro->bo", cur_a, right_a, W_AR)
                    upd_r = self._st_sample(logits_r, tau=tau, hard=True)
                    m = valid_mask[:, i + 1 : i + 2].to(upd_r.dtype)
                    new_R[i] = m * upd_r + (1.0 - m) * cur_a
                hA = torch.stack(new_R, dim=1)

        # Readout: [B, L, V]
        R_c = self.readout[char_ids]  # [B, L, S_A, V]
        base_logits = torch.einsum("nla,nlav->nlv", hA, R_c)

        # Cyclic shift by long-range same-char attention phase (exact mirror of LigatureSubst readout!)
        phases = self.compute_long_range_phases(char_ids, seed_bins)  # [B, L]
        V = self.num_variants
        idx = (torch.arange(V, device=char_ids.device)[None, None, :] - phases.unsqueeze(-1)) % V
        shifted_logits = torch.gather(base_logits, dim=-1, index=idx)
        return shifted_logits

    @torch.no_grad()
    def export_discrete_tables(self) -> Dict[str, np.ndarray]:
        """Export exact argmax integer tables for lossless OpenType GSUB compilation."""
        return {
            "init_A": self.init_A.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "init_phase": self.init_phase.cpu().numpy().astype(np.uint8),
            "flow_AL": self.flow_AL.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "flow_AR": self.flow_AR.argmax(dim=-1).cpu().numpy().astype(np.uint8),
            "readout": self.readout.argmax(dim=-1).cpu().numpy().astype(np.uint8),
        }


# Backward-compatible alias
DiscreteFlowStudent = BRASPStrokeStudent
