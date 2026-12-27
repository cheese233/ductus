"""
Stage 2A: Atomic Stroke Codebook + KAN (1st-order B-Spline) gvar Decoder.

Distills Teacher-generated character trajectories into:
  1. A shared Atomic Stroke Codebook of C canonical strokes (16 pts + pen speed + entry/exit anchors).
  2. Per-character stroke recipes: V=8 learned contextual variants per character, each a sequence
     of 1..3 atomic stroke IDs + advance width + per-stroke micro-offsets.
  3. Exact OpenType gvar KAN 1st-order B-Spline deltas (12 overlapping tent regions along SEED)
     fitted via ridge regression so every atomic stroke smoothly deforms with SEED.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.cluster.vq import kmeans2

from src.data.deepwriting import (
    CHAR_DIM,
    COORD_SCALE,
    MAX_STROKES,
    POINTS_PER_STROKE,
    STROKE_DIM,
    decode_char_vector,
)

NUM_KAN_KNOTS = 12


def tent_basis_matrix(norm_seeds: np.ndarray, num_knots: int = NUM_KAN_KNOTS) -> np.ndarray:
    """
    Evaluate the exact OpenType gvar tent basis matrix B[s, k] for normalized SEED in [0, 1].
    Matches fontTools TupleVariation({"SEED": (start, peak, end)}) identically.
    """
    knots = np.array([k / num_knots for k in range(1, num_knots + 1)], dtype=np.float64)
    B = np.zeros((len(norm_seeds), num_knots), dtype=np.float64)
    for idx, peak in enumerate(knots):
        start = 0.0 if idx == 0 else knots[idx - 1]
        end = 1.0 if idx == num_knots - 1 else knots[idx + 1]
        for s_i, x in enumerate(norm_seeds):
            if x <= start or (x >= end and end < 1.0):
                val = 0.0
            elif x == peak:
                val = 1.0
            elif x < peak:
                val = (x - start) / max(peak - start, 1e-8)
            else:
                val = 1.0 if end == peak else (end - x) / max(end - peak, 1e-8)
            B[s_i, idx] = max(0.0, min(1.0, val))
    return B


def _safe_kmeans(data: np.ndarray, k: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Run k-means++ with safe fallback when len(data) <= k."""
    rng = np.random.default_rng(seed)
    n = len(data)
    if n == 0:
        raise ValueError("Cannot cluster empty data")
    if n <= k:
        # Repeat samples with tiny jitter to fill k centroids
        idxs = np.arange(k) % n
        centroids = data[idxs].copy()
        if n < k:
            centroids[n:] += rng.normal(0.0, 1e-3, size=centroids[n:].shape)
        labels = np.arange(n)
        return centroids.astype(np.float32), labels.astype(np.int32)
    centroids, labels = kmeans2(data.astype(np.float32), k, minit="++", iter=25, seed=seed)
    return centroids.astype(np.float32), labels.astype(np.int32)


def build_stroke_codebook_and_recipes(
    char_ids_flat: np.ndarray,
    char_vecs_flat: np.ndarray,
    seed_bins_flat: np.ndarray,
    alphabet: np.ndarray,
    num_variants: int = 8,
    codebook_size: int = 320,
    num_seed_bins: int = 32,
    num_kan_knots: int = NUM_KAN_KNOTS,
    ridge_lambda: float = 0.5,
) -> Dict[str, np.ndarray]:
    """
    Build:
      - Atomic stroke codebook: (C, 16, 2) base coordinates + (C, 16) base speeds
      - KAN gvar deltas: (C, num_kan_knots, 16, 2) exact tent-basis control-point deltas
      - Character variant recipes: (V_vocab, num_variants, MAX_STROKES) stroke IDs (-1 = inactive)
      - Character variant advances: (V_vocab, num_variants) float32 UPM advance widths
      - Variant labels for every input sample: (N,) int32 in [0..num_variants-1]
        (used as distillation targets for the Discrete Flow Matching Student!)
    """
    vocab_size = len(alphabet)
    n_samples = len(char_ids_flat)
    sample_variant_labels = np.zeros(n_samples, dtype=np.int32)

    # Step 1: Per-character clustering into num_variants contextual stroke-topologies
    # Each variant centroid holds (MAX_STROKES, 16, 2) coords, (MAX_STROKES, 16) speeds,
    # (MAX_STROKES,) active flags, and advance_x.
    char_var_strokes: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    char_var_adv = np.full((vocab_size, num_variants), 420.0, dtype=np.float32)

    all_variant_stroke_feats = []  # flattened (16*2,) coords for codebook clustering
    all_variant_stroke_speeds = []
    all_variant_stroke_keys = []   # (cid, v, slot_m)

    # Also collect raw strokes per (cid, v, seed_bin) for fitting KAN gvar deltas!
    raw_by_key_seed: Dict[Tuple[int, int, int], List[Tuple[int, np.ndarray]]] = {}

    for cid in range(1, vocab_size):
        idxs = np.where(char_ids_flat == cid)[0]
        if len(idxs) == 0:
            continue
        vecs = char_vecs_flat[idxs]
        # Cluster on stroke x,y + active flags (ignore speed for topology clustering)
        feat_cols = []
        for m in range(MAX_STROKES):
            base = m * STROKE_DIM
            feat_cols.extend(range(base, base + 2 * POINTS_PER_STROKE))
            feat_cols.append(base + 3 * POINTS_PER_STROKE)
        cluster_feats = vecs[:, feat_cols]

        centroids_full, labels = _safe_kmeans(cluster_feats, num_variants, seed=42 + cid)
        sample_variant_labels[idxs] = labels

        for v in range(num_variants):
            v_mask = labels == v
            if not np.any(v_mask):
                # Fallback to nearest sample
                v_vecs = vecs[:1]
                v_seeds = seed_bins_flat[idxs[:1]]
            else:
                v_vecs = vecs[v_mask]
                v_seeds = seed_bins_flat[idxs[v_mask]]

            mean_vec = np.mean(v_vecs, axis=0)
            decoded_strokes, adv_x = decode_char_vector(mean_vec, active_thresh=0.45)
            char_var_adv[cid, v] = adv_x
            char_var_strokes[(cid, v)] = decoded_strokes

            for m, (pts, spd) in enumerate(decoded_strokes):
                all_variant_stroke_feats.append(pts.reshape(-1))
                all_variant_stroke_speeds.append(spd)
                all_variant_stroke_keys.append((cid, v, m))
                raw_by_key_seed[(cid, v, m)] = []

            # Collect individual samples' stroke m coordinates by seed_bin for KAN fitting
            for s_vec, s_bin in zip(v_vecs, v_seeds):
                for m in range(len(decoded_strokes)):
                    base = m * STROKE_DIM
                    if s_vec[base + 3 * POINTS_PER_STROKE] >= 0.35 or m == 0:
                        xs = s_vec[base : base + POINTS_PER_STROKE] * COORD_SCALE
                        ys = s_vec[base + POINTS_PER_STROKE : base + 2 * POINTS_PER_STROKE] * COORD_SCALE
                        pts_sample = np.stack([xs, ys], axis=-1)
                        raw_by_key_seed[(cid, v, m)].append((int(s_bin), pts_sample))

    # Step 2: Cluster all character-variant strokes into a shared Atomic Stroke Codebook of size C
    stroke_mat = np.stack(all_variant_stroke_feats, axis=0).astype(np.float32)  # (N_st, 32)
    speed_mat = np.stack(all_variant_stroke_speeds, axis=0).astype(np.float32)  # (N_st, 16)
    actual_C = min(codebook_size, len(stroke_mat))
    cb_coords_flat, cb_assign = _safe_kmeans(stroke_mat, actual_C, seed=1337)
    cb_coords = cb_coords_flat.reshape(actual_C, POINTS_PER_STROKE, 2)

    # Average speed per codebook stroke
    cb_speeds = np.full((actual_C, POINTS_PER_STROKE), 0.5, dtype=np.float32)
    for k in range(actual_C):
        k_mask = cb_assign == k
        if np.any(k_mask):
            cb_speeds[k] = np.mean(speed_mat[k_mask], axis=0)

    # Map each (cid, v) -> sequence of atomic stroke IDs in [0..actual_C-1] (or -1 if unused)
    char_var_recipe = np.full((vocab_size, num_variants, MAX_STROKES), -1, dtype=np.int32)
    # Also compute per-slot (dx, dy) alignment offset from codebook centroid to variant target
    # so shared strokes land at the exact right position inside every letter!
    char_var_offset = np.zeros((vocab_size, num_variants, MAX_STROKES, 2), dtype=np.float32)

    key_to_cb: Dict[Tuple[int, int, int], int] = {}
    for idx_st, key in enumerate(all_variant_stroke_keys):
        cid, v, m = key
        k = int(cb_assign[idx_st])
        char_var_recipe[cid, v, m] = k
        key_to_cb[key] = k
        target_pts = stroke_mat[idx_st].reshape(POINTS_PER_STROKE, 2)
        delta_origin = np.mean(target_pts - cb_coords[k], axis=0)
        char_var_offset[cid, v, m] = delta_origin

    # Step 3: Fit KAN 1st-order B-Spline gvar deltas for each atomic stroke k along SEED [0..1]
    norm_bins = (np.arange(num_seed_bins, dtype=np.float64) + 0.5) / num_seed_bins
    B_mat = tent_basis_matrix(norm_bins, num_knots=num_kan_knots)  # (num_seed_bins, num_kan_knots)
    # Collect residuals (sample_pts - cb_coords[k]) grouped by (k, seed_bin)
    cb_bin_sums = np.zeros((actual_C, num_seed_bins, POINTS_PER_STROKE, 2), dtype=np.float64)
    cb_bin_cnts = np.zeros((actual_C, num_seed_bins), dtype=np.float64)

    for key, k in key_to_cb.items():
        cid, v, m = key
        off = char_var_offset[cid, v, m]
        for s_bin, pts_sample in raw_by_key_seed.get(key, []):
            if 0 <= s_bin < num_seed_bins:
                res = pts_sample - (cb_coords[k] + off)
                cb_bin_sums[k, s_bin] += res
                cb_bin_cnts[k, s_bin] += 1.0

    # Solve ridge regression: (B^T W B + lambda I) theta = B^T W Y
    # Clamp deltas to [-75, 75] UPM to prevent self-intersection / wild artifacts
    kan_deltas = np.zeros((actual_C, num_kan_knots, POINTS_PER_STROKE, 2), dtype=np.float32)
    reg_eye = ridge_lambda * np.eye(num_kan_knots, dtype=np.float64)
    for k in range(actual_C):
        w = cb_bin_cnts[k]
        valid_bins = w > 0
        if np.sum(valid_bins) < 2:
            continue
        Y = np.zeros((num_seed_bins, POINTS_PER_STROKE * 2), dtype=np.float64)
        Y[valid_bins] = (cb_bin_sums[k, valid_bins] / w[valid_bins, None, None]).reshape(-1, POINTS_PER_STROKE * 2)
        W = np.diag(np.minimum(w, 10.0))
        lhs = B_mat.T @ W @ B_mat + reg_eye
        rhs = B_mat.T @ W @ Y
        theta = np.linalg.solve(lhs, rhs)
        kan_deltas[k] = np.clip(theta.reshape(num_kan_knots, POINTS_PER_STROKE, 2), -45.0, 45.0).astype(np.float32)

    return {
        "cb_coords": cb_coords,                 # (C, 16, 2) float32 in UPM
        "cb_speeds": cb_speeds,                 # (C, 16) float32
        "kan_deltas": kan_deltas,               # (C, 12, 16, 2) float32 in UPM
        "char_var_recipe": char_var_recipe,     # (V, 8, 3) int32 stroke IDs (-1 inactive)
        "char_var_offset": char_var_offset,     # (V, 8, 3, 2) float32 micro-offsets in UPM
        "char_var_adv": char_var_adv,           # (V, 8) float32 advance_x in UPM
        "sample_variant_labels": sample_variant_labels,  # (N,) int32
    }
