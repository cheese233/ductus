"""
Stage 2A: Legibility-Verified Atomic Stroke Codebook + Symmetric 64-Knot KAN gvar Decoder.

Upgrades:
  1. Full symmetric OpenType F2DOT14 range [-1.0, +1.0] (fvar SEED in [0..32767], default=16384)
     with 64 overlapping KAN 1st-order B-Spline tent regions (32 negative + 32 positive, none
     crossing 0.0 per OpenType gvar spec).
  2. Post-Quantization Critic Repair: verifies every quantized character variant recipe against
     the trained StrokeLegibilityCritic and splits/dedicates any stroke whose codebook merge
     causes character confusion (eliminating 'w' -> 'o' or 'a' -> 'u' artifacts).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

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

NUM_KAN_KNOTS = 64  # 32 negative in [-1, 0] + 32 positive in [0, +1]


def symmetric_tent_specs(num_knots: int = NUM_KAN_KNOTS) -> List[Tuple[float, float, float]]:
    """
    Build OpenType-spec-compliant symmetric tent regions (start, peak, end) covering [-1.0, +1.0]
    with zero at default=0.0 (no region crosses 0.0).
    """
    half = num_knots // 2
    assert half * 2 == num_knots and half >= 2
    specs: List[Tuple[float, float, float]] = []
    # Negative half: peaks at -half/half (-1.0) up to -1/half
    for k in range(half, 0, -1):
        peak = -k / half
        start = -1.0 if k == half else -(k + 1) / half
        end = -(k - 1) / half
        specs.append((start, peak, end))
    # Positive half: peaks at +1/half up to +half/half (+1.0)
    for k in range(1, half + 1):
        peak = k / half
        start = (k - 1) / half
        end = 1.0 if k == half else (k + 1) / half
        specs.append((start, peak, end))
    return specs


def tent_basis_matrix(norm_seeds: np.ndarray, num_knots: int = NUM_KAN_KNOTS) -> np.ndarray:
    """
    Evaluate exact OpenType gvar tent basis matrix B[s, k] for normalized SEED in [-1.0, +1.0].
    Matches fontTools TupleVariation({"SEED": (start, peak, end)}) identically.
    """
    specs = symmetric_tent_specs(num_knots)
    B = np.zeros((len(norm_seeds), num_knots), dtype=np.float64)
    for idx, (start, peak, end) in enumerate(specs):
        for s_i, x in enumerate(norm_seeds):
            if peak < 0.0:
                # Negative tent: start <= peak < end <= 0
                if x < start or x >= end:
                    val = 0.0
                elif x == peak:
                    val = 1.0
                elif x < peak:
                    val = 1.0 if start == peak else (x - start) / max(peak - start, 1e-8)
                else:
                    val = (end - x) / max(end - peak, 1e-8)
            else:
                # Positive tent: 0 <= start < peak <= end
                if x <= start or x > end:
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
    rng = np.random.default_rng(seed)
    n = len(data)
    if n == 0:
        raise ValueError("Cannot cluster empty data")
    if n <= k:
        idxs = np.arange(k) % n
        centroids = data[idxs].copy()
        if n < k:
            centroids[n:] += rng.normal(0.0, 1e-3, size=centroids[n:].shape)
        labels = np.arange(n)
        return centroids.astype(np.float32), labels.astype(np.int32)
    centroids, labels = kmeans2(data.astype(np.float32), k, minit="++", iter=30, seed=seed)
    return centroids.astype(np.float32), labels.astype(np.int32)


def _encode_reconstructed_char(
    strokes: List[Tuple[np.ndarray, np.ndarray]],
    adv_x: float,
) -> np.ndarray:
    """Re-encode quantized UPM strokes back into CHAR_DIM for Critic verification."""
    vec = np.zeros(CHAR_DIM, dtype=np.float32)
    all_y = []
    for m, (pts, spd) in enumerate(strokes[:MAX_STROKES]):
        base = m * STROKE_DIM
        vec[base : base + POINTS_PER_STROKE] = pts[:, 0] / COORD_SCALE
        vec[base + POINTS_PER_STROKE : base + 2 * POINTS_PER_STROKE] = pts[:, 1] / COORD_SCALE
        vec[base + 2 * POINTS_PER_STROKE : base + 3 * POINTS_PER_STROKE] = spd
        vec[base + 3 * POINTS_PER_STROKE] = 1.0
        all_y.append(pts[:, 1])
    vec[-2] = np.clip(adv_x, 140.0, 1050.0) / COORD_SCALE
    vec[-1] = float(np.median(np.concatenate(all_y))) / COORD_SCALE if all_y else 0.0
    return vec


def build_stroke_codebook_and_recipes(
    char_ids_flat: np.ndarray,
    char_vecs_flat: np.ndarray,
    seed_bins_flat: np.ndarray,
    alphabet: np.ndarray,
    num_variants: int = 12,
    codebook_size: int = 640,
    num_seed_bins: int = 256,
    num_kan_knots: int = NUM_KAN_KNOTS,
    ridge_lambda: float = 0.8,
    critic_fn: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """
    Build legibility-verified Atomic Stroke Codebook + symmetric 64-knot KAN gvar deltas.
    `critic_fn(vecs_np, cids_np) -> (true_probs, pred_cids)` optionally verifies every
    quantized character variant and splits strokes whenever quantization causes misreading!
    """
    vocab_size = len(alphabet)
    n_samples = len(char_ids_flat)
    sample_variant_labels = np.zeros(n_samples, dtype=np.int32)

    char_var_strokes: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    char_var_adv = np.full((vocab_size, num_variants), 420.0, dtype=np.float32)

    all_variant_stroke_feats = []
    all_variant_stroke_speeds = []
    all_variant_stroke_keys = []
    raw_by_key_seed: Dict[Tuple[int, int, int], List[Tuple[int, np.ndarray]]] = {}

    for cid in range(1, vocab_size):
        idxs = np.where(char_ids_flat == cid)[0]
        if len(idxs) == 0:
            continue
        vecs = char_vecs_flat[idxs]
        feat_cols = []
        for m in range(MAX_STROKES):
            base = m * STROKE_DIM
            feat_cols.extend(range(base, base + 2 * POINTS_PER_STROKE))
            feat_cols.append(base + 3 * POINTS_PER_STROKE)
        feat_cols.append(CHAR_DIM - 2)  # include real advance_x so ligature variants cluster cleanly!
        cluster_feats = vecs[:, feat_cols]

        _, labels = _safe_kmeans(cluster_feats, num_variants, seed=42 + cid)
        sample_variant_labels[idxs] = labels

        for v in range(num_variants):
            v_mask = labels == v
            if not np.any(v_mask):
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

            for s_vec, s_bin in zip(v_vecs, v_seeds):
                for m in range(len(decoded_strokes)):
                    base = m * STROKE_DIM
                    if s_vec[base + 3 * POINTS_PER_STROKE] >= 0.35 or m == 0:
                        xs = s_vec[base : base + POINTS_PER_STROKE] * COORD_SCALE
                        ys = s_vec[base + POINTS_PER_STROKE : base + 2 * POINTS_PER_STROKE] * COORD_SCALE
                        raw_by_key_seed[(cid, v, m)].append((int(s_bin), np.stack([xs, ys], axis=-1)))

    # Step 2: Initial shared Atomic Stroke Codebook clustering
    stroke_mat = np.stack(all_variant_stroke_feats, axis=0).astype(np.float32)
    speed_mat = np.stack(all_variant_stroke_speeds, axis=0).astype(np.float32)
    actual_C = min(codebook_size, len(stroke_mat))
    cb_coords_flat, cb_assign = _safe_kmeans(stroke_mat, actual_C, seed=1337)
    cb_coords_list = list(cb_coords_flat.reshape(actual_C, POINTS_PER_STROKE, 2))
    cb_speeds_list = []
    for k in range(actual_C):
        k_mask = cb_assign == k
        cb_speeds_list.append(
            np.mean(speed_mat[k_mask], axis=0).astype(np.float32)
            if np.any(k_mask)
            else np.full((POINTS_PER_STROKE,), 0.5, dtype=np.float32)
        )

    char_var_recipe = np.full((vocab_size, num_variants, MAX_STROKES), -1, dtype=np.int32)
    key_to_cb: Dict[Tuple[int, int, int], int] = {}
    key_to_target: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for idx_st, key in enumerate(all_variant_stroke_keys):
        cid, v, m = key
        k = int(cb_assign[idx_st])
        char_var_recipe[cid, v, m] = k
        key_to_cb[key] = k
        key_to_target[key] = (
            stroke_mat[idx_st].reshape(POINTS_PER_STROKE, 2),
            speed_mat[idx_st],
        )

    # Step 2.5: Post-Quantization Legibility Critic Repair!
    # Check EVERY (cid, v) variant after codebook quantization; if quantization causes
    # the Legibility Critic to misread the character OR introduces >48 UPM RMS error,
    # dedicate clean unmerged strokes so 'w' NEVER turns into 'o'!
    repaired_variants = 0
    if critic_fn is not None:
        check_keys = []
        check_vecs = []
        check_cids = []
        for cid in range(1, vocab_size):
            for v in range(num_variants):
                rec = [int(s) for s in char_var_recipe[cid, v] if int(s) >= 0]
                if not rec:
                    continue
                q_strokes = [(cb_coords_list[s], cb_speeds_list[s]) for s in rec]
                check_keys.append((cid, v))
                check_vecs.append(_encode_reconstructed_char(q_strokes, float(char_var_adv[cid, v])))
                check_cids.append(cid)

        if check_vecs:
            probs, preds = critic_fn(np.stack(check_vecs, axis=0), np.array(check_cids, dtype=np.int32))
            for (cid, v), prob, pred in zip(check_keys, probs, preds):
                rec = [int(s) for s in char_var_recipe[cid, v] if int(s) >= 0]
                # Also check RMS quantization distortion
                max_rms = 0.0
                for m, sid in enumerate(rec):
                    tgt_pts, _ = key_to_target[(cid, v, m)]
                    rms = float(np.sqrt(np.mean((cb_coords_list[sid] - tgt_pts) ** 2)))
                    max_rms = max(max_rms, rms)
                if int(pred) != cid or float(prob) < 0.55 or max_rms > 48.0:
                    repaired_variants += 1
                    for m in range(len(rec)):
                        tgt_pts, tgt_spd = key_to_target[(cid, v, m)]
                        new_sid = len(cb_coords_list)
                        cb_coords_list.append(tgt_pts.copy())
                        cb_speeds_list.append(tgt_spd.copy())
                        char_var_recipe[cid, v, m] = new_sid
                        key_to_cb[(cid, v, m)] = new_sid
        print(f"  [Post-Quantization Critic Repair] Repaired {repaired_variants}/{len(check_keys)} variants -> final codebook C={len(cb_coords_list)}")

    cb_coords = np.stack(cb_coords_list, axis=0).astype(np.float32)
    cb_speeds = np.stack(cb_speeds_list, axis=0).astype(np.float32)
    final_C = len(cb_coords)

    # Step 3: Fit Symmetric 64-Knot KAN 1st-order B-Spline gvar deltas across [-1.0, +1.0]
    # Map seed_bin b in [0..num_seed_bins-1] -> normalized coordinate in [-1.0, +1.0]
    norm_bins = -1.0 + 2.0 * (np.arange(num_seed_bins, dtype=np.float64) + 0.5) / num_seed_bins
    B_mat = tent_basis_matrix(norm_bins, num_knots=num_kan_knots)  # (num_seed_bins, 64)

    cb_bin_sums = np.zeros((final_C, num_seed_bins, POINTS_PER_STROKE, 2), dtype=np.float64)
    cb_bin_cnts = np.zeros((final_C, num_seed_bins), dtype=np.float64)

    for key, k in key_to_cb.items():
        for s_bin, pts_sample in raw_by_key_seed.get(key, []):
            if 0 <= s_bin < num_seed_bins:
                res = pts_sample - cb_coords[k]
                cb_bin_sums[k, s_bin] += res
                cb_bin_cnts[k, s_bin] += 1.0

    # Smooth ridge regression with second-difference smoothness penalty across adjacent knots
    kan_deltas = np.zeros((final_C, num_kan_knots, POINTS_PER_STROKE, 2), dtype=np.float32)
    reg_eye = ridge_lambda * np.eye(num_kan_knots, dtype=np.float64)
    # Add gentle 1st-order smoothness penalty between adjacent knots within each half
    D = np.zeros((num_kan_knots - 2, num_kan_knots), dtype=np.float64)
    half = num_kan_knots // 2
    row = 0
    for j in range(half - 1):
        D[row, j] = -1.0
        D[row, j + 1] = 1.0
        row += 1
    for j in range(half, num_kan_knots - 1):
        D[row, j] = -1.0
        D[row, j + 1] = 1.0
        row += 1
    reg_mat = reg_eye + 1.5 * (D.T @ D)

    for k in range(final_C):
        w = cb_bin_cnts[k]
        valid_bins = w > 0
        if np.sum(valid_bins) < 2:
            continue
        Y = np.zeros((num_seed_bins, POINTS_PER_STROKE * 2), dtype=np.float64)
        Y[valid_bins] = (cb_bin_sums[k, valid_bins] / w[valid_bins, None, None]).reshape(-1, POINTS_PER_STROKE * 2)
        W = np.diag(np.minimum(w, 8.0))
        lhs = B_mat.T @ W @ B_mat + reg_mat
        rhs = B_mat.T @ W @ Y
        theta = np.linalg.solve(lhs, rhs)
        # Wider +/-80 UPM range for rich, expressive SEED variation!
        kan_deltas[k] = np.clip(theta.reshape(num_kan_knots, POINTS_PER_STROKE, 2), -80.0, 80.0).astype(np.float32)

    char_var_offset = np.zeros((vocab_size, num_variants, MAX_STROKES, 2), dtype=np.float32)
    return {
        "cb_coords": cb_coords,
        "cb_speeds": cb_speeds,
        "kan_deltas": kan_deltas,
        "char_var_recipe": char_var_recipe,
        "char_var_offset": char_var_offset,
        "char_var_adv": char_var_adv,
        "sample_variant_labels": sample_variant_labels,
    }
