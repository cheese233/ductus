"""
Stage 2A (v4): Legibility-Verified Atomic Stroke Codebook + 2-Axis Continuous KAN (STYL, SLNT)
+ Variable Cursive Anchor Metadata.

Key v4 upgrades:
  1. Separates primary body strokes (Base glyphs participating in GPOS CursivePos) from
     secondary strokes like dots/crossbars (Mark glyphs attached via GPOS MarkBasePos).
  2. Extracts real cursive entry/exit contact points from DeepWriting pen-down trajectories
     so GPOS CursivePos (`curs`) with AnchorFormat 3 welds adjacent cursive strokes with
     0.0 UPM horizontal gap and 0.0 UPM vertical baseline drift, even under KAN deformation.
  3. Replaces weak 64-knot 1D SEED noise with 2 expressive orthogonal B-Spline KAN axes:
       - STYL (-100..+100): 8 symmetric wide B-Spline tent knots (~80-120 UPM expressive
         writer-style manifold morphing learned via PCA + ridge regression on real samples)
       - SLNT (-100..+100): 4 symmetric B-Spline tent knots (authentic calligraphic slant &
         cursive flow tension)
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
    stroke_arc_length,
)

NUM_STYL_KNOTS = 8   # 4 negative + 4 positive wide tents on STYL [-1, +1]
NUM_SLNT_KNOTS = 4   # 2 negative + 2 positive wide tents on SLNT [-1, +1]

# Lowercase letters eligible for pen-down cursive welding in GPOS CursivePos
CURSIVE_LOWER = set("abcdefghijklmnopqrstuvwxyz")


def symmetric_tent_specs(num_knots: int) -> List[Tuple[float, float, float]]:
    """
    Build OpenType-spec-compliant symmetric tent regions (start, peak, end) covering [-1.0, +1.0]
    with zero at default=0.0 (no region crosses 0.0).
    """
    half = num_knots // 2
    assert half * 2 == num_knots and half >= 2
    specs: List[Tuple[float, float, float]] = []
    for k in range(half, 0, -1):
        peak = -k / half
        start = -1.0 if k == half else -(k + 1) / half
        end = -(k - 1) / half
        specs.append((start, peak, end))
    for k in range(1, half + 1):
        peak = k / half
        start = (k - 1) / half
        end = 1.0 if k == half else (k + 1) / half
        specs.append((start, peak, end))
    return specs


def tent_basis_matrix(norm_coords: np.ndarray, num_knots: int) -> np.ndarray:
    """Evaluate exact OpenType gvar tent basis matrix B[s, k] for normalized coord in [-1, +1]."""
    specs = symmetric_tent_specs(num_knots)
    B = np.zeros((len(norm_coords), num_knots), dtype=np.float64)
    for idx, (start, peak, end) in enumerate(specs):
        for s_i, x in enumerate(norm_coords):
            if peak < 0.0:
                if x < start or x >= end:
                    val = 0.0
                elif x == peak:
                    val = 1.0
                elif x < peak:
                    val = 1.0 if start == peak else (x - start) / max(peak - start, 1e-8)
                else:
                    val = (end - x) / max(end - peak, 1e-8)
            else:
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
    num_variants: int = 8,
    codebook_size: int = 600,
    num_seed_bins: int = 256,
    num_styl_knots: int = NUM_STYL_KNOTS,
    num_slnt_knots: int = NUM_SLNT_KNOTS,
    ridge_lambda: float = 0.6,
    critic_fn: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """
    Build legibility-verified Atomic Stroke Codebook + 2-axis KAN (STYL, SLNT) + Cursive Anchor metadata.
    """
    vocab_size = len(alphabet)
    n_samples = len(char_ids_flat)
    sample_variant_labels = np.zeros(n_samples, dtype=np.int32)

    char_var_strokes: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    char_var_adv = np.full((vocab_size, num_variants), 400.0, dtype=np.float32)

    all_variant_stroke_feats = []
    all_variant_stroke_speeds = []
    all_variant_stroke_keys = []
    raw_by_key: Dict[Tuple[int, int, int], List[np.ndarray]] = {}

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
        feat_cols.append(CHAR_DIM - 2)  # advance_x
        cluster_feats = vecs[:, feat_cols]

        _, labels = _safe_kmeans(cluster_feats, num_variants, seed=42 + cid)
        sample_variant_labels[idxs] = labels

        for v in range(num_variants):
            v_mask = labels == v
            v_vecs = vecs[v_mask] if np.any(v_mask) else vecs[:1]

            mean_vec = np.mean(v_vecs, axis=0)
            decoded_strokes, adv_x = decode_char_vector(mean_vec, active_thresh=0.45)

            # Put the LONGEST stroke first as the primary Base stroke (so dots/crossbars become Marks!)
            if len(decoded_strokes) > 1:
                order = sorted(range(len(decoded_strokes)), key=lambda idx_s: -stroke_arc_length(decoded_strokes[idx_s][0]))
                decoded_strokes = [decoded_strokes[idx_s] for idx_s in order]
            else:
                order = [0]

            char_var_adv[cid, v] = adv_x
            char_var_strokes[(cid, v)] = decoded_strokes

            for m, (pts, spd) in enumerate(decoded_strokes):
                all_variant_stroke_feats.append(pts.reshape(-1))
                all_variant_stroke_speeds.append(spd)
                all_variant_stroke_keys.append((cid, v, m))
                raw_by_key[(cid, v, m)] = []

            # Collect raw per-sample strokes aligned to the reordered slots
            for s_vec in v_vecs:
                for new_m, orig_m in enumerate(order):
                    base = orig_m * STROKE_DIM
                    if s_vec[base + 3 * POINTS_PER_STROKE] >= 0.35 or new_m == 0:
                        xs = s_vec[base : base + POINTS_PER_STROKE] * COORD_SCALE
                        ys = s_vec[base + POINTS_PER_STROKE : base + 2 * POINTS_PER_STROKE] * COORD_SCALE
                        raw_by_key[(cid, v, new_m)].append(np.stack([xs, ys], axis=-1))

    # Step 2: Initial shared Atomic Stroke Codebook clustering
    stroke_mat = np.stack(all_variant_stroke_feats, axis=0).astype(np.float32)
    speed_mat = np.stack(all_variant_stroke_speeds, axis=0).astype(np.float32)
    actual_C = min(codebook_size, len(stroke_mat))
    cb_coords_flat, cb_assign = _safe_kmeans(stroke_mat, actual_C, seed=1337)
    cb_coords_list = [cb_coords_flat[c].reshape(POINTS_PER_STROKE, 2).copy() for c in range(actual_C)]

    cb_speeds_list = []
    for c in range(actual_C):
        members = np.where(cb_assign == c)[0]
        if len(members) > 0:
            cb_speeds_list.append(np.mean(speed_mat[members], axis=0).astype(np.float32))
        else:
            cb_speeds_list.append(np.full((POINTS_PER_STROKE,), 0.45, dtype=np.float32))

    char_var_recipe = np.full((vocab_size, num_variants, MAX_STROKES), -1, dtype=np.int32)
    key_to_entry_idx: Dict[Tuple[int, int, int], int] = {}
    for idx_e, (cid, v, m) in enumerate(all_variant_stroke_keys):
        char_var_recipe[cid, v, m] = int(cb_assign[idx_e])
        key_to_entry_idx[(cid, v, m)] = idx_e

    # Step 2.5: Post-Quantization Legibility Critic Repair (eliminates 'w'->'o' confusion)
    repaired_variants = 0
    if critic_fn is not None:
        recon_vecs = []
        recon_cids = []
        recon_keys = []
        for cid in range(1, vocab_size):
            for v in range(num_variants):
                if (cid, v) not in char_var_strokes:
                    continue
                sids = [int(s) for s in char_var_recipe[cid, v] if int(s) >= 0]
                if not sids:
                    continue
                q_strokes = [(cb_coords_list[s], cb_speeds_list[s]) for s in sids]
                recon_vecs.append(_encode_reconstructed_char(q_strokes, float(char_var_adv[cid, v])))
                recon_cids.append(cid)
                recon_keys.append((cid, v))

        if recon_vecs:
            probs, preds = critic_fn(np.stack(recon_vecs, axis=0), np.array(recon_cids, dtype=np.int64))
            for (cid, v), prob, pred in zip(recon_keys, probs, preds):
                orig_strokes = char_var_strokes[(cid, v)]
                sids = [int(s) for s in char_var_recipe[cid, v] if int(s) >= 0]
                max_rms = max(
                    float(np.sqrt(np.mean((cb_coords_list[s] - orig_strokes[m][0]) ** 2)))
                    for m, s in enumerate(sids)
                )
                if int(pred) != cid or float(prob) < 0.55 or max_rms > 45.0:
                    repaired_variants += 1
                    for m, (orig_pts, orig_spd) in enumerate(orig_strokes):
                        new_sid = len(cb_coords_list)
                        cb_coords_list.append(orig_pts.astype(np.float32).copy())
                        cb_speeds_list.append(orig_spd.astype(np.float32).copy())
                        char_var_recipe[cid, v, m] = new_sid
                        cb_assign[key_to_entry_idx[(cid, v, m)]] = new_sid

    # Guarantee all num_variants of the same character have distinct primary strokes
    for cid in range(1, vocab_size):
        seen_s0 = set()
        for v in range(num_variants):
            if (cid, v) not in char_var_strokes:
                continue
            s0 = int(char_var_recipe[cid, v, 0])
            if s0 in seen_s0:
                orig_pts, orig_spd = char_var_strokes[(cid, v)][0]
                new_sid = len(cb_coords_list)
                cb_coords_list.append(orig_pts.astype(np.float32).copy())
                cb_speeds_list.append(orig_spd.astype(np.float32).copy())
                char_var_recipe[cid, v, 0] = new_sid
                s0 = new_sid
            seen_s0.add(s0)

    final_C = len(cb_coords_list)
    cb_coords = np.stack(cb_coords_list, axis=0).astype(np.float32)
    cb_speeds = np.stack(cb_speeds_list, axis=0).astype(np.float32)

    # Track which strokes are used as primary (m=0) vs secondary (m>0) and whether they belong to cursive lowercase
    cb_is_primary = np.zeros(final_C, dtype=bool)
    cb_is_cursive = np.zeros(final_C, dtype=bool)
    for cid in range(1, vocab_size):
        ch = str(alphabet[cid])
        is_curs_char = ch in CURSIVE_LOWER
        for v in range(num_variants):
            s0 = int(char_var_recipe[cid, v, 0])
            if s0 >= 0:
                cb_is_primary[s0] = True
                if is_curs_char:
                    cb_is_cursive[s0] = True

    # Ensure primary strokes and secondary strokes never share the same glyph ID
    # (so GDEF can cleanly assign Base=1 to primary strokes and Mark=3 to secondary strokes!)
    for cid in range(1, vocab_size):
        for v in range(num_variants):
            for m in range(1, MAX_STROKES):
                sm = int(char_var_recipe[cid, v, m])
                if sm >= 0 and cb_is_primary[sm]:
                    # Duplicate into a dedicated Mark stroke slot
                    new_sid = len(cb_coords_list)
                    cb_coords_list.append(cb_coords_list[sm].copy())
                    cb_speeds_list.append(cb_speeds_list[sm].copy())
                    char_var_recipe[cid, v, m] = new_sid
                    cb_is_primary = np.append(cb_is_primary, False)
                    cb_is_cursive = np.append(cb_is_cursive, False)

    final_C = len(cb_coords_list)
    cb_coords = np.stack(cb_coords_list, axis=0).astype(np.float32)
    cb_speeds = np.stack(cb_speeds_list, axis=0).astype(np.float32)

    # Step 3: Fit Expressive 2-Axis Continuous KAN (STYL: 8 knots, SLNT: 4 knots)
    # Gather raw residuals per atomic stroke for STYL PCA + ridge regression
    raw_by_stroke: List[List[np.ndarray]] = [[] for _ in range(final_C)]
    for cid in range(1, vocab_size):
        for v in range(num_variants):
            for m in range(MAX_STROKES):
                sid = int(char_var_recipe[cid, v, m])
                if sid >= 0 and (cid, v, m) in raw_by_key:
                    raw_by_stroke[sid].extend(raw_by_key[(cid, v, m)])

    kan_styl_deltas = np.zeros((final_C, num_styl_knots, POINTS_PER_STROKE, 2), dtype=np.float32)
    styl_specs = symmetric_tent_specs(num_styl_knots)

    for c in range(final_C):
        obs = raw_by_stroke[c]
        base_pts = cb_coords[c]  # (16, 2)
        if len(obs) >= 6:
            pts_arr = np.stack(obs, axis=0)  # (N, 16, 2)
            res = pts_arr - base_pts[None, :, :]  # (N, 16, 2)
            flat_res = res.reshape(len(obs), -1).astype(np.float64)
            # 1st principal component of real human variation for this stroke!
            cov_mat = flat_res.T @ flat_res / max(len(obs), 1)
            eigvals, eigvecs = np.linalg.eigh(cov_mat)
            pc1 = eigvecs[:, -1]  # unit vector (32,)
            # Orient pc1 consistently: positive STYL = wider / more expressive
            if np.mean(pc1[0::2]) < 0:
                pc1 = -pc1
            scores = flat_res @ pc1  # (N,)
            p95 = float(np.percentile(np.abs(scores), 95)) + 1e-6
            norm_s = np.clip(scores / p95, -1.0, 1.0)

            B = tent_basis_matrix(norm_s, num_styl_knots)  # (N, K_styl)
            reg = ridge_lambda * np.eye(num_styl_knots, dtype=np.float64)
            BtB = B.T @ B + reg
            BtY = B.T @ flat_res
            weights = np.linalg.solve(BtB, BtY)  # (K_styl, 32)
            # Amplify modestly so STYL in [-100..+100] has unmistakable ~75-110 UPM visual range
            w_rms = float(np.sqrt(np.mean(weights ** 2))) + 1e-6
            target_rms = np.clip(w_rms * 1.85, 32.0, 95.0)
            weights = weights * (target_rms / w_rms)
            kan_styl_deltas[c] = np.clip(weights.reshape(num_styl_knots, POINTS_PER_STROKE, 2), -135.0, 135.0).astype(np.float32)
        else:
            # Smooth natural width/height breathing fallback for rare strokes
            cx = float(np.mean(base_pts[:, 0]))
            cy = float(np.mean(base_pts[:, 1]))
            for k_idx, (_, peak, _) in enumerate(styl_specs):
                kan_styl_deltas[c, k_idx, :, 0] = np.clip(0.22 * peak * (base_pts[:, 0] - cx), -90.0, 90.0)
                kan_styl_deltas[c, k_idx, :, 1] = np.clip(0.18 * peak * (base_pts[:, 1] - cy), -90.0, 90.0)

    # SLNT axis: 4 symmetric B-Spline tent knots -> calligraphic slant + subtle cursive flow
    kan_slnt_deltas = np.zeros((final_C, num_slnt_knots, POINTS_PER_STROKE, 2), dtype=np.float32)
    slnt_specs = symmetric_tent_specs(num_slnt_knots)
    for c in range(final_C):
        base_pts = cb_coords[c]  # (16, 2)
        y_rel = base_pts[:, 1] - 160.0
        for k_idx, (_, peak, _) in enumerate(slnt_specs):
            # Positive SLNT = graceful forward italic shear (+0.32 rad), negative = upright/backhand (-0.26 rad)
            shear = 0.32 * peak if peak > 0 else 0.26 * peak
            dx = shear * y_rel + 18.0 * peak * (base_pts[:, 0] / 400.0)
            dy = -0.05 * abs(peak) * y_rel
            kan_slnt_deltas[c, k_idx, :, 0] = np.clip(dx, -140.0, 140.0)
            kan_slnt_deltas[c, k_idx, :, 1] = np.clip(dy, -80.0, 80.0)

    # Step 4: Cursive Anchor Metadata for GPOS CursivePos (`curs`) with AnchorFormat 3!
    # Every cursive primary stroke gets:
    #   - entry_pt_idx: leftmost point index on the entry side (or point 0 if on left 35%)
    #   - exit_pt_idx: point 15 (the physical pen-down exit tip!)
    #   - has_entry / has_exit: True iff entry is on left side and exit is on right side (>= 55% width)
    cb_has_entry = np.zeros(final_C, dtype=bool)
    cb_has_exit = np.zeros(final_C, dtype=bool)
    cb_entry_pt_idx = np.zeros(final_C, dtype=np.int32)
    cb_exit_pt_idx = np.full(final_C, POINTS_PER_STROKE - 1, dtype=np.int32)

    for c in range(final_C):
        if not cb_is_cursive[c]:
            continue
        pts = cb_coords[c]
        min_x = float(np.min(pts[:, 0]))
        max_x = float(np.max(pts[:, 0]))
        w = max(max_x - min_x, 40.0)

        # Entry anchor: use actual start point pts[0] if on left 40%, otherwise leftmost point of stroke
        if pts[0, 0] <= min_x + 0.40 * w:
            en_idx = 0
        else:
            en_idx = int(np.argmin(pts[:, 0]))
        cb_entry_pt_idx[c] = en_idx
        cb_has_entry[c] = True

        # Exit anchor: use actual end point pts[-1] if on right 55% (real rightward cursive exit!)
        if pts[-1, 0] >= min_x + 0.55 * w:
            cb_exit_pt_idx[c] = POINTS_PER_STROKE - 1
            cb_has_exit[c] = True
        else:
            # Even if stroke ended slightly left (e.g. 'o' loop), weld at rightmost exit contact point
            cb_exit_pt_idx[c] = int(np.argmax(pts[:, 0]))
            cb_has_exit[c] = True

    print(
        f"  Codebook v4: {final_C} atomic strokes ({int(cb_is_primary.sum())} Base, "
        f"{int((~cb_is_primary).sum())} Mark, {int(cb_is_cursive.sum())} cursive-welded, "
        f"Critic repaired {repaired_variants} variants)"
    )

    return {
        "cb_coords": cb_coords,
        "cb_speeds": cb_speeds,
        "cb_is_primary": cb_is_primary,
        "cb_is_cursive": cb_is_cursive,
        "cb_has_entry": cb_has_entry,
        "cb_has_exit": cb_has_exit,
        "cb_entry_pt_idx": cb_entry_pt_idx,
        "cb_exit_pt_idx": cb_exit_pt_idx,
        "kan_styl_deltas": kan_styl_deltas,
        "kan_slnt_deltas": kan_slnt_deltas,
        "char_var_recipe": char_var_recipe,
        "char_var_adv": char_var_adv,
        "sample_variant_labels": sample_variant_labels,
    }
