"""
DeepWriting dataset loader & character-aligned multi-stroke preprocessor.

Restores true physical aspect ratio from DeepWriting's preprocessed .npz files,
flips Y upward into OpenType UPM coordinates (baseline=0, x-height~420, UPM=1000),
and extracts character-aligned sequences of up to MAX_STROKES=3 strokes per character,
each resampled to POINTS_PER_STROKE=16 uniform arc-length points with local pen speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# OpenType font coordinate normalization constants (UPM = 1000)
UPM = 1000.0
TARGET_X_HEIGHT = 420.0
MAX_STROKES = 3
POINTS_PER_STROKE = 16
# Per stroke: 16*x + 16*y + 16*speed + 1*active = 49
STROKE_DIM = POINTS_PER_STROKE * 3 + 1
# Per char: 3 strokes (147) + advance_x (1) + y_shift (1) = 149
CHAR_DIM = MAX_STROKES * STROKE_DIM + 2
COORD_SCALE = 500.0  # Divide UPM coordinates by 500 for ~[-1, 1] neural network range

X_HEIGHT_CHARS = set("acemnorsuvwxz")


def resample_stroke(pts: np.ndarray, speeds: np.ndarray, n_pts: int = POINTS_PER_STROKE) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a polyline (N, 2) and per-point speeds (N,) to n_pts uniform arc-length points."""
    if len(pts) == 0:
        return np.zeros((n_pts, 2), dtype=np.float32), np.zeros((n_pts,), dtype=np.float32)
    if len(pts) == 1:
        return (
            np.repeat(pts.astype(np.float32), n_pts, axis=0),
            np.full((n_pts,), float(speeds[0]) if len(speeds) else 0.5, dtype=np.float32),
        )
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum[-1]
    if total_len < 1e-6:
        return (
            np.repeat(pts[:1].astype(np.float32), n_pts, axis=0),
            np.full((n_pts,), float(np.mean(speeds)), dtype=np.float32),
        )
    target = np.linspace(0.0, total_len, n_pts)
    rx = np.interp(target, cum, pts[:, 0])
    ry = np.interp(target, cum, pts[:, 1])
    rs = np.interp(target, cum, speeds)
    return np.stack([rx, ry], axis=-1).astype(np.float32), rs.astype(np.float32)


def extract_pen_strokes(xy: np.ndarray, pen_up: np.ndarray, speeds: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split a character's point sequence into individual pen-down strokes."""
    strokes: List[Tuple[np.ndarray, np.ndarray]] = []
    start = 0
    n = len(xy)
    for t in range(n):
        if pen_up[t] > 0.5 or t == n - 1:
            end = t + 1
            if end - start >= 1:
                strokes.append((xy[start:end], speeds[start:end]))
            start = t + 1
    return strokes


def stroke_arc_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def encode_char_strokes(
    strokes: List[Tuple[np.ndarray, np.ndarray]],
    origin_x: float,
    baseline_y: float,
    scale: float,
    advance_x: float,
) -> np.ndarray:
    """
    Encode up to MAX_STROKES strokes of one character into a CHAR_DIM float32 vector.
    All coordinates are converted to OpenType UPM space and divided by COORD_SCALE.
    """
    vec = np.zeros(CHAR_DIM, dtype=np.float32)
    if len(strokes) > MAX_STROKES:
        # Keep the MAX_STROKES longest strokes in original temporal order
        lengths = [stroke_arc_length(p) for p, _ in strokes]
        keep_idx = sorted(np.argsort(lengths)[-MAX_STROKES:])
        strokes = [strokes[i] for i in keep_idx]

    all_y = []
    for m, (pts, spd) in enumerate(strokes):
        # Convert to OpenType local coords (origin_x -> 0, baseline_y -> 0, y upward)
        ot_pts = np.empty_like(pts, dtype=np.float32)
        ot_pts[:, 0] = (pts[:, 0] - origin_x) * scale
        ot_pts[:, 1] = (pts[:, 1] - baseline_y) * scale
        all_y.append(ot_pts[:, 1])

        # Normalize speed to [0, 1] roughly (clipped)
        norm_spd = np.clip((spd * scale) / 80.0, 0.0, 1.5).astype(np.float32)
        r_pts, r_spd = resample_stroke(ot_pts, norm_spd, POINTS_PER_STROKE)

        base = m * STROKE_DIM
        vec[base : base + POINTS_PER_STROKE] = r_pts[:, 0] / COORD_SCALE
        vec[base + POINTS_PER_STROKE : base + 2 * POINTS_PER_STROKE] = r_pts[:, 1] / COORD_SCALE
        vec[base + 2 * POINTS_PER_STROKE : base + 3 * POINTS_PER_STROKE] = r_spd
        vec[base + 3 * POINTS_PER_STROKE] = 1.0  # active flag

    vec[-2] = np.clip(advance_x * scale, 120.0, 1100.0) / COORD_SCALE
    vec[-1] = float(np.median(np.concatenate(all_y))) / COORD_SCALE if all_y else 0.0
    return vec


def decode_char_vector(vec: np.ndarray, active_thresh: float = 0.5) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """
    Decode a CHAR_DIM vector back into OpenType UPM strokes [(pts (K,2), speeds (K,)), ...] and advance_x.
    """
    strokes = []
    for m in range(MAX_STROKES):
        base = m * STROKE_DIM
        active = float(vec[base + 3 * POINTS_PER_STROKE])
        if active >= active_thresh or (m == 0 and len(strokes) == 0):
            xs = vec[base : base + POINTS_PER_STROKE] * COORD_SCALE
            ys = vec[base + POINTS_PER_STROKE : base + 2 * POINTS_PER_STROKE] * COORD_SCALE
            spds = np.clip(vec[base + 2 * POINTS_PER_STROKE : base + 3 * POINTS_PER_STROKE], 0.0, 1.5)
            strokes.append((np.stack([xs, ys], axis=-1), spds))
    advance_x = float(np.clip(vec[-2] * COORD_SCALE, 140.0, 1050.0))
    return strokes, advance_x


def preprocess_deepwriting_npz(
    npz_path: str | Path,
    max_seq_len: int = 16,
    max_samples: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Parse DeepWriting .npz into character-aligned sequences ready for DiT Flow Matching.
    Returns dict with:
      - alphabet: (V,) str array (index 0 is '<UNK>')
      - char_ids: (N, max_seq_len) int32 (0 = PAD/UNK)
      - char_vecs: (N, max_seq_len, CHAR_DIM) float32
      - char_mask: (N, max_seq_len) bool (True where valid char)
      - writer_ids: (N,) int32 (0..W-1)
      - num_writers: int scalar
    """
    d = np.load(str(npz_path), allow_pickle=True, encoding="latin1")
    alpha_sorted = sorted(list(d["alphabet"]))
    mean = d["mean"][:2].astype(np.float64)
    std = d["std"][:2].astype(np.float64)
    rng_xy = (d["max"][:2] - d["min"][:2]).astype(np.float64)

    raw_writers = d["subject_labels"]
    unique_writers = sorted(set(int(w) for w in raw_writers))
    writer_to_idx = {w: i for i, w in enumerate(unique_writers)}

    all_char_ids: List[np.ndarray] = []
    all_char_vecs: List[np.ndarray] = []
    all_char_masks: List[np.ndarray] = []
    all_lig_out: List[np.ndarray] = []
    all_lig_in: List[np.ndarray] = []
    all_writer_ids: List[int] = []

    strokes_arr = d["strokes"]
    char_labels_arr = d["char_labels"]
    soc_labels_arr = d["soc_labels"]
    eoc_labels_arr = d["eoc_labels"]
    eow_labels_arr = d["eow_labels"]

    n_total = len(strokes_arr)
    if max_samples is not None:
        n_total = min(n_total, max_samples)

    for i in range(n_total):
        s = strokes_arr[i]
        cl = char_labels_arr[i]
        soc = soc_labels_arr[i]
        eoc = eoc_labels_arr[i]
        eow = eow_labels_arr[i]
        if len(s) < 4:
            continue

        # Restore true isotropic coordinates (verified: median 'o' W/H = 1.002) and flip Y upward
        dxy = (s[:, :2].astype(np.float64) * std + mean) * 1000.0
        xy = np.cumsum(dxy, axis=0)
        xy[:, 1] = -xy[:, 1]  # Y upward for OpenType!
        pen = s[:, 2]

        # Local speed per point (Euclidean step length before resampling)
        step_spd = np.linalg.norm(dxy, axis=1)
        step_spd[0] = step_spd[1] if len(step_spd) > 1 else 1.0
        # Zero out pen-up jumps from speed calculation
        for t in range(1, len(step_spd)):
            if pen[t - 1] > 0.5:
                step_spd[t] = step_spd[t - 1]

        starts = np.where(soc == 1)[0]
        ends = np.where(eoc == 1)[0]
        if len(starts) < 2 or len(starts) != len(ends):
            # Pair starts and ends safely
            pairs = []
            e_idx = 0
            for st in starts:
                while e_idx < len(ends) and ends[e_idx] < st:
                    e_idx += 1
                if e_idx < len(ends):
                    pairs.append((int(st), int(ends[e_idx])))
                    e_idx += 1
        else:
            pairs = [(int(a), int(b)) for a, b in zip(starts, ends) if b >= a]

        if len(pairs) < 2:
            continue

        # Fast linear baseline y_base(x) = m*x + b and x-height from x-height lowercase letters
        xh_xs, xh_lows, xh_highs = [], [], []
        min_y_all, max_y_all = 1e9, -1e9
        for a, b in pairs:
            cid = int(cl[a])
            ch = alpha_sorted[cid] if 0 <= cid < len(alpha_sorted) else ""
            seg_x = xy[a : b + 1, 0]
            seg_y = xy[a : b + 1, 1]
            sy_min = float(seg_y.min())
            sy_max = float(seg_y.max())
            if sy_min < min_y_all:
                min_y_all = sy_min
            if sy_max > max_y_all:
                max_y_all = sy_max
            if ch in X_HEIGHT_CHARS and len(seg_y) >= 3:
                xh_xs.append(0.5 * (float(seg_x.min()) + float(seg_x.max())))
                xh_lows.append(sy_min)
                xh_highs.append(sy_max)

        if len(xh_lows) >= 3:
            ax_arr = np.array(xh_xs, dtype=np.float64)
            ay_arr = np.array(xh_lows, dtype=np.float64)
            ah_arr = np.array(xh_highs, dtype=np.float64)
            xm, ym = ax_arr.mean(), ay_arr.mean()
            denom = float(np.sum((ax_arr - xm) ** 2))
            slope = float(np.sum((ax_arr - xm) * (ay_arr - ym)) / denom) if denom > 1e-6 else 0.0
            slope = max(-0.25, min(0.25, slope))
            intercept = ym - slope * xm
            x_height = float(np.median(ah_arr - (slope * ax_arr + intercept)))
        elif len(xh_lows) >= 1:
            slope, intercept = 0.0, float(np.median(xh_lows))
            x_height = float(np.median(xh_highs) - intercept)
        else:
            slope, intercept = 0.0, min_y_all + 0.15 * (max_y_all - min_y_all)
            x_height = 0.65 * (max_y_all - min_y_all)

        if x_height < 5.0 or x_height > 500.0:
            continue
        scale = TARGET_X_HEIGHT / x_height

        # Detrend Y across the entire line so baseline sits cleanly at y = 0!
        xy[:, 1] = xy[:, 1] - (slope * xy[:, 0] + intercept)
        baseline_y = 0.0

        # Build sequence of characters
        seq_ids = np.zeros(max_seq_len, dtype=np.int32)
        seq_vecs = np.zeros((max_seq_len, CHAR_DIM), dtype=np.float32)
        seq_mask = np.zeros(max_seq_len, dtype=bool)
        seq_lig_out = np.zeros(max_seq_len, dtype=bool)
        seq_lig_in = np.zeros(max_seq_len, dtype=bool)

        pos = 0
        prev_had_lig = False
        for p_idx, (a, b) in enumerate(pairs):
            if pos >= max_seq_len:
                break
            cid = int(cl[a])
            if cid <= 0 or cid >= len(alpha_sorted):
                prev_had_lig = False
                continue

            # Check if the human kept the pen DOWN into the next character (real ligature!)
            has_real_ligature = False
            if p_idx + 1 < len(pairs):
                na, nb = pairs[p_idx + 1]
                if eow[b] == 0 and na == b + 1 and pen[b] < 0.5:
                    has_real_ligature = True

            # Include the real touchpoint xy[na] so letter i's final stroke physically meets letter i+1's entry!
            end_inc = (b + 2) if has_real_ligature else (b + 1)
            seg_xy = xy[a:end_inc]
            seg_pen = pen[a:end_inc].copy()
            seg_pen[-1] = 1.0  # end of this character's trajectory
            seg_spd = step_spd[a:end_inc]
            strokes = extract_pen_strokes(seg_xy, seg_pen, seg_spd)
            if not strokes:
                prev_had_lig = False
                continue

            # Compute origin from the character's own body (a..b), not the next char's touchpoint
            body_xy = xy[a : b + 1]
            origin_x = float(np.min(body_xy[:, 0]))
            width_x = float(np.max(body_xy[:, 0]) - origin_x)

            # Exact real advance to next char inside the same word (preserves exact ligature touchpoint!)
            if p_idx + 1 < len(pairs):
                na, nb = pairs[p_idx + 1]
                next_min_x = float(np.min(xy[na : nb + 1, 0]))
                dx_next = next_min_x - origin_x
                min_ok = max(width_x * 0.25, x_height * 0.22) if has_real_ligature else width_x * 0.45
                if eow[b] == 0 and min_ok <= dx_next <= width_x * 2.2 + x_height * 0.5:
                    adv_x = dx_next
                else:
                    adv_x = max(width_x, x_height * 0.35) + x_height * 0.16
            else:
                adv_x = max(width_x, x_height * 0.35) + x_height * 0.16

            vec = encode_char_strokes(strokes, origin_x, baseline_y, scale, adv_x)
            # Reject extreme outliers
            if np.max(np.abs(vec[: MAX_STROKES * STROKE_DIM])) > 4.0:
                prev_had_lig = False
                continue

            seq_ids[pos] = cid
            seq_vecs[pos] = vec
            seq_mask[pos] = True
            seq_lig_out[pos] = has_real_ligature
            seq_lig_in[pos] = prev_had_lig
            prev_had_lig = has_real_ligature
            pos += 1

        if pos >= 2:
            all_char_ids.append(seq_ids)
            all_char_vecs.append(seq_vecs)
            all_char_masks.append(seq_mask)
            all_lig_out.append(seq_lig_out)
            all_lig_in.append(seq_lig_in)
            all_writer_ids.append(writer_to_idx[int(raw_writers[i])])

    return {
        "alphabet": np.array(alpha_sorted, dtype="<U4"),
        "char_ids": np.stack(all_char_ids, axis=0),
        "char_vecs": np.stack(all_char_vecs, axis=0),
        "char_mask": np.stack(all_char_masks, axis=0),
        "lig_out": np.stack(all_lig_out, axis=0),
        "lig_in": np.stack(all_lig_in, axis=0),
        "writer_ids": np.array(all_writer_ids, dtype=np.int32),
        "num_writers": np.int32(len(unique_writers)),
    }
