"""
Velocity-coupled nib physics -> closed TrueType quadratic Bezier stroke outline generator.

Converts a K-point centerline trajectory (x, y) + per-point pen speed v into a
fixed-topology closed 36-point contour with:
  - Velocity-modulated nib thickness (faster strokes slightly thinner)
  - Smooth pen touchdown & liftoff tapers + rounded caps
  - Degenerate dot handling (for 'i', 'j', '.') so dots render as crisp ovals
  - Exact topological correspondence for gvar KAN B-spline control-point deltas
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from fontTools.pens.ttGlyphPen import TTGlyphPen


def compute_ribbon_points(
    centerline: np.ndarray,   # (K, 2) float32 in UPM
    speeds: np.ndarray,       # (K,) float32 in [0, 1.5]
    base_half_width: float = 24.0,
) -> np.ndarray:
    """
    Expand a K-point centerline into a fixed-topology (2*K + 4, 2) closed CCW/CW outline.
    TrueType filled contours use CLOCKWISE winding for outer paths in Y-up coordinates!
    """
    K = len(centerline)
    pts = centerline.astype(np.float64).copy()
    # Gentle 2-pass Laplacian smoothing on interior points to remove ODE micro-jaggies & rare-char spikes
    for _ in range(2):
        if K >= 3:
            pts[1:-1] = 0.25 * pts[:-2] + 0.50 * pts[1:-1] + 0.25 * pts[2:]
    spd = np.clip(speeds.astype(np.float64), 0.0, 1.5)

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(np.sum(seg_lens))

    n_out = 2 * K + 4
    # Handle tiny strokes (dots on 'i', 'j', '.', ',') as a clean 36-point clockwise circle
    if total_len < 22.0:
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        r = base_half_width * 1.15
        # Clockwise angles: 0 -> -2*pi
        angles = np.linspace(0.0, -2.0 * np.pi, n_out, endpoint=False)
        out = np.stack([cx + r * np.cos(angles), cy + r * np.sin(angles)], axis=-1)
        return out

    # Smooth unit tangents along the stroke
    tangents = np.zeros_like(pts)
    for k in range(K):
        if k == 0:
            v = pts[1] - pts[0]
        elif k == K - 1:
            v = pts[K - 1] - pts[K - 2]
        else:
            v = pts[k + 1] - pts[k - 1]
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            tangents[k] = tangents[k - 1] if k > 0 else np.array([1.0, 0.0])
        else:
            tangents[k] = v / norm

    # Left normal (-ty, tx) in Y-up coords
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)

    # Velocity-coupled nib half-width + smooth entry/exit taper
    taper = np.ones(K, dtype=np.float64)
    taper[0] = 0.72
    taper[1] = 0.90
    taper[-2] = 0.90
    taper[-1] = 0.72
    half_w = np.clip(base_half_width * (1.14 - 0.28 * spd), 13.0, 27.0) * taper

    left_edge = pts + normals * half_w[:, None]    # k = 0 .. K-1
    right_edge = pts - normals * half_w[:, None]   # k = 0 .. K-1

    # Rounded end cap (around pts[-1], sweeping from +normal -> +tangent -> -normal = CLOCKWISE!)
    t_end = tangents[-1]
    n_end = normals[-1]
    r_end = half_w[-1]
    cap_end_1 = pts[-1] + r_end * (0.707 * t_end + 0.707 * n_end)
    cap_end_2 = pts[-1] + r_end * (0.707 * t_end - 0.707 * n_end)

    # Rounded start cap (around pts[0], sweeping from -normal -> -tangent -> +normal = CLOCKWISE!)
    t_start = tangents[0]
    n_start = normals[0]
    r_start = half_w[0]
    cap_start_1 = pts[0] + r_start * (-0.707 * t_start - 0.707 * n_start)
    cap_start_2 = pts[0] + r_start * (-0.707 * t_start + 0.707 * n_start)

    # Assemble in CLOCKWISE order (TrueType outer contour winding in Y-up):
    # left_edge[0..K-1] -> cap_end_1 -> cap_end_2 -> right_edge[K-1..0] -> cap_start_1 -> cap_start_2
    outline = np.vstack([
        left_edge,
        cap_end_1[None, :],
        cap_end_2[None, :],
        right_edge[::-1],
        cap_start_1[None, :],
        cap_start_2[None, :],
    ])
    return outline


def build_tt_stroke_glyph(outline_pts: np.ndarray):
    """
    Build a smooth TrueType quadratic Bezier glyph from fixed-topology outline_pts (N, 2).
    Uses all off-curve points (TrueType implied on-curve midpoints!) for C1-continuous
    organic curves with compact point count!
    """
    pen = TTGlyphPen(None)
    pts_int = [(int(round(x)), int(round(y))) for x, y in outline_pts]
    # Use qCurveTo with all off-curve points -> smooth closed quadratic B-spline!
    pen.qCurveTo(*pts_int, None)
    pen.closePath()
    return pen.glyph(), len(pts_int)
