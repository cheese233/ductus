"""
Stage 3: Pure OpenType Compiler (FlowStroke.ttf + FlowStroke.woff2).

Compiles the distilled handwriting kernel (`weights/handwriting_kernel.npz`) into a
100% standard OpenType Variable Font (zero JS, zero WASM, zero SVG) containing:
  - fvar: single "SEED" axis [0..1000]
  - GDEF 1.3: GlyphClassDef + ItemVariationStore (variable GPOS spacing/baseline jitter)
  - gvar: 12-knot KAN 1st-order B-Spline layer continuously deforming every atomic stroke's
          36-point smooth quadratic Bezier outline along SEED
  - GSUB 1.1:
      * FeatureVariations (`rvrn`): 32 SEED bins injecting initial (hA_0, hB_0) states
      * `ccmp`: 6 bidirectional Discrete Flow Matching steps (18 factorized lookup passes)
                + LigatureSubst readout [char, hA, hB] -> char_variant
                + MultipleSubst atomic stroke expansion char_variant -> [s_1, ..., adv_carrier]
  - GPOS:
      * `kern`/`dist`: SinglePos with VariationIndex (GDEF VarStore) for subtle SEED-coupled
                       baseline breathing & horizontal rhythm
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._f_v_a_r import Axis
from fontTools.ttLib.tables._g_v_a_r import TupleVariation
from fontTools.varLib.builder import (
    buildVarData,
    buildVarRegionList,
    buildVarStore,
)

from src.compiler.stroke_outline import build_tt_stroke_glyph, compute_ribbon_points
from src.models.stroke_codebook import symmetric_tent_specs


def _make_empty_glyph():
    return TTGlyphPen(None).glyph()


def _build_single_subst(mapping: Dict[str, str]):
    st = ot.SingleSubst()
    st.mapping = dict(mapping)
    return st


def _build_multiple_subst(mapping: Dict[str, List[str]]):
    st = ot.MultipleSubst()
    st.mapping = dict(mapping)
    return st


def _build_ligature_subst(ligatures_by_first: Dict[str, list]):
    st = ot.LigatureSubst()
    st.ligatures = {}
    for first, entries in ligatures_by_first.items():
        lig_list = []
        for components, target in entries:
            lig = ot.Ligature()
            lig.Component = list(components)
            lig.LigGlyph = target
            lig_list.append(lig)
        st.ligatures[first] = lig_list
    return st


def _build_chain_context_format3(backtrack_list, input_list, lookahead_list, seq_lookup_idx, gid_map=None):
    key_fn = (lambda g: gid_map[g]) if gid_map is not None else None
    st = ot.ChainContextSubst()
    st.Format = 3
    st.BacktrackCoverage = []
    for glyphs in backtrack_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=key_fn)
        st.BacktrackCoverage.append(cov)
    st.InputCoverage = []
    for glyphs in input_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=key_fn)
        st.InputCoverage.append(cov)
    st.LookAheadCoverage = []
    for glyphs in lookahead_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=key_fn)
        st.LookAheadCoverage.append(cov)
    rec = ot.SubstLookupRecord()
    rec.SequenceIndex = 0
    rec.LookupListIndex = seq_lookup_idx
    st.SubstLookupRecord = [rec]
    return st


def _make_lookup(lookup_type: int, subtables: list, flag: int = 0, use_extension: bool = True):
    lk = ot.Lookup()
    lk.LookupFlag = flag
    if use_extension:
        lk.LookupType = 7  # ExtensionSubst
        ext_subtables = []
        for st in subtables:
            ext = ot.ExtensionSubst()
            ext.Format = 1
            ext.ExtensionLookupType = lookup_type
            ext.ExtSubTable = st
            ext_subtables.append(ext)
        lk.SubTable = ext_subtables
    else:
        lk.LookupType = lookup_type
        lk.SubTable = subtables
    lk.SubTableCount = len(lk.SubTable)
    return lk


def compile_handwriting_font(
    kernel_npz: str | Path,
    out_ttf: str | Path,
    out_woff2: str | Path | None = None,
    family_name: str = "FlowStroke",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    k = np.load(str(kernel_npz), allow_pickle=True)

    alphabet = [str(c) for c in k["alphabet"]]
    cb_coords = k["cb_coords"]              # (C, 16, 2)
    cb_speeds = k["cb_speeds"]              # (C, 16)
    kan_deltas = k["kan_deltas"]            # (C, K_knots, 16, 2)
    char_var_recipe = k["char_var_recipe"]  # (V, M_var, 3)
    char_var_adv = k["char_var_adv"]        # (V, M_var)
    init_A = k["init_A"]                    # (B_seed, V)
    init_B = k["init_B"]                    # (B_seed, V)
    flow_AL = k["flow_AL"]                  # (T, S_A, S_A)
    flow_AR = k["flow_AR"]                  # (T, S_A, S_A)
    flow_BL = k["flow_BL"]                  # (T, S_B, S_B)
    readout = k["readout"]                  # (V, S_A, S_B)

    num_seed_bins, vocab_size = init_A.shape
    num_steps, num_states_a, _ = flow_AL.shape
    num_states_b = flow_BL.shape[1]
    num_variants = char_var_recipe.shape[1]
    num_strokes, num_kan_knots, _, _ = kan_deltas.shape

    # Valid characters (skip index 0 = <UNK>)
    valid_cids = [cid for cid in range(1, vocab_size) if len(alphabet[cid]) == 1 and char_var_recipe[cid, 0, 0] >= 0]

    # 1. Glyph Inventory
    char_glyphs = [f"c_{cid:02d}" for cid in valid_cids]
    cid_to_glyph = {cid: f"c_{cid:02d}" for cid in valid_cids}
    hA_glyphs = [f"hA_{i:02d}" for i in range(num_states_a)]
    hB_glyphs = [f"hB_{i:02d}" for i in range(num_states_b)]
    variant_glyphs = [f"v_{cid:02d}_{v}" for cid in valid_cids for v in range(num_variants)]
    adv_glyphs = [f"adv_{cid:02d}_{v}" for cid in valid_cids for v in range(num_variants)]
    stroke_glyphs = [f"s_{i:03d}" for i in range(num_strokes)]

    # Cursive connector glyphs: 3 advance-width buckets x 4 exit-height buckets x 4 entry-height buckets = 48
    CURSIVE_WIDTH_CENTERS = [260.0, 380.0, 510.0]
    CURSIVE_Y_CENTERS = [40.0, 150.0, 270.0, 390.0]
    conn_glyphs = [
        f"conn_{wi}_{ei}_{ni}"
        for wi in range(len(CURSIVE_WIDTH_CENTERS))
        for ei in range(len(CURSIVE_Y_CENTERS))
        for ni in range(len(CURSIVE_Y_CENTERS))
    ]

    glyph_order = (
        [".notdef", "space"]
        + char_glyphs
        + hA_glyphs
        + hB_glyphs
        + variant_glyphs
        + adv_glyphs
        + stroke_glyphs
        + conn_glyphs
    )

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)

    cmap = {ord(" "): "space"}
    for cid in valid_cids:
        cmap[ord(alphabet[cid])] = cid_to_glyph[cid]
    # Helpful ASCII fallbacks for common punctuation not in DeepWriting's 69-char alphabet
    if ord("!") not in cmap and ord("l") in cmap:
        cmap[ord("!")] = cmap[ord("l")]
    if ord("?") not in cmap and ord("7") in cmap:
        cmap[ord("?")] = cmap[ord("7")]
    if ord(":") not in cmap and ord(".") in cmap:
        cmap[ord(":")] = cmap[ord(".")]
    if ord(";") not in cmap and ord(",") in cmap:
        cmap[ord(";")] = cmap[ord(",")]
    if ord('"') not in cmap and ord("'") in cmap:
        cmap[ord('"')] = cmap[ord("'")]
    fb.setupCharacterMap(cmap)

    # 2. Build TrueType outlines (`glyf`) + `hmtx` + `gvar` KAN B-spline deltas
    glyf_dict = {".notdef": _make_empty_glyph(), "space": _make_empty_glyph()}
    metrics = {".notdef": (500, 0), "space": (310, 0)}

    for g in char_glyphs + hA_glyphs + hB_glyphs + variant_glyphs:
        glyf_dict[g] = _make_empty_glyph()
        metrics[g] = (0, 0)

    # Track per-(cid, v) advance width and exit/entry geometry for semi-cursive joining
    adv_by_key = {}
    exit_by_key = {}
    entry_by_stroke = {}
    for i in range(num_strokes):
        entry_by_stroke[i] = (float(cb_coords[i, 0, 0]), float(cb_coords[i, 0, 1]))

    lowercase_cids = {cid for cid in valid_cids if "a" <= alphabet[cid] <= "z"}
    for cid in valid_cids:
        is_lc = cid in lowercase_cids
        for v in range(num_variants):
            ag = f"adv_{cid:02d}_{v}"
            glyf_dict[ag] = _make_empty_glyph()
            recipe = [int(sid) for sid in char_var_recipe[cid, v] if int(sid) >= 0]
            if recipe:
                max_x = max(float(np.max(cb_coords[sid, :, 0])) for sid in recipe)
                min_x = min(float(np.min(cb_coords[sid, :, 0])) for sid in recipe)
                # Tighter semi-cursive rhythm for lowercase letters; clean spacing for capitals/digits
                pad = 26.0 if is_lc else 55.0
                bbox_adv = max(max_x + pad, (max_x - min_x) + pad + 10.0)
                last_sid = recipe[-1]
                exit_by_key[(cid, v)] = (float(cb_coords[last_sid, -1, 0]), float(cb_coords[last_sid, -1, 1]))
            else:
                bbox_adv = 360.0
                exit_by_key[(cid, v)] = (260.0, 60.0)
            learned_adv = float(char_var_adv[cid, v])
            adv = int(round(float(np.clip(max(learned_adv * (0.76 if is_lc else 0.85), bbox_adv), 185.0, 820.0))))
            metrics[ag] = (adv, 0)
            adv_by_key[(cid, v)] = float(adv)

    tent_specs = symmetric_tent_specs(num_kan_knots)
    gvar_variations = {g: [] for g in glyph_order}

    for i, sg in enumerate(stroke_glyphs):
        base_cl = cb_coords[i]
        base_spd = cb_speeds[i]
        base_outline = compute_ribbon_points(base_cl, base_spd)
        glyph, npts = build_tt_stroke_glyph(base_outline)
        glyf_dict[sg] = glyph
        lsb = int(round(float(np.min(base_outline[:, 0]))))
        metrics[sg] = (0, lsb)

        tvs = []
        base_int = np.round(base_outline).astype(np.int32)
        for k_idx, (start, peak, end) in enumerate(tent_specs):
            def_cl = base_cl + kan_deltas[i, k_idx]
            def_outline = compute_ribbon_points(def_cl, base_spd)
            def_int = np.round(def_outline).astype(np.int32)
            diff = def_int - base_int
            deltas = [(int(dx), int(dy)) for dx, dy in diff] + [None, None, None, None]
            tvs.append(TupleVariation({"SEED": (start, peak, end)}, deltas))
        gvar_variations[sg] = tvs

    # Build the 48 delicate semi-cursive connector hairline glyphs + gvar KAN curve variation
    rng_conn = np.random.default_rng(777)
    for wi, adv_w in enumerate(CURSIVE_WIDTH_CENTERS):
        for ei, y_exit in enumerate(CURSIVE_Y_CENTERS):
            for ni, y_entry in enumerate(CURSIVE_Y_CENTERS):
                cg_name = f"conn_{wi}_{ei}_{ni}"
                # Quadratic Bezier scoop from exit of letter i to entry of letter i+1
                x0, y0 = adv_w - 42.0, y_exit
                x2, y2 = adv_w + 48.0, y_entry
                xm = 0.5 * (x0 + x2)
                ym = min(y0, y2) - 28.0  # graceful downward pen scoop
                ts = np.linspace(0.0, 1.0, 16)
                cx = (1 - ts) ** 2 * x0 + 2 * (1 - ts) * ts * xm + ts ** 2 * x2
                cy = (1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * ym + ts ** 2 * y2
                cl_conn = np.stack([cx, cy], axis=-1).astype(np.float32)
                # Fast ligature hairline -> thinner nib (high speed = 1.15)
                spd_conn = np.full((16,), 1.15, dtype=np.float32)
                base_out = compute_ribbon_points(cl_conn, spd_conn, base_half_width=14.5)
                gl, _ = build_tt_stroke_glyph(base_out)
                glyf_dict[cg_name] = gl
                metrics[cg_name] = (0, int(round(float(np.min(base_out[:, 0])))))

                # Subtle organic variation across the 64 KAN knots
                base_int = np.round(base_out).astype(np.int32)
                tvs = []
                for start, peak, end in tent_specs:
                    dy_scoop = float(rng_conn.uniform(-24.0, 24.0))
                    dx_shift = float(rng_conn.uniform(-14.0, 14.0))
                    cl_def = cl_conn.copy()
                    bell = np.sin(np.pi * ts)
                    cl_def[:, 0] += dx_shift * bell
                    cl_def[:, 1] += dy_scoop * bell
                    def_int = np.round(compute_ribbon_points(cl_def, spd_conn, base_half_width=14.5)).astype(np.int32)
                    diff = def_int - base_int
                    deltas = [(int(dx), int(dy)) for dx, dy in diff] + [None, None, None, None]
                    tvs.append(TupleVariation({"SEED": (start, peak, end)}, deltas))
                gvar_variations[cg_name] = tvs

    fb.setupGlyf(glyf_dict)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=850, descent=-250)
    fb.setupNameTable({
        "familyName": family_name,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{family_name}-PureOpenType-DiscreteFlow-KAN-v2",
        "version": "Version 0.2",
    })
    fb.setupOS2(sTypoAscender=850, sTypoDescender=-250, usWinAscent=850, usWinDescent=250)
    fb.setupPost()

    font = fb.font

    # 3. fvar: single SEED axis [0, 32767] with default=16384 -> full [-1.0, +1.0] F2DOT14 space (32,768 steps!)
    fvar = newTable("fvar")
    ax = Axis()
    ax.axisTag = "SEED"
    ax.minValue = 0.0
    ax.defaultValue = 16384.0
    ax.maxValue = 32767.0
    ax.flags = 0
    ax.axisNameID = font["name"].addName("Seed")
    fvar.axes = [ax]
    fvar.instances = []
    font["fvar"] = fvar

    # 4. gvar
    gvar = newTable("gvar")
    gvar.variations = gvar_variations
    font["gvar"] = gvar

    # 5. GDEF 1.3: GlyphClassDef + VarStore (for SEED-coupled GPOS micro-rhythm across [-1,+1])
    gdef = newTable("GDEF")
    gdef_t = ot.GDEF()
    gdef_t.Version = 0x00010003
    gcd = ot.GlyphClassDef()
    gcd.classDefs = {}
    for g in char_glyphs + variant_glyphs + adv_glyphs + stroke_glyphs + conn_glyphs:
        gcd.classDefs[g] = 1  # Base
    for g in hA_glyphs + hB_glyphs:
        gcd.classDefs[g] = 3  # Mark (carrier glyphs ignored by Base ops, visible to IgnoreBaseGlyphs!)
    gdef_t.GlyphClassDef = gcd
    gdef_t.AttachList = None
    gdef_t.LigCaretList = None
    gdef_t.MarkAttachClassDef = None
    gdef_t.MarkGlyphSetsDef = None

    regions = [{"SEED": (start, peak, end)} for (start, peak, end) in tent_specs]
    region_list = buildVarRegionList(regions, ["SEED"])

    # Gentle deterministic per-adv x-spacing rhythm across all 64 KAN knots
    rng_gpos = np.random.default_rng(2026)
    delta_items = []
    for _ in range(len(adv_glyphs)):
        delta_items.append([int(x) for x in rng_gpos.integers(-28, 29, size=num_kan_knots)])
    var_data = buildVarData(list(range(num_kan_knots)), delta_items)
    gdef_t.VarStore = buildVarStore(region_list, [var_data])
    gdef.table = gdef_t
    font["GDEF"] = gdef

    # 6. GSUB 1.1: FeatureVariations (rvrn) + 6-step Bidirectional Discrete Flow Matching (ccmp)
    lookups = []

    # 6a. 32 SEED-bin init lookups: char -> [char, hA_0, hB_0]
    seed_init_lookup_indices = []
    for b in range(num_seed_bins):
        mapping = {}
        for cid in valid_cids:
            cg = cid_to_glyph[cid]
            ha = hA_glyphs[int(init_A[b, cid])]
            hb_g = hB_glyphs[int(init_B[b, cid])]
            mapping[cg] = [cg, ha, hb_g]
        idx = len(lookups)
        lookups.append(_make_lookup(2, [_build_multiple_subst(mapping)], flag=0, use_extension=True))
        seed_init_lookup_indices.append(idx)

    # 6b. 6 Bidirectional Discrete Flow Matching steps (18 factorized passes)
    ccmp_lookup_indices = []
    total_flow_rules = 0

    for t in range(num_steps):
        # --- Head A: Left -> Center ---
        subtables_L = []
        for prev_a in range(num_states_a):
            trans = {hA_glyphs[cur_a]: hA_glyphs[int(flow_AL[t, prev_a, cur_a])] for cur_a in range(num_states_a)}
            total_flow_rules += num_states_a
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0x0002, use_extension=True))
            subtables_L.append(
                _build_chain_context_format3(
                    backtrack_list=[hB_glyphs, [hA_glyphs[prev_a]]],
                    input_list=[hA_glyphs],
                    lookahead_list=[],
                    seq_lookup_idx=nested_idx,
                )
            )
        pass_L_idx = len(lookups)
        lookups.append(_make_lookup(6, subtables_L, flag=0x0002, use_extension=True))
        ccmp_lookup_indices.append(pass_L_idx)

        # --- Head A: Right -> Center ---
        subtables_R = []
        for right_a in range(num_states_a):
            trans = {hA_glyphs[cur_a]: hA_glyphs[int(flow_AR[t, cur_a, right_a])] for cur_a in range(num_states_a)}
            total_flow_rules += num_states_a
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0x0002, use_extension=True))
            subtables_R.append(
                _build_chain_context_format3(
                    backtrack_list=[],
                    input_list=[hA_glyphs],
                    lookahead_list=[hB_glyphs, [hA_glyphs[right_a]]],
                    seq_lookup_idx=nested_idx,
                )
            )
        pass_R_idx = len(lookups)
        lookups.append(_make_lookup(6, subtables_R, flag=0x0002, use_extension=True))
        ccmp_lookup_indices.append(pass_R_idx)

        # --- Head B: Left -> Center (rhythm / anti-repetition) ---
        subtables_BL = []
        for prev_b in range(num_states_b):
            trans = {hB_glyphs[cur_b]: hB_glyphs[int(flow_BL[t, prev_b, cur_b])] for cur_b in range(num_states_b)}
            total_flow_rules += num_states_b
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0x0002, use_extension=True))
            subtables_BL.append(
                _build_chain_context_format3(
                    backtrack_list=[hA_glyphs, [hB_glyphs[prev_b]]],
                    input_list=[hB_glyphs],
                    lookahead_list=[],
                    seq_lookup_idx=nested_idx,
                )
            )
        pass_BL_idx = len(lookups)
        lookups.append(_make_lookup(6, subtables_BL, flag=0x0002, use_extension=True))
        ccmp_lookup_indices.append(pass_BL_idx)

    # 6c. Readout LigatureSubst: [c, hA, hB] -> v_<cid>_<v>
    ligs_by_first = {}
    readout_count = 0
    for cid in valid_cids:
        cg = cid_to_glyph[cid]
        entries = []
        for a in range(num_states_a):
            for b in range(num_states_b):
                v = int(readout[cid, a, b]) % num_variants
                entries.append(([hA_glyphs[a], hB_glyphs[b]], f"v_{cid:02d}_{v}"))
                readout_count += 1
        ligs_by_first[cg] = entries
    readout_idx = len(lookups)
    lookups.append(_make_lookup(4, [_build_ligature_subst(ligs_by_first)], flag=0, use_extension=True))
    ccmp_lookup_indices.append(readout_idx)

    # 6d. Atomic Stroke Expansion MultipleSubst: v_<cid>_<v> -> [s_1, ..., adv_<cid>_<v>]
    stroke_expand_map = {}
    for cid in valid_cids:
        for v in range(num_variants):
            recipe = [int(sid) for sid in char_var_recipe[cid, v] if int(sid) >= 0]
            if not recipe:
                recipe = [0]
            seq = [stroke_glyphs[sid] for sid in recipe] + [f"adv_{cid:02d}_{v}"]
            stroke_expand_map[f"v_{cid:02d}_{v}"] = seq
    expand_idx = len(lookups)
    lookups.append(_make_lookup(2, [_build_multiple_subst(stroke_expand_map)], flag=0, use_extension=True))
    ccmp_lookup_indices.append(expand_idx)

    # 6e. Contextual Semi-Cursive Inter-Letter Connector Pass!
    # For lowercase letters whose variant is in the semi-cursive joining regime (75% of variants,
    # excluding natural pen-lift letters x/z), insert a delicate hairline connector `conn_wi_ei_ni`
    # bridging letter i's exit point directly into letter i+1's entry point!
    def _nearest_bucket(val: float, centers: List[float]) -> int:
        return int(np.argmin([abs(val - c) for c in centers]))

    # Group first strokes of lowercase letters by entry-height bucket (0..3)
    lc_first_strokes_by_entry: List[set] = [set() for _ in range(len(CURSIVE_Y_CENTERS))]
    for cid in lowercase_cids:
        for v in range(num_variants):
            rec = [int(sid) for sid in char_var_recipe[cid, v] if int(sid) >= 0]
            if rec:
                first_sid = rec[0]
                _, y_in = entry_by_stroke[first_sid]
                ni = _nearest_bucket(y_in, CURSIVE_Y_CENTERS)
                lc_first_strokes_by_entry[ni].add(stroke_glyphs[first_sid])

    # Group joinable lowercase adv_glyphs by (width_bucket, exit_height_bucket)
    non_join_chars = {"x", "z"}
    joinable_advs: Dict[tuple, List[str]] = {}
    for cid in lowercase_cids:
        if alphabet[cid] in non_join_chars:
            continue
        for v in range(num_variants):
            # Semi-cursive: ~75% of variants join smoothly, ~25% naturally lift the pen
            if v % 4 == 3:
                continue
            ag = f"adv_{cid:02d}_{v}"
            adv_w = adv_by_key[(cid, v)]
            _, y_out = exit_by_key[(cid, v)]
            wi = _nearest_bucket(adv_w, CURSIVE_WIDTH_CENTERS)
            ei = _nearest_bucket(y_out, CURSIVE_Y_CENTERS)
            joinable_advs.setdefault((wi, ei), []).append(ag)

    gid_map = {g: idx for idx, g in enumerate(glyph_order)}
    cursive_subtables = []
    for ni in range(len(CURSIVE_Y_CENTERS)):
        lookahead_strokes = sorted(lc_first_strokes_by_entry[ni], key=lambda g: gid_map[g])
        if not lookahead_strokes:
            continue
        # One nested MultipleSubst per entry-height bucket mapping every joinable adv -> [conn, adv]
        conn_map = {}
        for (wi, ei), ag_list in joinable_advs.items():
            cg_name = f"conn_{wi}_{ei}_{ni}"
            for ag in ag_list:
                conn_map[ag] = [cg_name, ag]
        if not conn_map:
            continue
        nested_conn_idx = len(lookups)
        lookups.append(_make_lookup(2, [_build_multiple_subst(conn_map)], flag=0, use_extension=True))
        cursive_subtables.append(
            _build_chain_context_format3(
                backtrack_list=[],
                input_list=[sorted(conn_map.keys(), key=lambda g: gid_map[g])],
                lookahead_list=[lookahead_strokes],
                seq_lookup_idx=nested_conn_idx,
                gid_map=gid_map,
            )
        )
    if cursive_subtables:
        cursive_join_idx = len(lookups)
        lookups.append(_make_lookup(6, cursive_subtables, flag=0, use_extension=True))
        ccmp_lookup_indices.append(cursive_join_idx)

    # Assemble GSUB 1.1
    gsub = newTable("GSUB")
    gsub_t = ot.GSUB()
    gsub_t.Version = 0x00010001

    feat_ccmp = ot.FeatureRecord()
    feat_ccmp.FeatureTag = "ccmp"
    feat_ccmp.Feature = ot.Feature()
    feat_ccmp.Feature.FeatureParams = None
    feat_ccmp.Feature.LookupListIndex = ccmp_lookup_indices
    feat_ccmp.Feature.LookupCount = len(ccmp_lookup_indices)

    default_bin = num_seed_bins // 2
    feat_rvrn = ot.FeatureRecord()
    feat_rvrn.FeatureTag = "rvrn"
    feat_rvrn.Feature = ot.Feature()
    feat_rvrn.Feature.FeatureParams = None
    feat_rvrn.Feature.LookupListIndex = [seed_init_lookup_indices[default_bin]]
    feat_rvrn.Feature.LookupCount = 1

    gsub_t.FeatureList = ot.FeatureList()
    gsub_t.FeatureList.FeatureRecord = [feat_ccmp, feat_rvrn]
    gsub_t.FeatureList.FeatureCount = 2

    def _make_script(tag, feat_indices):
        sr = ot.ScriptRecord()
        sr.ScriptTag = tag
        sr.Script = ot.Script()
        sr.Script.DefaultLangSys = ot.DefaultLangSys()
        sr.Script.DefaultLangSys.LookupOrder = None
        sr.Script.DefaultLangSys.ReqFeatureIndex = 0xFFFF
        sr.Script.DefaultLangSys.FeatureIndex = list(feat_indices)
        sr.Script.DefaultLangSys.FeatureCount = len(feat_indices)
        sr.Script.LangSysRecord = []
        sr.Script.LangSysCount = 0
        return sr

    gsub_t.ScriptList = ot.ScriptList()
    gsub_t.ScriptList.ScriptRecord = [_make_script("DFLT", [0, 1]), _make_script("latn", [0, 1])]
    gsub_t.ScriptList.ScriptCount = 2
    gsub_t.LookupList = ot.LookupList()
    gsub_t.LookupList.Lookup = lookups
    gsub_t.LookupList.LookupCount = len(lookups)

    # FeatureVariations on rvrn (FeatureIndex = 1): cover full [-1.0, +1.0] across num_seed_bins
    fv = ot.FeatureVariations()
    fv.Version = 0x00010000
    fv.FeatureVariationRecord = []
    for b in range(num_seed_bins):
        if b == default_bin:
            continue
        rec = ot.FeatureVariationRecord()
        cs = ot.ConditionSet()
        cond = ot.ConditionTable()
        cond.Format = 1
        cond.AxisIndex = 0
        cond.FilterRangeMinValue = -1.0 if b == 0 else (-1.0 + 2.0 * b / num_seed_bins)
        cond.FilterRangeMaxValue = 1.0 if b == num_seed_bins - 1 else (-1.0 + 2.0 * (b + 1) / num_seed_bins)
        cs.ConditionTable = [cond]
        cs.ConditionCount = 1
        rec.ConditionSet = cs

        fts = ot.FeatureTableSubstitution()
        fts.Version = 0x00010000
        sub_rec = ot.FeatureTableSubstitutionRecord()
        sub_rec.FeatureIndex = 1  # rvrn
        alt_feat = ot.Feature()
        alt_feat.FeatureParams = None
        alt_feat.LookupListIndex = [seed_init_lookup_indices[b]]
        alt_feat.LookupCount = 1
        sub_rec.Feature = alt_feat
        fts.SubstitutionRecord = [sub_rec]
        fts.SubstitutionCount = 1
        rec.FeatureTableSubstitution = fts

        fv.FeatureVariationRecord.append(rec)
    fv.FeatureVariationCount = len(fv.FeatureVariationRecord)
    gsub_t.FeatureVariations = fv
    gsub.table = gsub_t
    font["GSUB"] = gsub

    # 7. GPOS: SinglePos with VariationIndex (GDEF VarStore) on adv_glyphs for SEED-coupled spacing
    gpos = newTable("GPOS")
    gpos_t = ot.GPOS()
    gpos_t.Version = 0x00010000

    sp = ot.SinglePos()
    sp.Format = 2
    cov = ot.Coverage()
    sorted_adv = sorted(adv_glyphs, key=lambda g: gid_map[g])
    cov.glyphs = sorted_adv
    sp.Coverage = cov
    sp.ValueFormat = 0x0040  # XAdvDevice (VariationIndex!)
    sp.Value = []
    for idx_a, _ in enumerate(sorted_adv):
        vr = ot.ValueRecord()
        dev = ot.Device()
        dev.DeltaFormat = 0x8000
        dev.StartSize = 0
        dev.EndSize = idx_a
        vr.XAdvDevice = dev
        sp.Value.append(vr)
    sp.ValueCount = len(sp.Value)

    gpos_lk = ot.Lookup()
    gpos_lk.LookupType = 1  # SinglePos
    gpos_lk.LookupFlag = 0
    gpos_lk.SubTable = [sp]
    gpos_lk.SubTableCount = 1

    gpos_feat = ot.FeatureRecord()
    gpos_feat.FeatureTag = "kern"
    gpos_feat.Feature = ot.Feature()
    gpos_feat.Feature.FeatureParams = None
    gpos_feat.Feature.LookupListIndex = [0]
    gpos_feat.Feature.LookupCount = 1

    gpos_t.FeatureList = ot.FeatureList()
    gpos_t.FeatureList.FeatureRecord = [gpos_feat]
    gpos_t.FeatureList.FeatureCount = 1
    gpos_t.ScriptList = ot.ScriptList()
    gpos_t.ScriptList.ScriptRecord = [_make_script("DFLT", [0]), _make_script("latn", [0])]
    gpos_t.ScriptList.ScriptCount = 2
    gpos_t.LookupList = ot.LookupList()
    gpos_t.LookupList.Lookup = [gpos_lk]
    gpos_t.LookupList.LookupCount = 1
    gpos.table = gpos_t
    font["GPOS"] = gpos

    # 8. Save TTF & WOFF2
    out_ttf = Path(out_ttf)
    out_ttf.parent.mkdir(parents=True, exist_ok=True)
    font.save(str(out_ttf))
    ttf_bytes = out_ttf.stat().st_size

    woff2_bytes = 0
    if out_woff2 is not None:
        out_woff2 = Path(out_woff2)
        out_woff2.parent.mkdir(parents=True, exist_ok=True)
        font.flavor = "woff2"
        font.save(str(out_woff2))
        woff2_bytes = out_woff2.stat().st_size

    dt = time.perf_counter() - t0
    stats = {
        "build_sec": round(dt, 2),
        "glyphs": len(glyph_order),
        "valid_chars": len(valid_cids),
        "atomic_strokes": num_strokes,
        "gsub_lookups": len(lookups),
        "flow_rules": total_flow_rules,
        "readout_rules": readout_count,
        "ttf_bytes": ttf_bytes,
        "woff2_bytes": woff2_bytes,
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Compile FlowStroke OpenType font from kernel .npz")
    parser.add_argument("--kernel", required=True, help="Path to handwriting_kernel.npz")
    parser.add_argument("--out-ttf", default="dist/FlowStroke.ttf")
    parser.add_argument("--out-woff2", default="dist/FlowStroke.woff2")
    args = parser.parse_args()
    stats = compile_handwriting_font(args.kernel, args.out_ttf, args.out_woff2)
    print("Compiled FlowStroke:", stats)


if __name__ == "__main__":
    main()
