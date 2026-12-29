"""
Stage 3 (v4): Pure OpenType Compiler (Ductus.ttf + Ductus.woff2).

Compiles the Ductus v4 kernel (`weights/handwriting_kernel.npz`) into a 100% standard
OpenType Variable Font (zero JS, zero WASM, zero SVG) exploiting HarfBuzz/OpenType 1.9:
  - fvar: 3 orthogonal axes:
      * SEED [0..32767] (default=16384): drives rvrn 256-bin discrete sampling
      * STYL [-100..+100] (default=0): 8-knot continuous B-Spline KAN writer style manifold
      * SLNT [-100..+100] (default=0): 4-knot continuous B-Spline KAN calligraphic slant
  - GDEF 1.3: GlyphClassDef (Base primary strokes + Mark secondary strokes/state carriers)
              + MarkGlyphSetsDef (long-range B-RASP attention filters)
              + ItemVariationStore (variable KAN CursivePos anchors & advance tracking)
  - gvar: 2-axis B-Spline KAN (8 STYL + 4 SLNT wide tent knots) smoothly deforming every
          atomic stroke outline with zero rvrn jumping
  - GSUB 1.1:
      * FeatureVariations (`rvrn`): 256 SEED bins initializing [char, hA_0, p_{char, init}]
      * `ccmp`:
          1) Long-range Same-Char Hard Attention (`UseMarkFilteringSet`, 0x0010):
             skips arbitrary intervening characters to step p_{c, k} -> p_{c, (k+1)%V}
          2) 3 Bidirectional Global Context Layers:
             - L->R sequential `ChainContextSubst`
             - R->L sequential `ReverseChainSingleSubst` (GSUB LookupType 8!)
          3) Readout `LigatureSubst`: [char, hA, p_{char, k}] -> v_{char, (readout+k)%V}
          4) Atomic Stroke Expansion `MultipleSubst`: v -> [s_primary (Base), s_marks...]
  - GPOS 1.0:
      * `curs` (LookupType 3 CursivePos, IgnoreMarks): welds adjacent cursive primary
        strokes using AnchorFormat 3 (variable KAN anchors tracking STYL & SLNT!)
      * `mark` (LookupType 4 MarkBasePos): attaches secondary strokes (dots, crossbars)
        to their primary Base stroke at (0,0) so they ride cleanly with CursivePos
      * `kern` (LookupType 1 SinglePos): KAN advance tracking on non-cursive primary strokes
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


def _build_chain_context_format3(backtrack_list, input_list, lookahead_list, seq_lookup_idx, gid_map):
    st = ot.ChainContextSubst()
    st.Format = 3
    st.BacktrackCoverage = []
    for glyphs in backtrack_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=lambda g: gid_map[g])
        st.BacktrackCoverage.append(cov)
    st.InputCoverage = []
    for glyphs in input_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=lambda g: gid_map[g])
        st.InputCoverage.append(cov)
    st.LookAheadCoverage = []
    for glyphs in lookahead_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=lambda g: gid_map[g])
        st.LookAheadCoverage.append(cov)
    rec = ot.SubstLookupRecord()
    rec.SequenceIndex = 0
    rec.LookupListIndex = seq_lookup_idx
    st.SubstLookupRecord = [rec]
    return st


def _build_reverse_chain_single(input_glyphs: List[str], subst_map: Dict[str, str], lookahead_glyphs: List[str], gid_map):
    st = ot.ReverseChainSingleSubst()
    st.Format = 1
    sorted_in = sorted(input_glyphs, key=lambda g: gid_map[g])
    cov_in = ot.Coverage()
    cov_in.glyphs = sorted_in
    st.Coverage = cov_in
    st.BacktrackCoverage = []
    cov_la = ot.Coverage()
    cov_la.glyphs = sorted(lookahead_glyphs, key=lambda g: gid_map[g])
    st.LookAheadCoverage = [cov_la]
    st.Substitute = [subst_map[g] for g in sorted_in]
    return st


def _make_lookup(lookup_type: int, subtables: list, flag: int = 0, use_extension: bool = True, mark_filtering_set: int | None = None):
    lk = ot.Lookup()
    lk.LookupFlag = flag
    if mark_filtering_set is not None:
        lk.MarkFilteringSet = mark_filtering_set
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


def _make_var_device(inner_idx: int) -> ot.Device:
    dev = ot.Device()
    dev.DeltaFormat = 0x8000
    dev.StartSize = 0
    dev.EndSize = inner_idx
    return dev


def _make_script(tag: str, feat_indices: List[int]) -> ot.ScriptRecord:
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


def compile_handwriting_font(
    kernel_npz: str | Path,
    out_ttf: str | Path,
    out_woff2: str | Path | None = None,
    family_name: str = "Ductus",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    k = np.load(str(kernel_npz), allow_pickle=True)

    alphabet = [str(c) for c in k["alphabet"]]
    cb_coords = k["cb_coords"]              # (C, 16, 2)
    cb_speeds = k["cb_speeds"]              # (C, 16)
    cb_is_primary = k["cb_is_primary"]      # (C,) bool
    cb_is_cursive = k["cb_is_cursive"]      # (C,) bool
    cb_has_entry = k["cb_has_entry"]        # (C,) bool
    cb_has_exit = k["cb_has_exit"]          # (C,) bool
    cb_entry_pt_idx = k["cb_entry_pt_idx"]  # (C,) int
    cb_exit_pt_idx = k["cb_exit_pt_idx"]    # (C,) int
    kan_styl_deltas = k["kan_styl_deltas"]  # (C, K_styl, 16, 2)
    kan_slnt_deltas = k["kan_slnt_deltas"]  # (C, K_slnt, 16, 2)
    char_var_recipe = k["char_var_recipe"]  # (V, M_var, 3)
    char_var_adv = k["char_var_adv"]        # (V, M_var)
    init_A = k["init_A"]                    # (B_seed, V)
    init_phase = k["init_phase"]            # (B_seed, V)
    flow_AL = k["flow_AL"]                  # (T, S_A, S_A)
    flow_AR = k["flow_AR"]                  # (T, S_A, S_A)
    readout = k["readout"]                  # (V, S_A)

    num_seed_bins, vocab_size = init_A.shape
    num_steps, num_states_a, _ = flow_AL.shape
    num_variants = char_var_recipe.shape[1]
    num_strokes = cb_coords.shape[0]
    num_styl_knots = kan_styl_deltas.shape[1]
    num_slnt_knots = kan_slnt_deltas.shape[1]
    total_kan_regions = num_styl_knots + num_slnt_knots

    valid_cids = [cid for cid in range(1, vocab_size) if len(alphabet[cid]) == 1 and char_var_recipe[cid, 0, 0] >= 0]

    # 1. Glyph Inventory
    char_glyphs = [f"c_{cid:02d}" for cid in valid_cids]
    cid_to_glyph = {cid: f"c_{cid:02d}" for cid in valid_cids}
    hA_glyphs = [f"hA_{i:02d}" for i in range(num_states_a)]
    phase_glyphs_by_cid = {cid: [f"p_{cid:02d}_{p}" for p in range(num_variants)] for cid in valid_cids}
    all_phase_glyphs = [g for cid in valid_cids for g in phase_glyphs_by_cid[cid]]
    variant_glyphs = [f"v_{cid:02d}_{v}" for cid in valid_cids for v in range(num_variants)]
    stroke_glyphs = [f"s_{i:04d}" for i in range(num_strokes)]

    glyph_order = (
        [".notdef", "space"]
        + char_glyphs
        + hA_glyphs
        + all_phase_glyphs
        + variant_glyphs
        + stroke_glyphs
    )
    gid_map = {g: idx for idx, g in enumerate(glyph_order)}

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)

    cmap = {ord(" "): "space"}
    for cid in valid_cids:
        cmap[ord(alphabet[cid])] = cid_to_glyph[cid]
    fb.setupCharacterMap(cmap)

    # Compute default advance width for every primary stroke (mean of variants using it as s_0)
    stroke_adv_lists: Dict[int, List[float]] = {i: [] for i in range(num_strokes)}
    for cid in valid_cids:
        for v in range(num_variants):
            s0 = int(char_var_recipe[cid, v, 0])
            if s0 >= 0:
                stroke_adv_lists[s0].append(float(char_var_adv[cid, v]))

    # 2. Build TrueType outlines (`glyf`) + `hmtx` + 2-axis `gvar` KAN B-spline deltas
    glyf_dict = {".notdef": _make_empty_glyph(), "space": _make_empty_glyph()}
    metrics = {".notdef": (500, 0), "space": (340, 0)}

    for g in char_glyphs + hA_glyphs + all_phase_glyphs + variant_glyphs:
        glyf_dict[g] = _make_empty_glyph()
        metrics[g] = (0, 0)

    styl_specs = symmetric_tent_specs(num_styl_knots)
    slnt_specs = symmetric_tent_specs(num_slnt_knots)
    gvar_variations = {g: [] for g in glyph_order}

    for i, sg in enumerate(stroke_glyphs):
        base_cl = cb_coords[i]
        base_spd = cb_speeds[i]
        base_outline = compute_ribbon_points(base_cl, base_spd)
        glyph, _ = build_tt_stroke_glyph(base_outline)
        glyf_dict[sg] = glyph
        lsb = int(round(float(np.min(base_outline[:, 0]))))

        if bool(cb_is_primary[i]):
            stroke_max_x = float(np.max(base_cl[:, 0]))
            if stroke_adv_lists[i]:
                raw_adv = max(float(np.mean(stroke_adv_lists[i])), stroke_max_x + 35.0)
            else:
                raw_adv = float(stroke_max_x - np.min(base_cl[:, 0])) + 90.0
            adv = int(round(float(np.clip(raw_adv, 190.0, 860.0))))
            metrics[sg] = (adv, lsb)
        else:
            # Secondary Mark strokes (dots, crossbars) have 0 advance and attach via MarkBasePos
            metrics[sg] = (0, lsb)

        tvs = []
        base_int = np.round(base_outline).astype(np.int32)
        for k_idx, (start, peak, end) in enumerate(styl_specs):
            def_outline = compute_ribbon_points(base_cl + kan_styl_deltas[i, k_idx], base_spd)
            diff = np.round(def_outline).astype(np.int32) - base_int
            deltas = [(int(dx), int(dy)) for dx, dy in diff] + [None, None, None, None]
            tvs.append(TupleVariation({"STYL": (start, peak, end)}, deltas))
        for k_idx, (start, peak, end) in enumerate(slnt_specs):
            def_outline = compute_ribbon_points(base_cl + kan_slnt_deltas[i, k_idx], base_spd)
            diff = np.round(def_outline).astype(np.int32) - base_int
            deltas = [(int(dx), int(dy)) for dx, dy in diff] + [None, None, None, None]
            tvs.append(TupleVariation({"SLNT": (start, peak, end)}, deltas))
        gvar_variations[sg] = tvs

    fb.setupGlyf(glyf_dict)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=850, descent=-250)
    fb.setupNameTable({
        "familyName": family_name,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{family_name}-PureOpenType-BRASP-KAT-v4",
        "version": "Version 0.4",
    })
    fb.setupOS2(sTypoAscender=850, sTypoDescender=-250, usWinAscent=850, usWinDescent=250)
    fb.setupPost()

    font = fb.font

    # 3. fvar: 3 orthogonal axes (SEED, STYL, SLNT)
    fvar = newTable("fvar")
    axes = []
    for tag, mn, df, mx, nm in [
        ("SEED", 0.0, 16384.0, 32767.0, "Seed"),
        ("STYL", -100.0, 0.0, 100.0, "Style"),
        ("SLNT", -100.0, 0.0, 100.0, "Slant"),
    ]:
        ax = Axis()
        ax.axisTag = tag
        ax.minValue = mn
        ax.defaultValue = df
        ax.maxValue = mx
        ax.flags = 0
        ax.axisNameID = font["name"].addName(nm)
        axes.append(ax)
    fvar.axes = axes
    fvar.instances = []
    font["fvar"] = fvar

    # 4. gvar
    gvar = newTable("gvar")
    gvar.variations = gvar_variations
    font["gvar"] = gvar

    # 5. GDEF 1.3: GlyphClassDef + MarkGlyphSetsDef + VarStore
    gdef = newTable("GDEF")
    gdef_t = ot.GDEF()
    gdef_t.Version = 0x00010003
    gcd = ot.GlyphClassDef()
    gcd.classDefs = {}
    primary_stroke_glyphs = []
    mark_stroke_glyphs = []
    cursive_stroke_indices = []
    non_cursive_primary_indices = []

    for g in [".notdef", "space"] + char_glyphs + variant_glyphs:
        gcd.classDefs[g] = 1  # Base
    for g in hA_glyphs + all_phase_glyphs:
        gcd.classDefs[g] = 3  # Mark
    for i, sg in enumerate(stroke_glyphs):
        if bool(cb_is_primary[i]):
            gcd.classDefs[sg] = 1  # Base
            primary_stroke_glyphs.append(sg)
            if bool(cb_is_cursive[i]) and bool(cb_has_entry[i]) and bool(cb_has_exit[i]):
                cursive_stroke_indices.append(i)
            else:
                non_cursive_primary_indices.append(i)
        else:
            gcd.classDefs[sg] = 3  # Mark
            mark_stroke_glyphs.append(sg)

    gdef_t.GlyphClassDef = gcd
    gdef_t.AttachList = None
    gdef_t.LigCaretList = None
    gdef_t.MarkAttachClassDef = None

    # MarkGlyphSetsDef: set 0 = hA_glyphs, sets 1..len(valid_cids) = per-char phase glyphs
    mgs = ot.MarkGlyphSetsDef()
    mgs.MarkSetTableFormat = 1
    mgs_covs = []
    cov_hA = ot.Coverage()
    cov_hA.glyphs = sorted(hA_glyphs, key=lambda g: gid_map[g])
    mgs_covs.append(cov_hA)

    cid_to_mgs_idx: Dict[int, int] = {}
    for cid in valid_cids:
        cid_to_mgs_idx[cid] = len(mgs_covs)
        cov_p = ot.Coverage()
        cov_p.glyphs = sorted(phase_glyphs_by_cid[cid], key=lambda g: gid_map[g])
        mgs_covs.append(cov_p)
    mgs.Coverage = mgs_covs
    mgs.MarkSetCount = len(mgs_covs)
    gdef_t.MarkGlyphSetsDef = mgs

    # VarStore over ["SEED", "STYL", "SLNT"] with 8 STYL + 4 SLNT regions
    regions = [{"STYL": spec} for spec in styl_specs] + [{"SLNT": spec} for spec in slnt_specs]
    region_list = buildVarRegionList(regions, ["SEED", "STYL", "SLNT"])

    delta_items: List[List[int]] = []
    entry_var_idx: Dict[int, int] = {}
    exit_var_idx: Dict[int, int] = {}
    non_curs_adv_var_idx: Dict[int, int] = {}

    for i in cursive_stroke_indices:
        en_pt = int(cb_entry_pt_idx[i])
        ex_pt = int(cb_exit_pt_idx[i])
        en_deltas = (
            [int(round(float(kan_styl_deltas[i, k_idx, en_pt, 0]))) for k_idx in range(num_styl_knots)]
            + [int(round(float(kan_slnt_deltas[i, k_idx, en_pt, 0]))) for k_idx in range(num_slnt_knots)]
        )
        ex_deltas = (
            [int(round(float(kan_styl_deltas[i, k_idx, ex_pt, 0]))) for k_idx in range(num_styl_knots)]
            + [int(round(float(kan_slnt_deltas[i, k_idx, ex_pt, 0]))) for k_idx in range(num_slnt_knots)]
        )
        entry_var_idx[i] = len(delta_items)
        delta_items.append(en_deltas)
        exit_var_idx[i] = len(delta_items)
        delta_items.append(ex_deltas)

    for i in non_cursive_primary_indices:
        base_max_x = float(np.max(cb_coords[i, :, 0]))
        base_adv = float(metrics[stroke_glyphs[i]][0])
        adv_deltas = []
        for k_idx in range(num_styl_knots):
            dx = float(np.max(cb_coords[i, :, 0] + kan_styl_deltas[i, k_idx, :, 0])) - base_max_x
            adv_deltas.append(int(round(max(float(np.clip(dx, -90.0, 90.0)), 120.0 - base_adv))))
        for k_idx in range(num_slnt_knots):
            dx = float(np.max(cb_coords[i, :, 0] + kan_slnt_deltas[i, k_idx, :, 0])) - base_max_x
            adv_deltas.append(int(round(max(float(np.clip(dx, -90.0, 90.0)), 120.0 - base_adv))))
        non_curs_adv_var_idx[i] = len(delta_items)
        delta_items.append(adv_deltas)

    if not delta_items:
        delta_items.append([0] * total_kan_regions)

    var_data = buildVarData(list(range(total_kan_regions)), delta_items)
    gdef_t.VarStore = buildVarStore(region_list, [var_data])
    gdef.table = gdef_t
    font["GDEF"] = gdef

    # 6. GSUB 1.1: rvrn + Long-Range UseMarkFilteringSet Attention + L->R & LookupType 8 R->L + Readout + Expand
    lookups = []

    # 6a. 256 SEED-bin init lookups: c_<cid> -> [c_<cid>, hA_0, p_<cid>_<init_phase>]
    seed_init_lookup_indices = []
    for b in range(num_seed_bins):
        mapping = {}
        for cid in valid_cids:
            cg = cid_to_glyph[cid]
            ha = hA_glyphs[int(init_A[b, cid])]
            ph = phase_glyphs_by_cid[cid][int(init_phase[b, cid]) % num_variants]
            mapping[cg] = [cg, ha, ph]
        idx = len(lookups)
        lookups.append(_make_lookup(2, [_build_multiple_subst(mapping)], flag=0, use_extension=True))
        seed_init_lookup_indices.append(idx)

    ccmp_lookup_indices = []

    # 6b. Long-Range Same-Char Hard Attention (`UseMarkFilteringSet`, 0x0010):
    #     Skips arbitrary intervening chars/marks to step p_{c, k} -> p_{c, (k+1)%V}
    for cid in valid_cids:
        p_list = phase_glyphs_by_cid[cid]
        nested_step_ids = []
        for k_p in range(num_variants):
            nxt = p_list[(k_p + 1) % num_variants]
            ss = _build_single_subst({g: nxt for g in p_list})
            nid = len(lookups)
            lookups.append(_make_lookup(1, [ss], flag=0, use_extension=True))
            nested_step_ids.append(nid)

        subtables_p = []
        for k_p in range(num_variants):
            subtables_p.append(
                _build_chain_context_format3(
                    backtrack_list=[[p_list[k_p]]],
                    input_list=[p_list],
                    lookahead_list=[],
                    seq_lookup_idx=nested_step_ids[k_p],
                    gid_map=gid_map,
                )
            )
        lk_idx = len(lookups)
        lookups.append(
            _make_lookup(
                6,
                subtables_p,
                flag=0x0002 | 0x0010,  # IgnoreBaseGlyphs | UseMarkFilteringSet
                use_extension=True,
                mark_filtering_set=cid_to_mgs_idx[cid],
            )
        )
        ccmp_lookup_indices.append(lk_idx)

    # 6c. 3 Bidirectional Global Context Layers (L->R ChainContext + R->L LookupType 8 ReverseChainSingleSubst)
    total_flow_rules = 0
    for t in range(num_steps):
        # Pass 1: Left -> Right sequential on hA (MarkFilteringSet = 0 -> M_hA)
        subtables_L = []
        for prev_a in range(num_states_a):
            trans = {hA_glyphs[cur_a]: hA_glyphs[int(flow_AL[t, prev_a, cur_a])] for cur_a in range(num_states_a)}
            total_flow_rules += num_states_a
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0, use_extension=True))
            subtables_L.append(
                _build_chain_context_format3(
                    backtrack_list=[[hA_glyphs[prev_a]]],
                    input_list=[hA_glyphs],
                    lookahead_list=[],
                    seq_lookup_idx=nested_idx,
                    gid_map=gid_map,
                )
            )
        pass_L_idx = len(lookups)
        lookups.append(
            _make_lookup(
                6,
                subtables_L,
                flag=0x0002 | 0x0010,
                use_extension=True,
                mark_filtering_set=0,
            )
        )
        ccmp_lookup_indices.append(pass_L_idx)

        # Pass 2: Right -> Left sequential wave via LookupType 8 ReverseChainSingleSubst!
        subtables_R = []
        for right_a in range(num_states_a):
            trans = {hA_glyphs[cur_a]: hA_glyphs[int(flow_AR[t, cur_a, right_a])] for cur_a in range(num_states_a)}
            total_flow_rules += num_states_a
            subtables_R.append(
                _build_reverse_chain_single(
                    input_glyphs=hA_glyphs,
                    subst_map=trans,
                    lookahead_glyphs=[hA_glyphs[right_a]],
                    gid_map=gid_map,
                )
            )
        pass_R_idx = len(lookups)
        lookups.append(
            _make_lookup(
                8,  # ReverseChainSingleSubst!
                subtables_R,
                flag=0x0002 | 0x0010,
                use_extension=True,
                mark_filtering_set=0,
            )
        )
        ccmp_lookup_indices.append(pass_R_idx)

    # 6d. Readout LigatureSubst: [c_<cid>, hA_<a>, p_<cid>_<k>] -> v_<cid>_<(readout[cid, a] + k) % V>
    ligs_by_first = {}
    readout_count = 0
    for cid in valid_cids:
        cg = cid_to_glyph[cid]
        entries = []
        p_list = phase_glyphs_by_cid[cid]
        for a in range(num_states_a):
            base_v = int(readout[cid, a]) % num_variants
            for k_p in range(num_variants):
                final_v = (base_v + k_p) % num_variants
                entries.append(([hA_glyphs[a], p_list[k_p]], f"v_{cid:02d}_{final_v}"))
                readout_count += 1
        ligs_by_first[cg] = entries
    readout_idx = len(lookups)
    lookups.append(_make_lookup(4, [_build_ligature_subst(ligs_by_first)], flag=0, use_extension=True))
    ccmp_lookup_indices.append(readout_idx)

    # 6d-bis. Post-readout adjacent anti-collision guard:
    #         If v_<cid>_<k> is immediately followed by the exact same v_<cid>_<k>, step it to (k+1)%V!
    #         (1 single SingleSubst nested lookup covering all 69*8 variants, 1 ChainContextSubst lookup!)
    step_v_map = {f"v_{cid:02d}_{v}": f"v_{cid:02d}_{(v + 1) % num_variants}" for cid in valid_cids for v in range(num_variants)}
    step_v_nested_idx = len(lookups)
    lookups.append(_make_lookup(1, [_build_single_subst(step_v_map)], flag=0, use_extension=True))
    anti_dup_subs = [
        _build_chain_context_format3(
            backtrack_list=[[f"v_{cid:02d}_{v}"]],
            input_list=[[f"v_{cid:02d}_{v}"]],
            lookahead_list=[],
            seq_lookup_idx=step_v_nested_idx,
            gid_map=gid_map,
        )
        for cid in valid_cids
        for v in range(num_variants)
    ]
    anti_dup_idx = len(lookups)
    lookups.append(_make_lookup(6, anti_dup_subs, flag=0, use_extension=True))
    ccmp_lookup_indices.append(anti_dup_idx)

    # 6e. Atomic Stroke Expansion MultipleSubst: v_<cid>_<v> -> [s_primary (Base), s_marks...]
    stroke_expand_map = {}
    for cid in valid_cids:
        for v in range(num_variants):
            recipe = [int(sid) for sid in char_var_recipe[cid, v] if int(sid) >= 0]
            if not recipe:
                recipe = [0]
            stroke_expand_map[f"v_{cid:02d}_{v}"] = [stroke_glyphs[sid] for sid in recipe]
    expand_idx = len(lookups)
    lookups.append(_make_lookup(2, [_build_multiple_subst(stroke_expand_map)], flag=0, use_extension=True))
    ccmp_lookup_indices.append(expand_idx)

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
    gsub_t.ScriptList = ot.ScriptList()
    gsub_t.ScriptList.ScriptRecord = [_make_script("DFLT", [0, 1]), _make_script("latn", [0, 1])]
    gsub_t.ScriptList.ScriptCount = 2
    gsub_t.LookupList = ot.LookupList()
    gsub_t.LookupList.Lookup = lookups
    gsub_t.LookupList.LookupCount = len(lookups)

    # FeatureVariations on rvrn (FeatureIndex = 1, AxisIndex = 0 = SEED)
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
        cond.AxisIndex = 0  # SEED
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

    # 7. GPOS 1.0:
    #    - `curs` (LookupType 3 CursivePos, IgnoreMarks): variable KAN AnchorFormat 3 welding!
    #    - `mark` (LookupType 4 MarkBasePos): secondary strokes ride with primary Base stroke!
    #    - `kern` (LookupType 1 SinglePos): KAN advance tracking on non-cursive primary strokes!
    gpos_lookups = []
    gpos_features = []

    # 7a. CursivePos (curs)
    if cursive_stroke_indices:
        sorted_curs_idx = sorted(cursive_stroke_indices, key=lambda idx_s: gid_map[stroke_glyphs[idx_s]])
        cp = ot.CursivePos()
        cp.Format = 1
        cp.Coverage = ot.Coverage()
        cp.Coverage.glyphs = [stroke_glyphs[i] for i in sorted_curs_idx]
        cp.EntryExitRecord = []
        for i in sorted_curs_idx:
            en_pt = int(cb_entry_pt_idx[i])
            ex_pt = int(cb_exit_pt_idx[i])
            min_x = float(np.min(cb_coords[i, :, 0]))
            max_x = float(np.max(cb_coords[i, :, 0]))
            en_x = int(round(min(float(cb_coords[i, en_pt, 0]), min_x + 12.0)))
            # Keep real rightward ligature tails at their exact tip, while preventing
            # non-tail strokes (e.g. o/d/i) from pulling the next letter inside their body!
            ex_x = int(round(max(float(cb_coords[i, ex_pt, 0]), max_x - 12.0, en_x + 190.0)))

            en = ot.Anchor()
            en.Format = 3
            en.XCoordinate = en_x
            en.YCoordinate = 0  # Zero vertical baseline drift!
            en.XDeviceTable = _make_var_device(entry_var_idx[i])
            en.YDeviceTable = None

            ex = ot.Anchor()
            ex.Format = 3
            ex.XCoordinate = ex_x
            ex.YCoordinate = 0  # Zero vertical baseline drift!
            ex.XDeviceTable = _make_var_device(exit_var_idx[i])
            ex.YDeviceTable = None

            ee = ot.EntryExitRecord()
            ee.EntryAnchor = en
            ee.ExitAnchor = ex
            cp.EntryExitRecord.append(ee)
        cp.EntryExitCount = len(cp.EntryExitRecord)

        lk_curs = ot.Lookup()
        lk_curs.LookupType = 3
        lk_curs.LookupFlag = 0x0008  # IgnoreMarks (skip dots/crossbars when welding Base strokes!)
        lk_curs.SubTable = [cp]
        lk_curs.SubTableCount = 1
        curs_lk_idx = len(gpos_lookups)
        gpos_lookups.append(lk_curs)

        f_curs = ot.FeatureRecord()
        f_curs.FeatureTag = "curs"
        f_curs.Feature = ot.Feature()
        f_curs.Feature.FeatureParams = None
        f_curs.Feature.LookupListIndex = [curs_lk_idx]
        f_curs.Feature.LookupCount = 1
        gpos_features.append(f_curs)

    # 7b. MarkBasePos (mark): attach secondary strokes (dots, crossbars) to primary Base stroke at (0, 0)
    if mark_stroke_glyphs and primary_stroke_glyphs:
        sorted_marks = sorted(mark_stroke_glyphs, key=lambda g: gid_map[g])
        sorted_bases = sorted(primary_stroke_glyphs, key=lambda g: gid_map[g])
        mb = ot.MarkBasePos()
        mb.Format = 1
        mb.MarkCoverage = ot.Coverage()
        mb.MarkCoverage.glyphs = sorted_marks
        mb.BaseCoverage = ot.Coverage()
        mb.BaseCoverage.glyphs = sorted_bases
        mb.ClassCount = 1

        ma = ot.MarkArray()
        ma.MarkRecord = []
        for _ in sorted_marks:
            mr = ot.MarkRecord()
            mr.Class = 0
            anc = ot.Anchor()
            anc.Format = 1
            anc.XCoordinate = 0
            anc.YCoordinate = 0
            mr.MarkAnchor = anc
            ma.MarkRecord.append(mr)
        ma.MarkCount = len(ma.MarkRecord)
        mb.MarkArray = ma

        ba = ot.BaseArray()
        ba.BaseRecord = []
        for _ in sorted_bases:
            br = ot.BaseRecord()
            anc = ot.Anchor()
            anc.Format = 1
            anc.XCoordinate = 0
            anc.YCoordinate = 0
            br.BaseAnchor = [anc]
            ba.BaseRecord.append(br)
        ba.BaseCount = len(ba.BaseRecord)
        mb.BaseArray = ba

        lk_mark = ot.Lookup()
        lk_mark.LookupType = 4
        lk_mark.LookupFlag = 0
        lk_mark.SubTable = [mb]
        lk_mark.SubTableCount = 1
        mark_lk_idx = len(gpos_lookups)
        gpos_lookups.append(lk_mark)

        f_mark = ot.FeatureRecord()
        f_mark.FeatureTag = "mark"
        f_mark.Feature = ot.Feature()
        f_mark.Feature.FeatureParams = None
        f_mark.Feature.LookupListIndex = [mark_lk_idx]
        f_mark.Feature.LookupCount = 1
        gpos_features.append(f_mark)

    # 7c. SinglePos (kern): KAN advance tracking on non-cursive primary strokes
    if non_cursive_primary_indices:
        sorted_nc = sorted(non_cursive_primary_indices, key=lambda idx_s: gid_map[stroke_glyphs[idx_s]])
        sp = ot.SinglePos()
        sp.Format = 2
        sp.Coverage = ot.Coverage()
        sp.Coverage.glyphs = [stroke_glyphs[i] for i in sorted_nc]
        sp.ValueFormat = 0x0040  # XAdvDevice
        sp.Value = []
        for i in sorted_nc:
            vr = ot.ValueRecord()
            vr.XAdvDevice = _make_var_device(non_curs_adv_var_idx[i])
            sp.Value.append(vr)
        sp.ValueCount = len(sp.Value)

        lk_kern = ot.Lookup()
        lk_kern.LookupType = 1
        lk_kern.LookupFlag = 0
        lk_kern.SubTable = [sp]
        lk_kern.SubTableCount = 1
        kern_lk_idx = len(gpos_lookups)
        gpos_lookups.append(lk_kern)

        f_kern = ot.FeatureRecord()
        f_kern.FeatureTag = "kern"
        f_kern.Feature = ot.Feature()
        f_kern.Feature.FeatureParams = None
        f_kern.Feature.LookupListIndex = [kern_lk_idx]
        f_kern.Feature.LookupCount = 1
        gpos_features.append(f_kern)

    gpos_features.sort(key=lambda fr: fr.FeatureTag)
    gpos = newTable("GPOS")
    gpos_t = ot.GPOS()
    gpos_t.Version = 0x00010000
    gpos_t.FeatureList = ot.FeatureList()
    gpos_t.FeatureList.FeatureRecord = gpos_features
    gpos_t.FeatureList.FeatureCount = len(gpos_features)
    feat_idxs = list(range(len(gpos_features)))
    gpos_t.ScriptList = ot.ScriptList()
    gpos_t.ScriptList.ScriptRecord = [_make_script("DFLT", feat_idxs), _make_script("latn", feat_idxs)]
    gpos_t.ScriptList.ScriptCount = 2
    gpos_t.LookupList = ot.LookupList()
    gpos_t.LookupList.Lookup = gpos_lookups
    gpos_t.LookupList.LookupCount = len(gpos_lookups)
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
    return {
        "build_sec": round(dt, 2),
        "glyphs": len(glyph_order),
        "valid_chars": len(valid_cids),
        "atomic_strokes": num_strokes,
        "cursive_welded_strokes": len(cursive_stroke_indices),
        "mark_strokes": len(mark_stroke_glyphs),
        "gsub_lookups": len(lookups),
        "gpos_lookups": len(gpos_lookups),
        "flow_rules": total_flow_rules,
        "readout_rules": readout_count,
        "ttf_bytes": ttf_bytes,
        "woff2_bytes": woff2_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description="Compile Ductus v4 OpenType font from kernel .npz")
    parser.add_argument("--kernel", required=True, help="Path to handwriting_kernel.npz")
    parser.add_argument("--out-ttf", default="dist/Ductus.ttf")
    parser.add_argument("--out-woff2", default="dist/Ductus.woff2")
    args = parser.parse_args()
    stats = compile_handwriting_font(args.kernel, args.out_ttf, args.out_woff2)
    print("Compiled Ductus v4:", stats)


if __name__ == "__main__":
    main()
